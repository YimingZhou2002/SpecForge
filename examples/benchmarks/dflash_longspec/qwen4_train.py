"""Regenerate responses and share bounded Qwen4 captures across DFlash2 arms."""

import argparse
import json
import math
import time
from itertools import batched
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import DynamicCache

from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.dflash_context import EMAContext
from specforge.checkpoint.draft_dir import save_draft
from specforge.checkpoint.tensors import TensorStore
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig

from .evaluate import load_draft
from .layer_trial import (
    HistoryFeatures,
    HistoryReader,
    LAYOUTS,
    LayerHistory,
    LayerTrialObjective,
    MEMORY_LAYER,
    MEMORY_MODES,
    PICKS,
)
from .prepare_features import capture
from .qwen4 import load_target
from .qwen4_data import json_rows
from .report import experiment_report

ARMS = {
    "stock_window2048": (0, 0.0),
    "full": (0, 0.0),
    "ema256_window256": (256, 0.0),
    "ema512_window512": (512, 0.0),
    "ema1024_window1024": (1024, 0.0),
    "ema512_window512_mix": (512, 0.25),
    "ema1024_window1024_mix": (1024, 0.25),
    "ema_chunk64_window1024": (1024, 0.0),
}
CHUNK_ARM = "ema_chunk64_window1024"
DEFAULT_ARMS = tuple(ARMS)[:6]
SEED = 120732


def log(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def layout(checkpoint):
    spec = SpecForgeDraftConfig.from_json_file(
        checkpoint / "config.json"
    ).draft.spec_config
    return spec.target_features.target_layer_ids, spec.protocol.num_model_slots


@torch.inference_mode()
def generate(target, ids, *, chunk_size):
    cache = DynamicCache(config=target.config)
    for chunk in ids.split(chunk_size, dim=1):
        output = target.model(chunk, past_key_values=cache, use_cache=True)
    eos = target.generation_config.eos_token_id
    eos = sorted(set(eos if isinstance(eos, list) else [eos]) - {None})
    active = torch.ones(ids.shape[0], dtype=torch.bool, device=ids.device)
    responses = []
    for step in range(256):
        logits = target.lm_head(output.last_hidden_state[:, -1:])
        if step < 64:
            logits[..., eos] = -torch.inf
        token = logits.argmax(-1).to(ids.device)
        responses.append(token)
        active &= ~torch.isin(token[:, 0], token.new_tensor(eos))
        if step == 255 or not active.any().item():
            break
        output = target.model(token, past_key_values=cache, use_cache=True)
    return [
        next((tokens[:i] for i, token in enumerate(tokens) if token in eos), tokens)
        for tokens in torch.cat(responses, dim=1).tolist()
    ]


def regenerate(args, report):
    target = load_target(args.target, (), capture_ema=False)
    for split in ("train", "val"):
        source = args.run / "data" / f"{split}.jsonl"
        destination = args.run / "data" / f"{split}_responses_{args.rank}.jsonl"
        pending = destination.with_suffix(".part")
        if destination.is_file():
            continue
        done = (
            {row["index"] for row in json_rows(pending)} if pending.exists() else set()
        )
        rows = [
            row
            for i, row in enumerate(json_rows(source))
            if i % args.shards == args.rank and row["index"] not in done
        ]
        with pending.open("a", encoding="utf-8") as stream:
            for length in (16384, 32768):
                for batch in batched(
                    (row for row in rows if len(row["prompt_ids"]) == length),
                    args.batch,
                ):
                    started = time.perf_counter()
                    ids = torch.tensor(
                        [row["prompt_ids"] for row in batch], device=target.device
                    )
                    responses = generate(target, ids, chunk_size=args.chunk_size)
                    for row, response in zip(batch, responses, strict=True):
                        record = {"index": row["index"], "response_ids": response}
                        stream.write(json.dumps(record, separators=(",", ":")) + "\n")
                    stream.flush()
                    done.update(row["index"] for row in batch)
                    log(
                        "regeneration_progress",
                        split=split,
                        rank=args.rank,
                        completed=len(done),
                        prompt_tokens=length,
                        batch_size=len(batch),
                        response_tokens=sum(map(len, responses)),
                        seconds=time.perf_counter() - started,
                    )
        pending.replace(destination)
        report[split] = str(destination)


def load_rows(run, split, shards):
    responses = {}
    for rank in range(shards):
        for row in json_rows(run / "data" / f"{split}_responses_{rank}.jsonl"):
            index = row["index"]
            if index in responses or len(row["response_ids"]) < 64:
                raise ValueError(
                    f"Invalid regenerated {split} response for index {index}"
                )
            responses[index] = row["response_ids"]
    prompts = list(json_rows(run / "data" / f"{split}.jsonl"))
    if set(responses) != {row["index"] for row in prompts}:
        raise ValueError(f"Missing regenerated {split} responses")
    return [row | {"response_ids": responses[row["index"]]} for row in prompts]


def produce(args, report):
    train = load_rows(args.run, "train", args.shards)
    val = load_rows(args.run, "val", args.shards)
    layers, block_size = layout(args.run / "initialization" / "global")
    if args.capture_after:
        log("awaiting_evaluation", rank=args.rank, report=str(args.capture_after))
        while not args.capture_after.is_file():
            time.sleep(1)
    target = load_target(args.target, layers, capture_ema=True)
    report.update(train=len(train), validation=len(val), published=0, rank=args.rank)
    policies = {}
    memory = ()
    if args.layer_trial:
        policies.update(
            {
                PICKS[mode].feature_keys: PICKS[mode]
                for arm in args.arms
                for mode in LAYOUTS[arm]
                if mode in PICKS
            }
        )
        memory = tuple(mode for mode in MEMORY_MODES if mode in args.arms)
    else:
        for arm in args.arms:
            size, alpha = ARMS[arm]
            if size:
                policy = EMAContext(size, size, alpha, 64 if arm == CHUNK_ARM else 0)
                policies[policy.feature_keys] = policy
    for job in json_rows(args.run / "data" / "schedule.jsonl"):
        sequence = job["sequence"]
        if sequence < args.start_sequence or sequence % args.producers != args.rank:
            continue
        while sequence >= max(4, 2 * args.producers) + min(
            int((args.queue / f"{arm}.ack").read_text()) for arm in args.arms
        ):
            time.sleep(0.25)
        row = (train if job["train"] else val)[job["index"]]
        record = capture(
            target,
            row,
            anchors=args.anchors,
            epoch=job["epoch"],
            chunk_size=args.chunk_size,
            layers=layers,
            block_size=block_size,
            policies=tuple(policies.values()),
            history=HistoryFeatures(memory, target.device) if memory else None,
        )
        temporary = args.queue / f"{sequence}.tmp"
        torch.save(record, temporary)
        temporary.rename(temporary.with_suffix(".pt"))
        report["published"] += 1
        if report["published"] % 16 == 1:
            log(
                "capture_progress",
                produced=sequence + 1,
                utc_seconds=round(time.time(), 3),
            )


def draft_for_training(args):
    size, alpha = (0, 0.0) if args.layer_trial else ARMS[args.arm]
    backend = (
        "eager" if alpha or (size and getattr(args, "match_eager", False)) else "sdpa"
    )
    origin = (
        args.run
        / "initialization"
        / ("stock" if args.arm == "stock_window2048" else "global")
    )
    resume_step = getattr(args, "resume_step", 0)
    if resume_step:
        origin = args.run / "models" / args.arm / f"step-{resume_step:05d}"
        if (
            json.loads((origin / "dflash_context.json").read_text())["steps"]
            != resume_step
        ):
            raise ValueError(f"Unexpected resume step in {origin}")
    store = TensorStore(args.target)
    embedding = SimpleNamespace(
        weight=store.read("model.language_model.embed_tokens.weight")
    )
    head = SimpleNamespace(weight=store.read("lm_head.weight"))
    target = SimpleNamespace(
        lm_head=head,
        device=torch.device("cuda"),
        get_input_embeddings=lambda: embedding,
        get_output_embeddings=lambda: head,
    )
    draft = load_draft(origin, target, backend, trainable_dtype=torch.float32)
    draft.gradient_checkpointing_enable()
    runtime = build_objective_model(
        draft,
        attention_backend=backend,
        options={
            "num_anchors": args.anchors,
            "use_captured_anchors": True,
            "loss_decay_gamma": 7.0,
            "context_top_k": size,
            "context_window": size,
            "context_ema_alpha": alpha,
            "context_chunk_size": 64 if args.arm == CHUNK_ARM else 0,
        },
    )
    if args.layer_trial:
        memory = args.arm if args.arm in MEMORY_MODES else None
        history = LayerHistory(LAYOUTS[args.arm], memory)
        runtime.objective = LayerTrialObjective(
            **vars(runtime.objective), history=history
        )
        if memory:
            runtime.history_reader = HistoryReader(
                draft.config.draft.hidden_size,
                memory,
                device=target.device,
                dtype=torch.float32,
            )
            draft.backbone.layers[MEMORY_LAYER].register_forward_hook(
                runtime.history_reader.inject
            )
    return runtime, origin


def train_arm(args, report):
    started = time.monotonic()
    torch.manual_seed(SEED)
    lock = None
    if args.gpu_lock:
        from fcntl import LOCK_EX, LOCK_UN, flock

        lock = args.gpu_lock.open("ab")
        flock(lock, LOCK_EX)
    runtime, origin = draft_for_training(args)
    settings = (0, 0.0) if args.layer_trial else ARMS[args.arm]
    batch_size, total_steps = args.batch, args.steps
    params = [p for p in runtime.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-6, fused=True)
    step, trained = args.resume_step, 0
    optimizer_file = args.run / "models" / args.arm / "optimizer-latest.pt"
    optimizer_reset = False
    if step:
        if optimizer_file.is_file():
            saved = torch.load(
                optimizer_file, weights_only=True, map_location="cpu", mmap=True
            )
            if saved["step"] != step:
                raise ValueError(f"Optimizer snapshot does not match step {step}")
            optimizer.load_state_dict(saved["optimizer"])
            del saved
        elif args.allow_optimizer_reset:
            optimizer_reset = True
        else:
            raise FileNotFoundError(optimizer_file)
        log(
            "resume_ready",
            arm=args.arm,
            step=step,
            optimizer_reset=optimizer_reset,
            checkpoint=str(origin),
        )
    if lock:
        for state in optimizer.state.values():
            for name, value in state.items():
                state[name] = value.cpu()
        torch.cuda.empty_cache()
        flock(lock, LOCK_UN)
    losses = []
    validation = []
    report.update(
        checkpoint=str(origin) if step else None,
        initialization=str(origin),
        steps=step,
        optimizer_reset=optimizer_reset,
        validation=[],
    )
    for job in json_rows(args.run / "data" / "schedule.jsonl"):
        sequence, training = job["sequence"], job["train"]
        if sequence < args.start_sequence:
            continue
        path = args.queue / f"{sequence}.pt"
        while not path.is_file():
            time.sleep(0.25)
        if lock:
            flock(lock, LOCK_EX)
        with (
            torch.set_grad_enabled(training),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            record = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            batch = {key: value[None].to("cuda") for key, value in record.items()}
            runtime.train(training)
            result = runtime(
                batch,
                step=step,
                total_steps=total_steps,
                collect_detailed_metrics=False,
            )
            loss = result.loss
        if training:
            (loss / batch_size).backward()
            losses.append(loss.detach().item())
            trained += 1
            if trained % batch_size == 0:
                step += 1
                warm = min(1.0, step / max(1, 0.04 * total_steps))
                phase = (step - 1) / max(1, total_steps - 1)
                optimizer.param_groups[0]["lr"] = (
                    5e-6 * warm * (0.2 + 0.4 * (1 + math.cos(math.pi * phase)))
                )
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                if lock:
                    for state in optimizer.state.values():
                        for name, value in state.items():
                            state[name] = value.to("cuda")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if lock:
                    for state in optimizer.state.values():
                        for name, value in state.items():
                            state[name] = value.cpu()
                if step <= args.resume_step + 3 or step % 8 == 0:
                    log(
                        "update",
                        arm=args.arm,
                        step=step,
                        total_steps=total_steps,
                        loss=sum(losses) / len(losses),
                        peak_gpu_mib=torch.cuda.max_memory_allocated() // 2**20,
                        elapsed_seconds=round(time.monotonic() - started, 3),
                    )
                losses.clear()
        else:
            accepted, anchors = result.ratios["accepted_draft_tokens"]
            validation.append((loss.item(), accepted.item(), anchors.item()))
            if job["end_validation"]:
                metrics = {
                    "step": step,
                    "loss": sum(row[0] for row in validation) / len(validation),
                    "teacher_forced_advance": 1
                    + sum(row[1] for row in validation)
                    / max(1, sum(row[2] for row in validation)),
                }
                validation.clear()
                log("validation", arm=args.arm, **metrics)
                report["validation"].append(metrics)
                checkpoint = args.run / "models" / args.arm / f"step-{step:05d}"
                save_draft(runtime.draft_model, checkpoint)
                size, alpha = settings
                recipe = {
                    "steps": step,
                    "settings": {
                        "target_window": (
                            2048 if args.arm == "stock_window2048" else None
                        )
                    },
                }
                if size:
                    recipe["settings"].update(
                        ema_context="sum_across_target_layers",
                        topk=2 * size,
                        recent_window=size,
                        ema_alpha=alpha,
                        beta=0.9,
                        chunk_size=64 if args.arm == CHUNK_ARM else 0,
                    )
                if args.layer_trial:
                    history = runtime.objective.history
                    recipe["settings"].update(
                        layer_history=history.modes, history_reader=history.memory
                    )
                    if history.memory:
                        torch.save(
                            runtime.history_reader.state_dict(),
                            checkpoint / "history_reader.pt",
                        )
                (checkpoint / "dflash_context.json").write_text(
                    json.dumps(recipe) + "\n"
                )
                if args.save_optimizer:
                    temporary = optimizer_file.with_suffix(".tmp")
                    torch.save(
                        {"step": step, "optimizer": optimizer.state_dict()}, temporary
                    )
                    temporary.replace(optimizer_file)
                report.update(checkpoint=str(checkpoint), steps=step)
        del record, batch, result, loss
        if lock:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            flock(lock, LOCK_UN)
        ack = args.queue / f"{args.arm}.ack"
        temporary = ack.with_suffix(".tmp")
        temporary.write_text(str(sequence + 1), encoding="utf-8")
        temporary.replace(ack)
    if step != total_steps:
        raise ValueError(f"Expected {total_steps} steps, trained {step}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", choices=("regenerate", "produce", "train"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--arm", choices=(*ARMS, *LAYOUTS))
    parser.add_argument(
        "--arms", nargs="+", choices=(*ARMS, *LAYOUTS), default=DEFAULT_ARMS
    )
    parser.add_argument("--layer-trial", action="store_true")
    parser.add_argument("--anchors", type=int, default=16)
    parser.add_argument("--match-eager", action="store_true")
    parser.add_argument("--capture-after", type=Path)
    parser.add_argument("--start-sequence", type=int, default=0)
    parser.add_argument("--resume-step", type=int, default=0)
    parser.add_argument("--allow-optimizer-reset", action="store_true")
    parser.add_argument("--save-optimizer", action="store_true")
    parser.add_argument("--gpu-lock", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--producers", type=int, default=1)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--chunk-size", type=int, default=512)
    args = parser.parse_args()
    torch.set_num_threads(2)
    name = (
        f"regen-{args.rank}"
        if args.worker == "regenerate"
        else f"train-{args.arm}" if args.arm else f"capture-{args.rank}"
    )
    with experiment_report(args.run / "reports" / f"{name}.json", name) as report:
        {"regenerate": regenerate, "produce": produce, "train": train_arm}[args.worker](
            args, report
        )


if __name__ == "__main__":
    main()
