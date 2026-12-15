#!/usr/bin/env python3
"""Capture Qwen3 LongSpec features once for the matched DFlash training arms."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import DynamicCache

from specforge.algorithms.objectives.dflash_context import EMAContext
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig

from .decode import greedy_reference
from .qwen4 import HYBRID_QWEN_TYPES, load_target
from .report import experiment_report
from .target_ema import target_attention_ema, target_features

LAYERS = (1, 9, 17, 25, 33)
POLICIES = tuple(EMAContext(size, size) for size in (256, 512, 1024))
BLOCK_SIZE = 16


@torch.inference_mode()
def capture(
    target,
    row,
    *,
    anchors,
    epoch,
    chunk_size,
    layers=LAYERS,
    block_size=BLOCK_SIZE,
    policies=POLICIES,
    history=None,
):
    prompt, response = row["prompt_ids"], row["response_ids"]
    if not prompt or len(response) < block_size:
        raise ValueError(
            f"{row['id']}: need a nonempty prefix and a supervised draft block"
        )
    candidates = range(len(prompt), len(prompt) + len(response) - block_size + 1)
    rng = random.Random(f"120732:{row['id']}:{epoch}")
    positions = sorted(rng.sample(candidates, min(anchors, len(candidates))))
    ids = torch.tensor(prompt + response)
    stop = positions[-1]
    inputs = ids[:stop].unsqueeze(0).to(target.device)
    cache = DynamicCache(config=target.config)
    ema = target_attention_ema(target, layers)
    chunks = []
    selections = {key: [] for policy in policies for key in policy.feature_keys}
    if history is not None:
        selections.update({key: [] for key in history.modes})
    next_anchor = 0
    ends = set(range(chunk_size, stop, chunk_size)) | {stop}
    if history is not None:
        ends.update(positions)
    start = 0
    for end in sorted(ends):
        capture_opts = (
            {"capture_attention": end > len(prompt) - 128}
            if target.config.model_type in HYBRID_QWEN_TYPES
            else {}
        )
        output = target.model(
            inputs[:, start:end],
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=True,
            **capture_opts,
        )
        chunks.append(target_features(output, layers)[0].cpu())
        if history is not None:
            history.update(cache, start, end)
        cursor = max(start, len(prompt) - 128)
        while cursor < end:
            boundary = min(end, positions[next_anchor])
            ema.commit(output, start, boundary - start, from_position=cursor)
            if boundary == positions[next_anchor]:
                scores = ema.prefix_scores()
                for policy in policies:
                    indices_key, scores_key = policy.feature_keys
                    selected = policy.select(scores)
                    pad = policy.budget - selected.numel()
                    selections[indices_key].append(
                        F.pad(selected.cpu(), (0, pad), value=-1)
                    )
                    selections[scores_key].append(
                        F.pad(scores[selected].cpu(), (0, pad))
                    )
                if history is not None:
                    for key in history.modes:
                        selections[key].append(history.read(cache, key).cpu())
                next_anchor += 1
            cursor = boundary
        del output
        start = end
    if next_anchor != len(positions):
        raise RuntimeError("the capture missed a supervised anchor")
    # Rows at and after the final anchor provide labels only.
    hidden = torch.cat(
        (*chunks, chunks[0].new_zeros(ids.numel() - stop, chunks[0].shape[-1]))
    )
    return {
        "input_ids": ids,
        "loss_mask": torch.arange(ids.numel()) >= len(prompt),
        "hidden_states": hidden,
        "dflash_capture_anchors": torch.tensor(positions),
        **{key: torch.stack(values) for key, values in selections.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="Qwen/Qwen3-8B")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--anchors", type=int, default=16)
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--regenerate-max-new", type=int)
    parser.add_argument(
        "--draft-checkpoint",
        type=Path,
        help="Use its block size and target capture layers",
    )
    args = parser.parse_args()
    if min(args.anchors, args.chunk_size) < 1 or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("anchors, chunk-size and limit must be positive")
    if args.regenerate_max_new is not None and args.regenerate_max_new < 64:
        parser.error("regenerate-max-new must be at least 64")
    with experiment_report(
        args.output_dir / "reports" / "capture.json", "dflash_ema_capture"
    ) as report:
        output = args.output_dir / "features"
        output.mkdir(parents=True, exist_ok=True)
        report.update(
            features=str(output), input=str(args.input), target=args.target, records=0
        )
        if any(output.glob("*.ckpt")):
            raise FileExistsError(
                f"capture destination already contains features: {output}"
            )
        layers, block_size = LAYERS, BLOCK_SIZE
        if args.draft_checkpoint:
            spec = SpecForgeDraftConfig.from_json_file(
                args.draft_checkpoint / "config.json"
            ).draft.spec_config
            layers, block_size = (
                spec.target_features.target_layer_ids,
                spec.protocol.num_model_slots,
            )
        target = load_target(args.target, layers, capture_ema=True)
        eos_id = target.generation_config.eos_token_id
        eos = set(eos_id if isinstance(eos_id, list) else [eos_id]) - {None}
        with args.input.open(encoding="utf-8") as source:
            for index, line in enumerate(source):
                if args.limit is not None and index >= args.limit:
                    break
                row = json.loads(line)
                if args.regenerate_max_new is not None:
                    prompt = torch.tensor([row["prompt_ids"]], device=target.device)
                    response = greedy_reference(
                        target,
                        prompt,
                        limit=args.regenerate_max_new,
                        eos=eos,
                        chunk_size=args.chunk_size,
                        min_new=64,
                    )
                    row["response_ids"] = (
                        response[:-1] if response[-1] in eos else response
                    )
                record = capture(
                    target,
                    row,
                    anchors=args.anchors,
                    epoch=args.epoch,
                    chunk_size=args.chunk_size,
                    layers=layers,
                    block_size=block_size,
                )
                destination = output / f"{index:08d}.ckpt"
                temporary = destination.with_suffix(".tmp")
                torch.save(record, temporary)
                temporary.replace(destination)
                report["records"] += 1
        if not report["records"]:
            raise ValueError("no LongSpec training records were read")


if __name__ == "__main__":
    main()
