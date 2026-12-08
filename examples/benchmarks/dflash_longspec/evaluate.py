#!/usr/bin/env python3
"""Evaluate a native SpecForge DFlash checkpoint on frozen LongSpec prompts."""

import argparse
import hashlib
import json
from itertools import zip_longest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from specforge.algorithms.objectives.dflash_context import EMAContext
from specforge.checkpoint.tensors import TensorStore
from specforge.modeling import build_draft_model
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig

from .data import load_longspec_requests
from .decode import decode, greedy_reference
from .report import experiment_report


def load_draft(checkpoint, target, backend):
    config = SpecForgeDraftConfig.from_json_file(checkpoint / "config.json")
    if config.draft.architecture != "DFlashDraftModel":
        raise ValueError("expected a canonical DFlash artifact")
    store = TensorStore(checkpoint)
    draft = build_draft_model(
        config.draft,
        backend=backend,
        device=target.device,
        dtype=target.lm_head.weight.dtype,
    )
    draft.load_state_dict({key: store.read(key) for key in store.metadata}, strict=True)
    draft.embed_tokens.load_target_weight(target.get_input_embeddings().weight)
    draft.lm_head.load_target_weight(target.get_output_embeddings().weight)
    return draft.eval()


def make_policy(args, settings):
    if args.top_k is not None or args.window is not None or args.alpha is not None:
        return EMAContext(args.top_k, args.window, args.alpha or 0.0)
    if settings.get("ema_context") != "sum_across_target_layers":
        return None
    window = settings["recent_window"]
    return EMAContext(settings["topk"] - window, window, settings.get("ema_alpha", 0.0))


def resolve_tap_library(policy, *, library=None, disabled=False):
    if disabled or policy is None:
        if library is not None:
            raise ValueError("a CUTLASS tap library requires EMA context selection")
        return None
    version = torch.__version__.partition("+")[0]
    source = Path(__file__).with_name("cutlass_tap")
    path = library if library is not None else source / f"tap_gqa-{version}.so"
    if not path.is_file():
        raise FileNotFoundError(
            f"EMA defaults to the CUTLASS tap. Build {path} with "
            f"`bash {source / 'build.sh'} /path/to/cutlass {path}`. "
            "Use --no-cutlass-tap for an explicit QK recomputation control."
        )
    return path


def aggregate(rows):
    rounds = [item for row in rows for item in row["rounds"]]
    tokens = sum(row["generated_tokens"] for row in rows)
    decode_seconds = sum(row["decode_seconds"] for row in rows)
    prefill = sum(
        row["target_prefill_seconds"] + row["signal_prefill_seconds"] for row in rows
    )
    return {
        "documents": len(rows),
        "generated_tokens": tokens,
        "verification_rounds": len(rounds),
        "mean_accepted_proposals": sum(item["accepted"] for item in rounds)
        / max(1, len(rounds)),
        "decode_tokens_per_second": tokens / decode_seconds,
        "end_to_end_tokens_per_second": tokens / (decode_seconds + prefill),
        **(
            {
                "greedy_exact_matches": sum(
                    row["first_greedy_difference"] is None for row in rows
                )
            }
            if "first_greedy_difference" in rows[0]
            else {}
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="Qwen/Qwen3-8B")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--max-new", type=int, default=2048)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--window", type=int)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--compare-greedy", action="store_true")
    parser.add_argument("--audit-logits", action="store_true")
    cutlass = parser.add_mutually_exclusive_group()
    cutlass.add_argument(
        "--cutlass-tap-library", type=Path, help="Override the versioned tap library"
    )
    cutlass.add_argument(
        "--no-cutlass-tap", action="store_true", help="Recompute QK for the EMA control"
    )
    args = parser.parse_args()
    if args.max_new < 1 or (args.limit is not None and args.limit < 1):
        parser.error("max-new and limit must be positive")
    with experiment_report(
        args.output_dir / "reports" / "evaluation.json", "dflash_longspec"
    ) as report:
        samples, protocol = load_longspec_requests(
            args.manifest, args.split, args.length
        )
        recipe_path = args.checkpoint / "dflash_context.json"
        recipe = (
            json.loads(recipe_path.read_text(encoding="utf-8"))
            if recipe_path.is_file()
            else {}
        )
        policy = make_policy(args, recipe.get("settings", {}))
        library = resolve_tap_library(
            policy, library=args.cutlass_tap_library, disabled=args.no_cutlass_tap
        )
        target = (
            AutoModelForCausalLM.from_pretrained(
                args.target,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to("cuda")
            .eval()
        )
        draft = load_draft(
            args.checkpoint, target, "eager" if policy and policy.alpha else "sdpa"
        )
        eos = target.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        tap = None
        if library is not None:
            from .cutlass_tap import CutlassAttentionTap

            layers = draft.config.draft.spec_config.target_features.target_layer_ids
            tap = CutlassAttentionTap(target, layers, library)
        samples_path = args.output_dir / "samples.jsonl"
        report.update(
            protocol=protocol,
            checkpoint=str(args.checkpoint),
            steps=recipe.get("steps"),
            max_new=args.max_new,
            cutlass=bool(tap),
            ema_source="cutlass" if tap else "recomputed_qk" if policy else "none",
            samples=str(samples_path),
            top_k=policy.top_k if policy else None,
            window=policy.window if policy else None,
            alpha=policy.alpha if policy else None,
            audit_logits=args.audit_logits,
            documents=0,
        )
        rows = []
        with samples_path.open("w", encoding="utf-8") as stream:
            for sample in samples[: args.limit]:
                prompt = torch.tensor([sample["ids"]], device=target.device)
                tokens, timings = decode(
                    target,
                    draft,
                    prompt,
                    limit=args.max_new,
                    eos=eos,
                    policy=policy,
                    tap=tap,
                    audit_logits=args.audit_logits,
                )
                row = {
                    **timings,
                    "source_id": sample["source_id"],
                    "domain": sample["domain"],
                    "generated_tokens": len(tokens),
                    "generated_sha256": hashlib.sha256(
                        json.dumps(tokens).encode()
                    ).hexdigest(),
                }
                if args.compare_greedy:
                    reference = greedy_reference(
                        target, prompt, limit=args.max_new, eos=eos
                    )
                    row["first_greedy_difference"] = next(
                        (
                            index
                            for index, (a, b) in enumerate(
                                zip_longest(tokens, reference)
                            )
                            if a != b
                        ),
                        None,
                    )
                rows.append(row)
                report["documents"] = len(rows)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
        report["metrics"] = aggregate(rows)


if __name__ == "__main__":
    main()
