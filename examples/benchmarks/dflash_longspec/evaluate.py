#!/usr/bin/env python3
"""Evaluate a native SpecForge DFlash checkpoint on frozen LongSpec prompts."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import torch
from transformers import AutoConfig

from specforge.algorithms.objectives.dflash_context import EMAContext
from specforge.checkpoint.tensors import TensorStore
from specforge.modeling import build_draft_model
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig

from .data import load_frozen_requests, load_longspec_requests
from .decode import decode, greedy_reference
from .layer_trial import HistoryReader, LayerHistory, MEMORY_LAYER
from .qwen4 import load_target
from .report import experiment_report


def load_draft(checkpoint, target, backend, *, trainable_dtype=None):
    config = SpecForgeDraftConfig.from_json_file(checkpoint / "config.json")
    if config.draft.architecture not in {"DFlashDraftModel", "DFlash2DraftModel"}:
        raise ValueError("expected a canonical DFlash or DFlash2 artifact")
    store = TensorStore(checkpoint)
    draft = build_draft_model(
        config.draft,
        backend=backend,
        device=target.device,
        dtype=target.lm_head.weight.dtype,
    )
    if trainable_dtype is not None:
        for parameter in draft.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.to(trainable_dtype)
    draft.load_state_dict({key: store.read(key) for key in store.metadata}, strict=True)
    draft.embed_tokens.load_target_weight(target.get_input_embeddings().weight)
    draft.lm_head.load_target_weight(target.get_output_embeddings().weight)
    settings = checkpoint / "dflash_context.json"
    settings = (
        json.loads(settings.read_text()).get("settings", {})
        if settings.is_file()
        else {}
    )
    if "layer_history" in settings:
        history = LayerHistory(
            tuple(settings["layer_history"]), settings.get("history_reader")
        )
        draft.trial_history = history
        if history.memory:
            reader = HistoryReader(
                config.draft.hidden_size,
                history.memory,
                device=target.device,
                dtype=target.lm_head.weight.dtype,
            )
            reader.load_state_dict(
                torch.load(
                    checkpoint / "history_reader.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            draft.backbone.layers[MEMORY_LAYER].register_forward_hook(
                reader.eval().inject
            )
    return draft.eval()


def make_policy(args, settings):
    if args.top_k is not None or args.window is not None or args.alpha is not None:
        return EMAContext(args.top_k, args.window, args.alpha or 0.0, args.chunk_size)
    if settings.get("ema_context") != "sum_across_target_layers":
        return None
    window = settings["recent_window"]
    return EMAContext(
        settings["topk"] - window,
        window,
        settings.get("ema_alpha", 0.0),
        settings.get("chunk_size", 0),
    )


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
    mean_accepted = sum(item["accepted"] for item in rounds) / max(1, len(rounds))
    return {
        "documents": len(rows),
        "generated_tokens": tokens,
        "verification_rounds": len(rounds),
        "mean_accepted_proposals": mean_accepted,
        "mean_accept_length": mean_accepted + 1,
        "first_proposal_acceptance": sum(item["accepted"] > 0 for item in rounds)
        / max(1, len(rounds)),
        "decode_tokens_per_second": tokens / decode_seconds,
        "end_to_end_tokens_per_second": tokens / (decode_seconds + prefill),
        "target_verification_share_of_decode": sum(
            item["verify_ms"] for item in rounds
        ) / (1000 * decode_seconds),
        **(
            {
                "target_forwards": sum(item["target_forwards"] for item in rounds),
                "mean_target_forwards_per_round": sum(
                    item["target_forwards"] for item in rounds
                ) / len(rounds),
            }
            if rounds and "target_forwards" in rounds[0]
            else {}
        ),
        **{
            f"mean_{key}": sum(item[key] for item in rounds) / len(rounds)
            for key in ("gather_ms", "draft_ms", "verify_ms", "stats_ms")
            if rounds
        },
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
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--requests-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--max-new", type=int, default=2048)
    parser.add_argument("--prefill-chunk-size", type=int, default=512)
    parser.add_argument("--target-weight-gib", type=int, default=70)
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--limit", type=int)
    cohort.add_argument("--documents-per-domain", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--window", type=int)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--chunk-size", type=int, default=0)
    parser.add_argument("--draft-backend", choices=("eager", "sdpa"))
    parser.add_argument("--compare-greedy", action="store_true")
    parser.add_argument("--audit-logits", action="store_true")
    parser.add_argument("--verification", choices=("block", "serial"), default="block")
    cutlass = parser.add_mutually_exclusive_group()
    cutlass.add_argument(
        "--cutlass-tap-library", type=Path, help="Override the versioned tap library"
    )
    cutlass.add_argument(
        "--no-cutlass-tap", action="store_true", help="Recompute QK for the EMA control"
    )
    args = parser.parse_args()
    if any(
        value is not None and value < 1
        for value in (
            args.max_new, args.limit, args.documents_per_domain,
            args.prefill_chunk_size, args.target_weight_gib,
        )
    ):
        parser.error("max-new and cohort sizes must be positive")
    with experiment_report(
        args.output_dir / "reports" / "evaluation.json", "dflash_longspec"
    ) as report:
        if args.requests_manifest is None:
            samples, protocol = load_longspec_requests(
                args.manifest, args.split, args.length
            )
        else:
            if args.split != "test" or args.documents_per_domain is not None:
                parser.error("Frozen request manifests support only the test cohort")
            samples, protocol = load_frozen_requests(
                args.requests_manifest, args.length, args.max_new
            )
        if args.documents_per_domain is not None:
            counts = Counter()
            cohort = []
            for sample in samples:
                domain = sample["domain"]
                if counts[domain] < args.documents_per_domain:
                    cohort.append(sample)
                    counts[domain] += 1
            if any(
                counts[domain] != args.documents_per_domain
                for domain in ("book", "arxiv", "code")
            ):
                raise ValueError(
                    "requested cohort exceeds available LongSpec documents"
                )
            samples = cohort
        samples = samples[: args.limit]
        recipe_path = args.checkpoint / "dflash_context.json"
        recipe = (
            json.loads(recipe_path.read_text(encoding="utf-8"))
            if recipe_path.is_file()
            else {}
        )
        policy = make_policy(args, recipe.get("settings", {}))
        target_type = AutoConfig.from_pretrained(args.target).model_type
        hybrid = target_type in {"qwen4_moe", "qwen3_5"}
        if hybrid and (args.cutlass_tap_library or args.no_cutlass_tap):
            raise ValueError("the CUTLASS override applies to Qwen3 only")
        library = (
            None
            if hybrid
            else resolve_tap_library(
                policy, library=args.cutlass_tap_library, disabled=args.no_cutlass_tap
            )
        )
        config = SpecForgeDraftConfig.from_json_file(args.checkpoint / "config.json")
        layers = config.draft.spec_config.target_features.target_layer_ids
        target = load_target(
            args.target,
            layers,
            capture_ema=policy is not None
            or any(
                mode in ("E2", "P2")
                for mode in recipe.get("settings", {}).get("layer_history", ())
            ),
            max_gpu_weight_gib=args.target_weight_gib,
        )
        draft = load_draft(
            args.checkpoint,
            target,
            args.draft_backend or ("eager" if policy and policy.alpha else "sdpa"),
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
            target=args.target,
            steps=recipe.get("steps"),
            architecture=draft.config.draft.architecture,
            proposal=(
                "dflash2_greedy_chain"
                if hasattr(draft, "candidate_selector")
                else "dflash_greedy"
            ),
            cohort_documents=len(samples),
            max_new=args.max_new,
            prefill_chunk_size=args.prefill_chunk_size,
            target_weight_gib=args.target_weight_gib,
            cutlass=bool(tap),
            ema_source=(
                (
                    {"qwen4_moe": "qsa_weights", "qwen3_5": "eager_dense_weights"}.get(
                        target_type
                    )
                    or ("cutlass" if tap else "recomputed_qk")
                )
                if policy
                else "none"
            ),
            samples=str(samples_path),
            top_k=policy.top_k if policy else None,
            window=policy.window if policy else None,
            alpha=policy.alpha if policy else None,
            chunk_size=policy.chunk_size if policy else None,
            audit_logits=args.audit_logits,
            verification=args.verification,
            timing_scope=(
                "hf_serial_correctness"
                if args.verification == "serial"
                else "hf_block_reference"
            ),
            ema_layers=list(target.ema_layers) if policy and hybrid else None,
            documents=0,
            context_settings=recipe.get("settings", {}),
        )
        rows = []
        with samples_path.open("w", encoding="utf-8") as stream:
            for sample in samples:
                prompt = torch.tensor([sample["ids"]], device=target.device)
                tokens, timings = decode(
                    target,
                    draft,
                    prompt,
                    limit=args.max_new,
                    eos=eos,
                    policy=policy,
                    tap=tap,
                    chunk_size=args.prefill_chunk_size,
                    audit_logits=args.audit_logits,
                    verification=args.verification,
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
                        target, prompt, limit=args.max_new, eos=eos,
                        chunk_size=args.prefill_chunk_size,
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
