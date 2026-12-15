"""Small fixed-anchor comparison using the published Qwen3.8 DFlash2 weights."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import random

import numpy as np
import torch
from transformers import DynamicCache

from specforge.algorithms.objectives.dflash_context import EMAContext, selected_layer_inputs
from specforge.modeling.draft.layers.attention.backends.dense import EagerAttentionBackend
from specforge.modeling.draft.layers.attention.kv import AttentionKV
from specforge.modeling.draft.layers.inputs import LayerInputs

from .data import load_longspec_requests, sha256
from .decode import DraftContextCache, propose
from .evaluate import load_draft
from .qwen4 import load_target
from .qwen4_full import execute, log, wait_for_report
from .report import experiment_report
from .target_ema import target_attention_ema, target_features


POINTS = ("E",) * 5
LAYER_ORDERS = {
    "published_window": ("W",) * 5,
    "ema_all": POINTS,
    "swa_swa_ema_chunk_ema": ("W", "W", "E", "C", "E"),
    "ema_chunk_ema_swa_swa": ("E", "C", "E", "W", "W"),
    "swa_swa_ema_ema_full": ("W", "W", "E", "E", "F"),
    "full_ema_ema_swa_swa": ("F", "E", "E", "W", "W"),
    "ema_ema_ema_ema_full": ("E", "E", "E", "E", "F"),
    "ema_ema_ema_ema_wide": ("E", "E", "E", "E", "E4"),
    "wide_ema_ema_ema_ema": ("E4", "E", "E", "E", "E"),
    "budget_matched_deep_wide": ("W1", "W1", "E", "E", "E4"),
}
SETTINGS = {key: (value, 0.0, None) for key, value in LAYER_ORDERS.items()}
SETTINGS.update({f"constant_{alpha}": (POINTS, alpha, None) for alpha in (0.25, 0.5)})
SETTINGS.update({
    f"exp_{alpha}_h{half_life}": (POINTS, alpha, half_life)
    for alpha in (0.15, 0.3, 0.5) for half_life in (128, 512, 2048)
})
PAIRS = ("0,2", "3,4", "5,6")
POLICIES = {
    "E": EMAContext(1024, 1024),
    "E4": EMAContext(3072, 1024),
    "C": EMAContext(1024, 1024, chunk_size=64),
}


class DistanceMixBackend(EagerAttentionBackend):
    half_life = None

    def prepare(self, layout, **kwargs):
        mask, active = super().prepare(layout, **kwargs)
        if self.half_life is not None and layout.history_prior is not None:
            width = layout.history_prior.shape[-1]
            distance = layout.query_positions[:, :1] - layout.key_positions[:, :width]
            alpha = layout.history_mix * torch.exp2(-distance.float() / self.half_life)
            mask = replace(mask, history_mix=alpha[:, None, None, :])
        return mask, active


def prepare_entries(cache, modes, position_sets, scores, queries, alpha):
    layouts = {}
    for mode in set(modes):
        index = position_sets[mode]
        layout = selected_layer_inputs(
            cache.draft.config.draft, index[None], queries,
            queries.new_ones(1, dtype=torch.bool),
            scores=scores[index][None] if alpha else None,
            alpha=alpha,
        )[0].attention_layout
        if mode in ("W", "W1"):
            width = 2048 if mode == "W" else 1024
            distance = queries[:, :, None] - layout.key_positions[:, None, :]
            layout = replace(
                layout, context_blocks=None,
                visibility=(distance.abs() < width)[:, None],
            )
        layouts[mode] = layout
    entries = []
    for mode, storage in zip(modes, cache.storage, strict=True):
        index = position_sets[mode]
        if mode == "F":
            key, value = storage.key[:, :, :cache.length], storage.value[:, :, :cache.length]
        else:
            key, value = (x.index_select(2, index) for x in (storage.key, storage.value))
        entries.append(LayerInputs(
            position_ids=queries, attention_layout=layouts[mode], kv_prefix=AttentionKV(key, value),
        ))
    return tuple(entries)


def replay(target, draft, backend, ids, *, continuation, stride, head=None, reference=None):
    spec = draft.config.draft.spec_config
    layers = tuple(spec.target_features.target_layer_ids)
    block = spec.protocol.num_model_slots
    assert block == 8
    cache = DynamicCache(config=target.config)
    context = DraftContextCache(draft, len(ids) + continuation)
    ema = target_attention_ema(target, layers)
    prompt = torch.tensor(ids, device=target.device)[None]
    if head is not None:
        head.reset(len(ids) + continuation)

    def append(features):
        if head is not None:
            head.append(features, context.length)
        context.append(features)

    for start in range(0, len(ids), 512):
        chunk = prompt[:, start:start + 512]
        output = target.model(
            chunk, past_key_values=cache, use_cache=True, output_hidden_states=True,
            capture_attention=start + chunk.shape[1] > len(ids) - 128,
        )
        append(target_features(output, layers))
        ema.commit(output, start, chunk.shape[1], from_position=max(0, len(ids) - 128))
    if reference is not None:
        reference = torch.as_tensor(reference, device=prompt.device).reshape(1, -1)
        if reference.shape[1] != continuation:
            raise ValueError("Recorded continuation length does not match replay")
        anchor = reference[:, :1]
    else:
        anchor = target.lm_head(output.last_hidden_state[:, -1:]).argmax(-1).to(prompt.device)
    eos = target.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else (eos,))
    predictions = []
    committed, pending_features = [], []
    for offset in range(continuation):
        token = anchor.item()
        if token in eos and reference is None:
            break
        committed.append(token)
        absolute = len(ids) + offset
        if offset % stride == 0 and offset + block <= continuation:
            if pending_features:
                append(torch.cat(pending_features, dim=1))
                pending_features.clear()
            scores = ema.prefix_scores()
            assert scores.numel() == absolute == context.length
            rows = torch.arange(absolute, device=prompt.device)
            position_sets = {
                "F": rows, "W": rows[-2048:], "W1": rows[-1024:],
                **{k: policy.select(scores) for k, policy in POLICIES.items()},
            }
            queries = torch.arange(absolute, absolute + block, device=prompt.device)[None]
            draft_ids = torch.full_like(queries, spec.target_features.mask_token_id)
            draft_ids[:, :1] = anchor
            embedded = draft.embed_tokens(draft_ids)
            if head is None:
                candidates = {}
                for name, (modes, alpha, half_life) in SETTINGS.items():
                    backend.half_life = half_life
                    entries = prepare_entries(context, modes, position_sets, scores, queries, alpha)
                    hidden = draft.backbone(embedded, entries)
                    candidates[name] = propose(draft, hidden[:, 1:], anchor).flatten()
            else:
                previous = ids[-1] if offset == 0 else committed[offset - 1]
                candidates = head.paths(context, position_sets, scores, queries, anchor, embedded, previous)
            if candidates:
                names = list(candidates)
                predictions.append((offset, dict(zip(
                    names, torch.stack(list(candidates.values())).tolist(), strict=True,
                ))))
        output = target.model(
            anchor, past_key_values=cache, use_cache=True, output_hidden_states=True,
        )
        pending_features.append(target_features(output, layers))
        ema.commit(output, absolute, 1)
        if reference is not None:
            anchor = reference[:, offset + 1:offset + 2]
        else:
            anchor = target.lm_head(output.last_hidden_state).argmax(-1).to(prompt.device)
    usable = [(offset, pred) for offset, pred in predictions if offset + block <= len(committed)]
    results = {}
    for name in SETTINGS if head is None else head.settings:
        prefix_lengths = []
        for offset, pred in usable:
            gold = committed[offset + 1:offset + block]
            prefix_lengths.append(next(
                (i for i, (a, b) in enumerate(zip(pred[name], gold, strict=True)) if a != b),
                block - 1,
            ))
        results[name] = prefix_lengths
    return results


def sample_docs(rows, count):
    by_domain = defaultdict(list)
    for row in rows:
        by_domain[row["domain"]].append(row)
    rng = random.Random(20261214)
    return [row for domain, items in sorted(by_domain.items()) for row in rng.sample(items, count)]


def summarize(documents, length):
    eligible = [doc for doc in documents if doc["acceptance"]["ema_all"]]
    rng = np.random.default_rng(20261214)
    domain_indices = defaultdict(list)
    for i, doc in enumerate(eligible):
        domain_indices[doc["domain"]].append(i)
    indices = np.concatenate([
        rng.choice(idx, size=(4096, len(idx)), replace=True) for idx in domain_indices.values()
    ], axis=1)
    values = {}
    for name in SETTINGS:
        per_doc = [doc["acceptance"][name] for doc in eligible]
        rounds = np.array([len(v) for v in per_doc])
        sums = np.array([sum(v) for v in per_doc])
        reaches = np.array([sum(k >= i for row in per_doc for k in row) for i in range(8)])
        values[name] = {
            "anchors": int(rounds.sum()), "mean_advance": 1 + float(sums.sum() / rounds.sum()),
            "prefix_probability": (reaches[1:] / reaches[0]).tolist(),
            "conditional_probability": [
                float(a / b) if b else None for a, b in zip(reaches[1:], reaches[:-1], strict=True)
            ],
            "read_positions_per_layer": [
                {"W": 2048, "W1": 1024, "E": 2048, "C": 2048, "E4": 4096, "F": length}[mode]
                for mode in SETTINGS[name][0]
            ],
            "bootstrap": sums[indices].sum(axis=1) / rounds[indices].sum(axis=1),
        }
    control = values["ema_all"]["bootstrap"].copy()
    for v in values.values():
        v["delta_vs_ema_ci95"] = np.quantile(v.pop("bootstrap") - control, [0.025, 0.975]).tolist()
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--documents-per-domain", type=int, default=4)
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--continuation", type=int, default=96)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    stage = "full" if args.shard is None else f"replay-{args.shard}"
    with experiment_report(args.run / "reports" / f"{stage}.json", "qwen38_context_replay") as report:
        checkpoint = args.source / "initialization" / "global"
        manifest = args.source / "data" / "benchmark.json"
        rows, protocol = load_longspec_requests(manifest, "dev", args.length)
        docs = sample_docs(rows, args.documents_per_domain)
        report.update(dataset=protocol, checkpoint=str(checkpoint), settings=SETTINGS)
        if args.shard is None:
            weights = sha256(checkpoint / "model.safetensors")
            if weights != sha256(checkpoint.parent / "stock" / "model.safetensors"):
                raise RuntimeError("Global checkpoint tensors differ from the published window copy")
            report.update(weights_sha256=weights, documents=len(docs), target=str(args.target))
            (args.run / "logs").mkdir(exist_ok=True)
            jobs = {
                f"replay-{i}": (pair, "qwen38_context_replay", [
                    args.run, "--source", args.source, "--target", args.target,
                    "--length", args.length, "--documents-per-domain", args.documents_per_domain,
                    "--continuation", args.continuation, "--stride", args.stride, "--shard", i,
                ])
                for i, pair in enumerate(PAIRS)
            }
            execute(jobs, args.run)
            records = [row for name in jobs for row in wait_for_report(
                args.run / "reports" / f"{name}.json"
            )["records"]]
            report.update(records=records, metrics=summarize(records, args.length))
            return
        from specforge.modeling.draft.hf_config import SpecForgeDraftConfig

        layers = SpecForgeDraftConfig.from_json_file(
            checkpoint / "config.json"
        ).draft.spec_config.target_features.target_layer_ids
        target = load_target(args.target, layers, capture_ema=True, max_gpu_weight_gib=32)
        backend = DistanceMixBackend()
        draft = load_draft(checkpoint, target, backend)
        report["records"] = []
        with torch.inference_mode():
            for doc in docs[args.shard::len(PAIRS)]:
                values = replay(target, draft, backend, doc["ids"],
                                continuation=args.continuation, stride=args.stride)
                report["records"].append({
                    "source_id": doc["source_id"], "domain": doc["domain"], "acceptance": values,
                })
                log("replay_completed", source_id=doc["source_id"], domain=doc["domain"],
                    anchors=len(values["ema_all"]), shard=args.shard)


if __name__ == "__main__":
    main()
