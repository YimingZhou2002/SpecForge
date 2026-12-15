"""Replay the released DS-V4.1 DFly2 correction head on frozen Qwen DFlash2."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from specforge.modeling.draft.hf_config import SpecForgeDraftConfig
from specforge.modeling.draft.layers.attention.backends.dense import EagerAttentionBackend

from .data import load_longspec_requests, sha256
from .decode import propose
from .evaluate import load_draft
from .qwen38_context_replay import PAIRS, prepare_entries, replay, sample_docs
from .qwen4 import load_target
from .qwen4_full import execute, log, wait_for_report
from .report import experiment_report


DONOR_REVISION = "018ab15e33c6af2a458f3a2bca25872e9ceb7e5a"
DONOR_SHA256 = "d66632d52303dfe31e3c983fcec50295ad10ed6c88e110ebdcdf4a9265ac936d"
READS = {"full": "F", "swa2048": "W", "ema1024_window1024": "E", "chunk64_window1024": "C"}
GAINS = (0.1, 0.3, 1.0)


def rotate(x, cos, sin):
    """DeepSeek interleaved RoPE over the tail of a latent or query head."""
    width = 2 * cos.shape[-1]
    a, b = x[..., -width:].float().unflatten(-1, (-1, 2)).unbind(-1)
    rotated = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)
    return torch.cat((x[..., :-width], rotated.to(x.dtype)), dim=-1)


class FrozenDFly2Head:
    settings = (
        "dflash2_selector", "unary_argmax", "donor_swiglu_g0.1", "donor_swiglu_g1.0",
        *(f"donor_{name}_g{gain}" for name in READS for gain in GAINS),
    )

    def __init__(self, draft, donor):
        self.draft = draft
        self.device = next(draft.parameters()).device
        self.weights = {
            k.removeprefix("model.hidden_correction."): v
            for k, v in load_file(donor / "correction.safetensors", device=str(self.device)).items()
        }
        config = json.loads((donor / "config.json").read_text())
        text = config["text_config"]
        self.hidden_size = text["hidden_size"]
        self.heads = text["num_attention_heads"]
        self.width = text["head_dim"]
        self.groups = text["o_groups"]
        self.eps = text["rms_norm_eps"]
        rope = config["dfly_config"]["rope"]
        if len(self.weights) != 17 or self.hidden_size != draft.config.draft.hidden_size:
            raise ValueError("Donor head tensors or Qwen hidden width differ from the tested pair")
        self.context_projection = self.weights["attention.kv_in.weight"][:, :self.hidden_size].contiguous()
        dim = text["qk_rope_head_dim"]
        theta = rope["theta"]
        pairs = torch.arange(dim // 2, device=self.device, dtype=torch.float32)
        freq = theta ** (-2 * pairs / dim)
        low = dim * math.log(rope["original_seq_len"] / (rope["beta_fast"] * 2 * math.pi))
        high = dim * math.log(rope["original_seq_len"] / (rope["beta_slow"] * 2 * math.pi))
        low = max(math.floor(low / (2 * math.log(theta))), 0)
        high = min(math.ceil(high / (2 * math.log(theta))), dim - 1)
        ramp = ((pairs - low) / max(high - low, 0.001)).clamp(0, 1)
        self.freq = freq * (1 - ramp + ramp / rope["factor"])

    def norm(self, x, name):
        x_fp = x.float()
        return (x_fp * torch.rsqrt(x_fp.square().mean(-1, keepdim=True) + self.eps)
                * self.weights[f"{name}.weight"]).to(x.dtype)

    def linear(self, x, name):
        return F.linear(x, self.weights[f"{name}.weight"])

    def reset(self, capacity):
        self.history = torch.empty(capacity, self.width, device=self.device, dtype=torch.float32)

    def append(self, features, start):
        # A donor-shaped latent from the deepest Qwen target tap. The history
        # bridge uses the hidden half of the donor's own latent projection.
        hidden = self.norm(features[0, :, -self.hidden_size:], "hidden_norm")
        stop = start + hidden.shape[0]
        positions = torch.arange(start, stop, device=self.device)
        angles = positions.float()[:, None] * self.freq
        latent = self.norm(F.linear(hidden, self.context_projection), "attention.kv_norm")
        self.history[start:stop].copy_(rotate(latent, angles.cos(), angles.sin()))

    def pair(self, hidden, previous):
        return torch.cat((
            self.norm(hidden, "hidden_norm"),
            self.norm(self.draft.embed_tokens(previous).reshape(-1), "embed_norm"),
        ))

    def swiglu(self, pair):
        return self.linear(F.silu(self.linear(pair, "gate_proj")) * self.linear(pair, "up_proj"),
                           "down_proj")

    def block_latent(self, pair, cos, sin):
        x = self.norm(self.linear(pair, "attention.kv_in"), "attention.kv_norm")
        return rotate(x, cos, sin).float()

    def read(self, query, latents, sink, bias=None, visible=None):
        logits = query @ latents.T * self.width**-0.5
        if bias is not None:
            logits = logits + bias
        if visible is not None:
            logits = logits.masked_fill(~visible, -torch.inf)
        total = torch.logaddexp(logits.logsumexp(-1, keepdim=True), sink[:, None])
        return (logits - total).exp() @ latents

    def sequence(
        self, hidden, anchor, previous, queries, gain, history=None, positions=None,
        window=False, *, adapter=None, teacher=None,
    ):
        if adapter is not None:
            history = adapter.adapt_history(history)
        angles = queries[0].float()[:, None] * self.freq
        cosines, sines = angles.cos(), angles.sin()
        block = [self.block_latent(self.pair(hidden[0], previous), cosines[0], sines[0])]
        token = anchor.reshape(1)
        steps = []
        for slot in range(1, hidden.shape[0]):
            cos, sin = cosines[slot], sines[slot]
            pair = self.pair(hidden[slot], token)
            correction = self.swiglu(pair)
            if history is not None:
                q = self.linear(self.norm(self.linear(pair, "attention.q_in"),
                                          "attention.q_norm"), "attention.wq_b")
                q = rotate(q.view(self.heads, self.width), cos, sin).float()
                visible = (queries[0, slot] - positions < 2048) if window else None
                historical = self.read(q, history, self.weights["attention.attn_sink"],
                                       visible=visible)
                block.append(self.block_latent(pair, cos, sin))
                relative = self.weights["attention.block_rel_bias"][:, :slot + 1].flip(-1)
                prefix = self.read(q, torch.stack(block), self.weights["attention.block_sink"],
                                   bias=relative)
                gate = torch.tanh(self.linear(pair, "attention.block_gate").float()
                                  + self.weights["attention.block_gate_bias"][:, slot])
                states = rotate((historical + gate[:, None] * prefix).to(hidden.dtype),
                                cos, -sin).reshape(self.groups, -1)
                out_a = self.weights["attention.wo_a.weight"].view(
                    self.groups, -1, states.shape[-1]
                )
                grouped = torch.einsum("gd,grd->gr", states, out_a).flatten()
                correction = correction + self.linear(grouped, "attention.wo_b")
            if adapter is None:
                corrected = (hidden[slot].float() + gain * correction.float()).to(hidden.dtype)
            else:
                corrected = adapter.correct(hidden[slot], correction)
            if teacher is None:
                token = self.draft.compute_logits(corrected[None]).argmax(-1)
                steps.append(token)
            else:
                steps.append(corrected)
                token = teacher[slot:slot + 1]
        if teacher is None:
            return torch.cat(steps)
        return self.draft.compute_logits(torch.stack(steps))

    def paths(self, cache, position_sets, scores, queries, anchor, embedded, previous):
        entries = prepare_entries(cache, ("W",) * 5, position_sets, scores, queries, 0)
        hidden = self.draft.backbone(embedded, entries)
        predictions = {
            "dflash2_selector": propose(self.draft, hidden[:, 1:], anchor).flatten(),
            "unary_argmax": self.draft.compute_logits(hidden[:, 1:]).argmax(-1).flatten(),
        }
        previous = anchor.new_tensor([previous])
        for gain in (0.1, 1.0):
            predictions[f"donor_swiglu_g{gain}"] = self.sequence(hidden[0], anchor, previous, queries, gain)
        for name, mode in READS.items():
            positions = position_sets[mode]
            past = self.history[:cache.length] if mode == "F" else self.history.index_select(0, positions)
            for gain in GAINS:
                predictions[f"donor_{name}_g{gain}"] = self.sequence(
                    hidden[0], anchor, previous, queries, gain, history=past,
                    positions=positions, window=mode == "W",
                )
        return predictions


def metrics(records):
    by_domain = defaultdict(list)
    for row in records:
        if row["acceptance"]["dflash2_selector"]:
            by_domain[row["domain"]].append(row)
    groups = list(by_domain.values())
    docs = [row for group in groups for row in group]
    if not docs:
        raise ValueError("No complete replay anchors")
    sizes = np.array([len(row["acceptance"]["dflash2_selector"]) for row in docs])
    rng = np.random.default_rng(20261214)
    indices = []
    offset = 0
    for group in groups:
        indices.append(rng.integers(offset, offset + len(group), size=(4096, len(group))))
        offset += len(group)
    draws = np.concatenate(indices, axis=1)
    base = np.array([sum(r["acceptance"]["dflash2_selector"]) for r in docs])
    out = {}
    for name in docs[0]["acceptance"]:
        counts = [row["acceptance"][name] for row in docs]
        delta = (np.array([sum(row) for row in counts]) - base)[draws].sum(axis=1)
        out[name] = {
            "documents": len(docs), "anchors": int(sizes.sum()),
            "mean_advance": 1 + sum(map(sum, counts)) / int(sizes.sum()),
            "prefix_probability": [
                sum(k >= slot for row in counts for k in row) / int(sizes.sum())
                for slot in range(1, 8)
            ],
            "delta_vs_dflash2_ci95": np.quantile(delta / sizes[draws].sum(axis=1), [0.025, 0.975]).tolist(),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--documents-per-domain", type=int, default=4)
    parser.add_argument("--continuation", type=int, default=64)
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    stage = "full" if args.shard is None else f"head-{args.shard}"
    with experiment_report(args.run / "reports" / f"{stage}.json", "qwen38_dfly2_head") as report:
        checkpoint = args.source / "initialization" / "global"
        donor = args.run / "donor"
        manifest = args.source / "data" / "benchmark.json"
        rows, protocol = load_longspec_requests(manifest, "dev", 32768)
        docs = sample_docs(rows, args.documents_per_domain)
        report.update(dataset=protocol, checkpoint=str(checkpoint), donor_revision=DONOR_REVISION,
                      donor_context="deepest Qwen target hidden via donor kv_in hidden half",
                      backbone_context="published SWA 2048", max_new=args.continuation, training_steps=0)
        if args.shard is None:
            digest = sha256(donor / "correction.safetensors")
            if digest != DONOR_SHA256:
                raise ValueError("Unexpected extracted donor tensor checksum")
            report["donor_sha256"] = digest
            jobs = {
                f"head-{i}": (pair, "qwen38_dfly2_head", [
                    args.run, "--source", args.source, "--target", args.target,
                    "--documents-per-domain", args.documents_per_domain,
                    "--continuation", args.continuation, "--shard", i,
                ]) for i, pair in enumerate(PAIRS)
            }
            execute(jobs, args.run)
            records = [row for name in jobs for row in wait_for_report(
                args.run / "reports" / f"{name}.json"
            )["records"]]
            report.update(records=records, metrics=metrics(records))
            return
        layers = SpecForgeDraftConfig.from_json_file(
            checkpoint / "config.json"
        ).draft.spec_config.target_features.target_layer_ids
        target = load_target(args.target, layers, capture_ema=True, max_gpu_weight_gib=32)
        backend = EagerAttentionBackend()
        draft = load_draft(checkpoint, target, backend)
        head = FrozenDFly2Head(draft, donor)
        report["records"] = []
        with torch.inference_mode():
            for doc in docs[args.shard::len(PAIRS)]:
                values = replay(target, draft, backend, doc["ids"], continuation=args.continuation,
                                stride=8, head=head)
                report["records"].append({"source_id": doc["source_id"], "domain": doc["domain"],
                                          "acceptance": values})
                log("head_replay_completed", source_id=doc["source_id"], domain=doc["domain"],
                    anchors=len(values["dflash2_selector"]), shard=args.shard)


if __name__ == "__main__":
    main()
