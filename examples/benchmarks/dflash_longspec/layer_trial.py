"""Per-layer history views for the five-layer Qwen3.8 DFlash2 pilot."""

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from specforge.algorithms.objectives.dflash_context import (
    CAPTURE_ANCHORS,
    EMAContext,
    selected_layer_inputs,
)
from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.algorithms.objectives.protocols.dflash2 import DFlash2Objective


WINDOWS = {"W1": 1024, "W2": 2048, "W4": 4096}
PICKS = {
    "E2": EMAContext(1024, 1024),
    "P2": EMAContext(1024, 1024, chunk_size=64, page_sum=True),
}
COMMON = ("W1", "E2", "W1", "P2", "W4")
LAYOUTS = {
    "swa": ("W2",) * 5,
    "ema": ("E2",) * 5,
    "page": ("P2",) * 5,
    "windows": ("W1", "W2", "W1", "W2", "W4"),
    "interleave": COMMON,
    "late": ("W1", "W1", "E2", "P2", "W4"),
    "early": ("E2", "P2", "W1", "W1", "W4"),
    "points": ("W1", "E2", "W1", "E2", "W4"),
    "summary": COMMON,
    "recurrent": COMMON,
    "full_last": (*COMMON[:-1], "F"),
}
MEMORY_LAYER = 2
MEMORY_MODES = ("summary", "recurrent")


@dataclass(frozen=True)
class LayerHistory:
    modes: tuple[str, ...]
    memory: str | None = None

    @property
    def uses_ema(self):
        return any(mode in PICKS for mode in self.modes)

    def decode_indices(self, anchor, device, scores):
        return {
            mode: (
                PICKS[mode].select(scores)
                if mode in PICKS
                else torch.arange(
                    self.window_start(mode, anchor), anchor, device=device
                )
            )
            for mode in dict.fromkeys(self.modes)
        }

    @staticmethod
    def window_start(mode, anchor):
        return 0 if mode == "F" else max(0, anchor - WINDOWS[mode] + 1)


def window_indices(mode, anchors, *, max_context=None):
    if mode == "F":
        width = int(anchors.max()) if max_context is None else max_context
        return torch.arange(width, device=anchors.device).expand(*anchors.shape, width)
    width = WINDOWS[mode]
    return anchors[..., None] - torch.arange(width - 1, 0, -1, device=anchors.device)


def layer_entry(config, mode, positions, queries, keep):
    entry = selected_layer_inputs(config, positions, queries, keep)[0]
    if mode not in WINDOWS:
        return entry
    layout = entry.attention_layout
    distance = queries[:, :, None] - layout.key_positions[:, None, :]
    visibility = (
        layout.context_blocks.compute_visibility()
        & (distance.abs() < WINDOWS[mode])[:, None]
    )
    return replace(
        entry,
        attention_layout=replace(layout, context_blocks=None, visibility=visibility),
    )


@dataclass(kw_only=True)
class LayerTrialObjective(DFlash2Objective):
    history: LayerHistory

    def prepare_context(self, runtime, batch, num_anchors):
        config = runtime.draft_model.config.draft
        anchors = batch[CAPTURE_ANCHORS][:, :num_anchors]
        batch = {**batch, "anchors": anchors.clamp_min(0), "anchor_keep": anchors >= 0}
        blocks = prepare_blocks(
            config, batch, num_anchors=num_anchors, sequence_parallel=None
        )
        protocol = config.spec_config.protocol
        at = blocks.anchors + protocol.input_offset
        queries = at[..., None] + torch.arange(
            protocol.num_model_slots, device=at.device
        )
        modes = self.history.modes
        positions = {}
        entries = {}
        for mode in dict.fromkeys(modes):
            if mode in PICKS:
                index = batch[PICKS[mode].feature_keys[0]][:, :num_anchors].long()
            else:
                index = window_indices(
                    mode, at, max_context=batch["hidden_states"].shape[1]
                )
            index = index.masked_fill(index >= at[..., None], -1)
            positions[mode] = index
            entries[mode] = layer_entry(
                config,
                mode,
                index.flatten(0, 1),
                queries.flatten(0, 1),
                blocks.keep.flatten(),
            )
        bound = [entries[mode] for mode in modes]
        if self.history.memory is not None:
            memory = batch[self.history.memory][:, :num_anchors].flatten(0, 1)
            bound[MEMORY_LAYER] = replace(bound[MEMORY_LAYER], context_memory=memory)
        return (
            blocks,
            tuple(bound),
            {"context_indices": tuple(positions[mode] for mode in modes)},
        )


def summary_keys():
    return torch.randn(4, 16, 256, generator=torch.Generator().manual_seed(1215))


class HistoryFeatures:
    """Incremental frozen summary and low-rank read-only target GDN state."""

    def __init__(self, modes, device):
        self.modes = modes
        self.device = device
        self.keys = summary_keys().to(device)
        projection = torch.randn(128, 8, generator=torch.Generator().manual_seed(33))
        self.projection = torch.linalg.qr(projection)[0].to(device)
        self.normalizer = self.summary = None

    def update(self, cache, start, end):
        if "summary" not in self.modes:
            return
        layer = cache.layers[31]
        keys, values = (
            x[0, :, start:end].to(self.device).float()
            for x in (layer.keys, layer.values)
        )
        logits = self.keys @ keys.transpose(-2, -1) / 16
        normalizer = logits.logsumexp(-1, keepdim=True)
        summary = (logits - normalizer).exp() @ values
        if self.normalizer is not None:
            joined = torch.logaddexp(self.normalizer, normalizer)
            summary = (
                summary * (normalizer - joined).exp()
                + self.summary * (self.normalizer - joined).exp()
            )
            normalizer = joined
        self.normalizer, self.summary = normalizer, summary

    def read(self, cache, mode):
        if mode == "summary":
            return self.summary.to(torch.bfloat16)
        state = cache.layers[33].recurrent_states[0][0].to(self.device).float()
        return (self.projection.T @ state).to(torch.bfloat16)


class HistoryReader(nn.Module):
    """Add a memory read to a single layer while leaving its local path intact."""

    def __init__(self, hidden_size, mode, *, device, dtype):
        super().__init__()
        self.mode = mode
        heads, ranks, width = (4, 16, 256) if mode == "summary" else (48, 8, 128)
        self.heads, self.ranks = heads, ranks
        query_width = heads * (width if mode == "summary" else ranks)
        self.query = nn.Linear(
            hidden_size, query_width, bias=False, device=device, dtype=dtype
        )
        self.output = nn.Linear(
            heads * width, hidden_size, bias=False, device=device, dtype=dtype
        )
        nn.init.zeros_(self.output.weight)
        self.register_buffer(
            "keys", summary_keys().to(device=device, dtype=dtype), persistent=False
        )

    def inject(self, _layer, args, hidden):
        memory = args[1].context_memory
        query = self.query(F.rms_norm(hidden, (hidden.shape[-1],))).unflatten(
            -1, (self.heads, -1)
        )
        if self.mode == "summary":
            weights = (torch.einsum("bqhd,hrd->bqhr", query, self.keys) / 16).softmax(
                -1
            )
        else:
            weights = F.normalize(query, dim=-1)
        update = torch.einsum("bqhr,bhrd->bqhd", weights, memory).flatten(-2)
        return hidden + self.output(update)
