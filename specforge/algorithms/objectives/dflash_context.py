"""Causal EMA context selection shared by DFlash training and reference decode."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from specforge.modeling.draft.layers.attention.masks import (
    AttentionLayout,
    ContextBlocks,
)
from specforge.modeling.draft.layers.inputs import LayerInputs


@dataclass(frozen=True)
class EMAContext:
    top_k: int
    window: int
    alpha: float = 0.0

    def __post_init__(self):
        if any(
            type(value) is not int or value < 1 for value in (self.top_k, self.window)
        ):
            raise ValueError("EMA context requires a positive top_k and window")
        if not 0 <= self.alpha <= 1:
            raise ValueError("EMA attention alpha must be in [0, 1]")

    @property
    def budget(self):
        return self.top_k + self.window

    @property
    def feature_keys(self):
        prefix = f"ema_{self.top_k}_{self.window}"
        return f"{prefix}_positions", f"{prefix}_scores"

    def select(self, scores: Tensor) -> Tensor:
        """Return chronological positions, with top-k excluding the recent window."""
        if scores.ndim != 1:
            raise ValueError("EMA scores must be a prefix vector")
        length = scores.numel()
        if length <= self.budget:
            return torch.arange(length, device=scores.device)
        boundary = length - self.window
        older = scores[:boundary].topk(self.top_k).indices.sort().values
        return torch.cat((older, torch.arange(boundary, length, device=scores.device)))


def update_ema(previous: Tensor | None, rows: Tensor, beta: float) -> Tensor:
    """Update once per committed query; columns are absolute key positions."""
    length = rows.shape[-1]
    if previous is None:
        previous = rows.new_zeros(length)
    previous = F.pad(previous, (0, length - previous.numel()))
    count = rows.shape[0]
    powers = torch.arange(count - 1, -1, -1, device=rows.device, dtype=rows.dtype)
    return previous * beta**count + (1 - beta) * ((beta**powers) @ rows)


def selected_layer_inputs(config, positions, queries, keep, *, scores=None, alpha=0.0):
    """Build one independent block per row with original RoPE positions."""
    valid = (positions >= 0) & (positions < queries[:, :1]) & keep[:, None]
    keys = torch.cat((positions.clamp_min(0), queries), dim=1)
    layout = AttentionLayout(
        query_positions=queries,
        key_positions=keys,
        context_blocks=ContextBlocks(
            block_size=queries.shape[1],
            context_lengths=torch.full_like(queries[:, :1], positions.shape[1]),
            context_valid=valid,
            active_blocks=keep[:, None],
        ),
        history_prior=scores.masked_fill(~valid, 0) if scores is not None else None,
        history_mix=alpha,
    )
    entry = LayerInputs(position_ids=keys, attention_layout=layout)
    return (entry,) * len(config.layer_types)
