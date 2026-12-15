"""Causal EMA context selection shared by DFlash training and reference decode."""

from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.nn import functional as F

from specforge.modeling.draft.layers.attention.masks import (
    AttentionLayout,
    ContextBlocks,
)
from specforge.modeling.draft.layers.inputs import LayerInputs

from .inputs import gather, prepare_blocks

CONTEXT_OPTIONS = (
    "context_top_k",
    "context_window",
    "context_ema_alpha",
    "context_chunk_size",
    "use_captured_anchors",
)
CAPTURE_ANCHORS = "dflash_capture_anchors"


@dataclass(frozen=True)
class EMAContext:
    top_k: int
    window: int
    alpha: float = 0.0
    chunk_size: int = 0
    page_sum: bool = False

    def __post_init__(self):
        if any(
            type(value) is not int or value < 1 for value in (self.top_k, self.window)
        ):
            raise ValueError("EMA context requires a positive top_k and window")
        if not 0 <= self.alpha <= 1:
            raise ValueError("EMA attention alpha must be in [0, 1]")
        if (
            type(self.chunk_size) is not int
            or self.chunk_size < 0
            or (self.chunk_size and self.top_k % self.chunk_size)
        ):
            raise ValueError("EMA chunk size must divide the older-token budget")
        if self.page_sum and not self.chunk_size:
            raise ValueError("page_sum requires chunk selection")

    @property
    def budget(self):
        return self.top_k + self.window

    @property
    def feature_keys(self):
        prefix = f"ema_{self.top_k}_{self.window}"
        if self.chunk_size:
            prefix += f"_chunk{self.chunk_size}"
        if self.page_sum:
            prefix += "_sum"
        return f"{prefix}_positions", f"{prefix}_scores"

    def select(self, scores: Tensor) -> Tensor:
        """Return chronological positions, with top-k excluding the recent window."""
        if scores.ndim != 1:
            raise ValueError("EMA scores must be a prefix vector")
        length = scores.numel()
        if length <= self.budget:
            return torch.arange(length, device=scores.device)
        boundary = length - self.window
        if self.chunk_size:
            size = self.chunk_size
            complete = boundary // size
            block_scores = scores[: complete * size].view(complete, size)
            chunks = (
                block_scores.sum(dim=1) if self.page_sum else block_scores.amax(dim=1)
            )
            ids = chunks.argsort(descending=True, stable=True)[: self.top_k // size]
            older = (
                ids.sort().values[:, None] * size
                + torch.arange(size, device=scores.device)
            ).flatten()
        else:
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


@dataclass(kw_only=True)
class DFlashContextOptions:
    context_top_k: int = 0
    context_window: int = 0
    context_ema_alpha: float = 0.0
    context_chunk_size: int = 0
    use_captured_anchors: bool = False

    def __post_init__(self):
        if self.context_policy is None and (
            self.context_ema_alpha or self.context_chunk_size
        ):
            raise ValueError(
                "EMA blending and chunk selection require an EMA context policy"
            )

    @property
    def context_policy(self):
        if self.context_top_k or self.context_window:
            return EMAContext(
                self.context_top_k,
                self.context_window,
                self.context_ema_alpha,
                self.context_chunk_size,
            )
        return None

    @property
    def capture_keys(self):
        policy = self.context_policy
        if policy is not None:
            positions, scores = policy.feature_keys
            return (
                (CAPTURE_ANCHORS, positions, scores)
                if policy.alpha
                else (CAPTURE_ANCHORS, positions)
            )
        return (CAPTURE_ANCHORS,) if self.use_captured_anchors else ()

    def prepare_context(self, runtime, batch, num_anchors):
        model = runtime.draft_model
        config = model.config.draft
        policy = self.context_policy
        if self.capture_keys:
            anchors = batch[CAPTURE_ANCHORS][:, :num_anchors]
            batch = {
                **batch,
                "anchors": anchors.clamp_min(0),
                "anchor_keep": anchors >= 0,
            }
        blocks = prepare_blocks(
            config,
            batch,
            num_anchors=num_anchors,
            sequence_parallel=runtime.sequence_parallel,
        )
        if policy is None:
            return blocks, blocks.layer_inputs, {}
        protocol = config.spec_config.protocol
        if protocol.t1_input_slot is not None:
            raise ValueError("EMA context requires a standard anchored block")
        positions_key, scores_key = policy.feature_keys
        positions = batch[positions_key][:, :num_anchors].long()
        scores = batch[scores_key][:, :num_anchors] if policy.alpha else None
        committed = blocks.anchors + protocol.input_offset + protocol.context_end_offset
        valid = (positions >= 0) & (positions < committed[..., None])
        if "attention_mask" in batch:
            valid = valid & gather(batch["attention_mask"].bool(), positions)
        positions = positions.masked_fill(~valid, -1)
        slots = torch.arange(protocol.num_model_slots, device=positions.device)
        queries = blocks.anchors[..., None] + protocol.input_offset + slots
        layer_inputs = selected_layer_inputs(
            config,
            positions.flatten(0, 1),
            queries.flatten(0, 1),
            blocks.keep.flatten(),
            scores=scores.flatten(0, 1) if scores is not None else None,
            alpha=policy.alpha,
        )
        return blocks, layer_inputs, {"context_indices": positions}


def resolve_dflash_context_training(objective, requirements):
    keys = objective.capture_keys
    if not keys:
        return requirements
    policy = objective.context_policy
    return replace(
        requirements,
        capture_method=None,
        offline_anchor_features=keys,
        supports_sequence_parallel=False,
        host_inputs=None,
        samples_anchors=False,
        attention_backends=(
            frozenset({"eager"})
            if policy and policy.alpha
            else requirements.attention_backends - {"usp"}
        ),
    )
