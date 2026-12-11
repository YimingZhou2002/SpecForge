"""Shared context preparation for independently composed draft models."""

from collections.abc import Sequence
from dataclasses import replace

import torch
from torch import Tensor

from ..layers.inputs import LayerInputs
from .target_features import TargetFeatureFusion


def prepare_context_inputs(
    fusion: TargetFeatureFusion,
    features: Tensor,
    inputs: Sequence[LayerInputs],
    *,
    num_layers: int,
) -> list[LayerInputs]:
    if len(inputs) != num_layers:
        raise ValueError("layer_inputs must contain one entry per layer")
    for entry in inputs:
        if not isinstance(entry, LayerInputs):
            raise TypeError("each layer input must be LayerInputs")
        if entry.target_context is not None:
            raise ValueError(
                "target_context must be computed through the model's trainable fusion"
            )
    context = fusion(features)
    return [replace(entry, target_context=context) for entry in inputs]


def prepare_context_blocks(
    fusion, features, inputs, embeddings, *, num_layers, indices
):
    """Gather before projection and give every sampled block its own context row."""
    if indices is None:
        return embeddings, prepare_context_inputs(
            fusion, features, inputs, num_layers=num_layers
        )
    batch, blocks, _ = indices.shape
    if (
        batch != embeddings.shape[0]
        or batch != features.shape[0]
        or not blocks
        or embeddings.shape[1] % blocks
    ):
        raise ValueError("selected context must align with the draft blocks")
    length = features.shape[1]
    offsets = length * torch.arange(batch, device=indices.device)
    flat = indices.clamp(0, length - 1) + offsets[:, None, None]
    unique, inverse = flat.unique(return_inverse=True)
    # Project matched source rows once across all anchors of each sample.
    context = fusion(features.flatten(0, 1).index_select(0, unique)[None])[0]
    context = context[inverse].flatten(0, 1)
    if len(inputs) != num_layers or any(
        entry.target_context is not None for entry in inputs
    ):
        raise ValueError("selected context requires one unbound input per layer")
    inputs = [replace(entry, target_context=context) for entry in inputs]
    return embeddings.reshape(batch * blocks, -1, embeddings.shape[-1]), inputs
