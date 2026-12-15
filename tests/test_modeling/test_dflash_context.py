"""DFlash context gathering preserves anchor isolation and the native weights."""

import pytest
import torch

from examples.benchmarks.dflash_longspec import evaluate
from examples.benchmarks.dflash_longspec.decode import DraftContextCache
from specforge.algorithms.objectives.dflash_context import (
    EMAContext,
    selected_layer_inputs,
    update_ema,
)
from specforge.algorithms.objectives.registry import objective_record, resolve_objective
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers.attention.backends.eager import mix_history_weights
from specforge.modeling.draft.layers.inputs import LayerInputs
from specforge.modeling.draft.models.context import prepare_context_blocks
from tests.test_config.draft_fixtures import draft_config


def test_capture_requirements_and_resume_options():
    implicit = resolve_objective("DFlashDraftModel")
    assert implicit.registration.training.capture_method == "dflash"
    assert "context_ema_alpha" not in objective_record("dflash", implicit.options)
    mixed = resolve_objective(
        "DFlashDraftModel",
        options={
            "context_top_k": 256,
            "context_window": 256,
            "context_ema_alpha": 0.25,
            "use_captured_anchors": False,
        },
    )
    requirements = mixed.registration.training
    assert requirements.capture_method is None
    assert requirements.attention_backends == {"eager"}
    assert set(requirements.offline_anchor_features) <= set(mixed.registration.inputs)
    assert objective_record("dflash", mixed.options)["use_captured_anchors"] is False


def test_ema_requires_tap_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "__file__", str(tmp_path / "evaluate.py"))
    policy = EMAContext(256, 256)
    assert evaluate.resolve_tap_library(None) is None
    assert evaluate.resolve_tap_library(policy, disabled=True) is None
    with pytest.raises(FileNotFoundError, match="EMA defaults to the CUTLASS tap"):
        evaluate.resolve_tap_library(policy)
    path = (
        tmp_path / "cutlass_tap" / f"tap_gqa-{torch.__version__.partition('+')[0]}.so"
    )
    path.parent.mkdir()
    path.touch()
    assert evaluate.resolve_tap_library(policy) == path


def test_ema_uses_committed_rows_and_excludes_window_from_topk():
    prior = torch.tensor([0.9, 0.1])
    rows = torch.tensor([[0.1, 0.2, 0.7, 0.0], [0.2, 0.1, 0.1, 0.6]])
    sequential = 0.9 * (0.9 * torch.tensor([0.9, 0.1, 0.0, 0.0]) + 0.1 * rows[0])
    torch.testing.assert_close(update_ema(prior, rows, 0.9), sequential + 0.1 * rows[1])
    assert EMAContext(1, 2).select(
        torch.tensor([0.1, 0.2, 0.3, 0.9, 0.8])
    ).tolist() == [2, 3, 4]
    assert EMAContext(1, 2).select(prior).tolist() == [0, 1]


def test_mixture_preserves_block_attention_and_masks_the_history_prior():
    weights = torch.tensor([[[[0.2, 0.0, 0.3, 0.5]]]])
    mask = torch.tensor([[[[True, False, True, True]]]])
    mixed = mix_history_weights(weights, mask, torch.tensor([[1.0, 100.0, 3.0]]), 0.25)
    expected = torch.tensor([[[[0.18125, 0.0, 0.31875, 0.5]]]])
    torch.testing.assert_close(mixed, expected)


def test_context_gather_matches_independent_blocks_and_backpropagates():
    config = draft_config(target_bindings=(), target_logit_transform=None)
    model = build_draft_model(config, backend="eager")
    width = config.spec_config.target_features.input_width()
    features = torch.randn(2, 8, width)
    positions = torch.tensor([[[0, 2], [1, 4]], [[1, 2], [2, 3]]])
    queries = torch.tensor([[3, 4], [5, 6], [3, 4], [5, 6]])
    block_ids = torch.tensor([[1, 3], [2, 4], [1, 2], [7, 1]])
    entries = selected_layer_inputs(
        config, positions.flatten(0, 1), queries, torch.ones(4, dtype=torch.bool)
    )
    result = model(
        block_ids.reshape(2, 4), features, entries, context_indices=positions
    ).logits
    selected = features[torch.arange(2)[:, None, None], positions].flatten(0, 1)
    expected = model(block_ids, selected, entries).logits.reshape_as(result)
    torch.testing.assert_close(result, expected)
    result.square().mean().backward()
    assert model.fusion.fc.weight.grad.abs().sum() > 0


def test_layer_context_gathers_distinct_widths_with_one_shared_projection():
    fusion = torch.nn.Linear(3, 4, bias=False)
    features = torch.randn(2, 7, 3)
    embeddings = torch.randn(2, 4, 4)
    short = torch.tensor([[[1, 2], [0, 2]], [[1, 2], [4, 5]]])
    long = torch.tensor([[[0, 1, 2], [0, 2, 4]], [[0, 1, 2], [3, 4, 5]]])
    calls = []
    hook = fusion.register_forward_hook(lambda *_: calls.append(1))
    hidden, entries = prepare_context_blocks(
        fusion,
        features,
        [LayerInputs()] * 3,
        embeddings,
        num_layers=3,
        indices=(short, long, short),
    )
    hook.remove()
    assert calls == [1]
    assert hidden.shape == (4, 2, 4)
    assert entries[0].target_context is entries[2].target_context
    for entry, indices in zip(entries, (short, long, short), strict=True):
        expected = fusion(
            features[torch.arange(2)[:, None, None], indices].flatten(0, 1)
        )
        torch.testing.assert_close(entry.target_context, expected)
    sum(entry.target_context.square().sum() for entry in entries).backward()
    assert fusion.weight.grad.abs().sum() > 0


def test_projected_cache_matches_direct_selected_context():
    config = draft_config(target_bindings=(), target_logit_transform=None)
    model = build_draft_model(config, backend="sdpa").eval()
    features = torch.randn(1, 5, config.spec_config.target_features.input_width())
    tokens = torch.tensor([[1, 3]])
    positions = torch.tensor([0, 3, 4])
    queries = torch.tensor([[5, 6]])
    entries = selected_layer_inputs(
        config, positions[None], queries, torch.tensor([True])
    )
    with torch.inference_mode():
        expected = model(tokens, features[:, positions], entries).hidden_states
        cache = DraftContextCache(model, capacity=12)
        cache.append(features[:, :3])
        cache.append(features[:, 3:])
        actual = model.backbone(
            model.embed_tokens(tokens), cache.layer_inputs(queries, positions)
        )
    torch.testing.assert_close(actual, expected)
