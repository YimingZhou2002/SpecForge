"""DFlash explicit-token cross entropy over anchored proposals."""

from dataclasses import dataclass, replace

import torch

from ..base import check_options
from ..configuration import LossDefinition
from ..dflash_context import EMAContext, selected_layer_inputs
from ..diagnostics import (
    accepted_length_tag,
    block_diagnostics,
    diagnostic_requirements,
    report_token_loss,
)
from ..inputs import gather, prepare_anchor_capacity, prepare_blocks
from ..losses import TokenLoss, decay_weighting
from ..predictions import PredictionBatch, block_chunk_size
from ..projection import LinearProjection
from ..registry import TrainingRequirements, register_protocol

COMMON_MODULES = ("backbone", "fusion", "embed_tokens", "lm_head")


def _resolve_training(objective, requirements):
    if not objective.capture_keys:
        return requirements
    policy = objective.context_policy
    return replace(
        requirements,
        capture_method=None,
        offline_anchor_features=objective.capture_keys,
        supports_sequence_parallel=False,
        host_inputs=None,
        samples_anchors=False,
        attention_backends=(
            frozenset({"eager"})
            if policy and policy.alpha
            else requirements.attention_backends - {"usp"}
        ),
    )


@register_protocol(
    "dflash",
    resolve_requires=diagnostic_requirements,
    resolve_training=_resolve_training,
    optional_options=(
        "context_top_k",
        "context_window",
        "context_ema_alpha",
        "use_captured_anchors",
    ),
    training=TrainingRequirements(
        host_inputs=prepare_anchor_capacity,
        samples_anchors=True,
        supports_sequence_parallel=True,
        attention_backends=frozenset({"eager", "sdpa", "flex_attention", "usp"}),
        capture_method="dflash",
        dataloader_workers=8,
        liger_by_default=True,
    ),
    architectures=("DFlashDraftModel",),
    inputs=("input_ids", "hidden_states", "loss_mask"),
    provides=(
        "logits",
        "labels",
        "teacher_logits",
        "chain_positions",
        "acceptance_chain",
        "expert_routing",
    ),
    trains=COMMON_MODULES + ("mtp_fusion",),
)
@dataclass
class DFlashObjective:
    num_anchors: int = 512
    teacher_metrics: bool = False
    metric_top_k: int = 16
    loss_decay_gamma: float | None = None
    context_top_k: int = 0
    context_window: int = 0
    context_ema_alpha: float = 0.0
    use_captured_anchors: bool = False

    #: Options that only select what is logged; not part of the resume record.
    logging_options = ("teacher_metrics", "metric_top_k")
    default_loss = TokenLoss(kind="ce")
    default_weighting_options = ("loss_decay_gamma",)

    @property
    def loss_terms(self):
        return {
            "token": LossDefinition(self.default_loss),
            "moe_balance": LossDefinition(
                TokenLoss("value"), coefficient=0.0, in_plan=False
            ),
        }

    @property
    def default_weighting(self):
        return decay_weighting(self.loss_decay_gamma)

    def __post_init__(self):
        check_options(
            counts={"num_anchors": self.num_anchors, "metric_top_k": self.metric_top_k},
            positive={"loss_decay_gamma": self.loss_decay_gamma},
        )
        if self.context_policy is None and self.context_ema_alpha:
            raise ValueError("EMA blending requires an EMA context policy")

    @property
    def context_policy(self):
        if self.context_top_k or self.context_window:
            return EMAContext(
                self.context_top_k, self.context_window, self.context_ema_alpha
            )
        return None

    @property
    def capture_keys(self):
        policy = self.context_policy
        if policy is not None:
            positions, scores = policy.feature_keys
            return (
                ("dflash_capture_anchors", positions, scores)
                if policy.alpha
                else ("dflash_capture_anchors", positions)
            )
        return ("dflash_capture_anchors",) if self.use_captured_anchors else ()

    def __call__(self, runtime, batch, **context):
        model = runtime.draft_model
        protocol = model.config.draft.spec_config.protocol
        policy = self.context_policy
        if self.capture_keys:
            anchors = batch["dflash_capture_anchors"][:, : self.num_anchors]
            batch = {
                **batch,
                "anchors": anchors.clamp_min(0),
                "anchor_keep": anchors >= 0,
            }
        blocks = prepare_blocks(
            model.config.draft,
            batch,
            num_anchors=self.num_anchors,
            sequence_parallel=runtime.sequence_parallel,
        )
        layer_inputs = blocks.layer_inputs
        model_options = {}
        if policy is not None:
            if protocol.t1_input_slot is not None:
                raise ValueError("EMA context requires standard DFlash blocks")
            positions_key, scores_key = policy.feature_keys
            positions = batch[positions_key][:, : self.num_anchors].long()
            scores = batch[scores_key][:, : self.num_anchors] if policy.alpha else None
            committed = (
                blocks.anchors + protocol.input_offset + protocol.context_end_offset
            )
            valid = (positions >= 0) & (positions < committed[..., None])
            if "attention_mask" in batch:
                valid = valid & gather(batch["attention_mask"].bool(), positions)
            positions = positions.masked_fill(~valid, -1)
            queries = blocks.anchors[..., None] + protocol.input_offset
            queries = queries + torch.arange(
                protocol.num_model_slots, device=anchors.device
            )
            layer_inputs = selected_layer_inputs(
                model.config.draft,
                positions.flatten(0, 1),
                queries.flatten(0, 1),
                blocks.keep.flatten(),
                scores=scores.flatten(0, 1) if scores is not None else None,
                alpha=policy.alpha,
            )
            model_options["context_indices"] = positions
        output = model(
            blocks.input_ids,
            batch["hidden_states"],
            layer_inputs,
            mtp_features=blocks.mtp_features,
            output_logits=False,
            **model_options,
        )

        def compute(calc):
            calc.run()
            report_token_loss(calc)

        predictions = runtime.block_predictions(
            output,
            blocks,
            batch,
            compute=compute,
            projection=LinearProjection(model.project, model.lm_head),
        )
        chunk_size = block_chunk_size(batch)
        aux_losses, statistics = runtime.collect_balancing(output, blocks.kept_tokens)
        return PredictionBatch(
            (predictions,),
            aux_losses=aux_losses,
            statistics=statistics,
            diagnostics=block_diagnostics(
                runtime,
                predictions,
                blocks,
                enabled=context.get("collect_detailed_metrics", True),
                chunk_size=chunk_size,
                teacher_metrics=self.teacher_metrics,
                top_k=self.metric_top_k,
                walk_step=protocol.step_offset,
                prediction_start=protocol.prediction_start,
                length_tag=accepted_length_tag(protocol),
            ),
            chunk_size=chunk_size,
        )
