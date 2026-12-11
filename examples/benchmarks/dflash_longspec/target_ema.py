"""Qwen3 HF reference capture of causal, head-averaged attention EMA."""

import torch
from transformers.models.qwen3.modeling_qwen3 import rotate_half

from specforge.algorithms.objectives.dflash_context import update_ema

from .qwen4 import HYBRID_QWEN_TYPES


def target_features(output, layers):
    # HF hidden_states[0] is the embedding stream.
    return torch.cat([output.hidden_states[layer + 1] for layer in layers], dim=-1)


class Qwen3AttentionEMA:
    def __init__(self, target, layers, *, beta=0.9):
        if target.config.model_type != "qwen3":
            raise ValueError("this reference EMA producer requires a Qwen3 target")
        self.target = target
        self.layers = layers
        self.beta = beta
        self.scores = [None] * len(layers)

    def commit(self, output, start, count, *, from_position=0, tap=None):
        """Advance the EMA over [start, start + count) in this target output."""
        end = start + count
        if tap is not None:
            self.scores = tap.update_ema(self.scores, start, count, self.beta)
            return
        cache = output.past_key_values
        for offset in range(max(0, from_position - start), count, 32):
            stop = min(offset + 32, count)
            for index, layer_id in enumerate(self.layers):
                keys = cache.layers[layer_id].keys[:, :, :end]
                positions = torch.arange(
                    start + offset, start + stop, device=keys.device
                )
                layer = self.target.model.layers[layer_id]
                attention = layer.self_attn
                hidden = layer.input_layernorm(
                    output.hidden_states[layer_id][:, offset:stop]
                )
                query = attention.q_proj(hidden).view(
                    1, stop - offset, -1, attention.head_dim
                )
                query = attention.q_norm(query).transpose(1, 2)
                cos, sin = self.target.model.rotary_emb(hidden, positions[None])
                query = query * cos[:, None] + rotate_half(query) * sin[:, None]
                groups = query.shape[1] // keys.shape[1]
                query = query.float().unflatten(1, (keys.shape[1], groups))
                logits = torch.einsum("bhgqd,bhkd->bhgqk", query, keys.float())
                logits = logits / keys.shape[-1] ** 0.5
                key_pos = torch.arange(end, device=keys.device)
                logits.masked_fill_(key_pos > positions[:, None], -torch.inf)
                rows = logits.softmax(dim=-1).mean(dim=(1, 2))[0]
                self.scores[index] = update_ema(self.scores[index], rows, self.beta)

    def prefix_scores(self):
        return sum(self.scores)


class CapturedAttentionEMA:
    def __init__(self, layers, beta=0.9):
        self.layers = layers
        self.beta = beta
        self.scores = [None] * len(layers)

    def commit(self, output, start, count, *, from_position=0, tap=None):
        if tap is not None:
            raise ValueError("This target captures probabilities directly")
        first = max(0, from_position - start)
        if first >= count:
            return
        for i, layer in enumerate(self.layers):
            rows = output.attention_rows[layer][first:count, : start + count]
            self.scores[i] = update_ema(self.scores[i], rows, self.beta)

    def prefix_scores(self):
        return sum(self.scores)


def target_attention_ema(target, layers):
    if target.config.model_type in HYBRID_QWEN_TYPES:
        return CapturedAttentionEMA(target.ema_layers)
    return Qwen3AttentionEMA(target, layers)
