"""Single-request HF reference decoding with the canonical DFlash draft."""

import hashlib
from copy import copy
from dataclasses import dataclass, replace
from time import perf_counter

import torch
from transformers import DynamicCache

from specforge.algorithms.objectives.dflash_context import selected_layer_inputs
from specforge.modeling.draft.layers.attention.kv import AttentionKV
from specforge.modeling.draft.models.dflash2 import DFlash2DraftModel

from .qwen4 import HYBRID_QWEN_TYPES
from .layer_trial import HistoryFeatures, MEMORY_LAYER, PICKS, layer_entry
from .target_ema import target_attention_ema, target_features


def propose(draft, hidden, anchor):
    logits = draft.compute_logits(hidden)
    if isinstance(draft, DFlash2DraftModel):
        scores, candidates = logits.topk(draft.candidate_selector.top_k, dim=-1)
        return draft.candidate_selector.greedy_path(
            candidate_ids=candidates,
            unary_logits=scores,
            hidden_states=hidden,
            anchor_token_ids=anchor[:, 0],
        )
    return logits.argmax(-1)


def now(device):
    torch.cuda.synchronize(device)
    return perf_counter()


class DraftContextCache:
    """Cache the draft's projected target context, indexed by absolute position."""

    def __init__(self, draft, capacity):
        self.draft = draft
        self.capacity = capacity
        self.storage = []
        self.length = 0

    def append(self, features):
        context = self.draft.fusion(features)
        end = self.length + context.shape[1]
        positions = torch.arange(self.length, end, device=context.device)[None]
        for index, layer in enumerate(self.draft.backbone.layers):
            rotary = self.draft.backbone.rotary[index]
            tables = rotary(context, positions) if rotary is not None else None
            kv = layer.self_attn.project_context_kv(context, tables)
            if len(self.storage) == index:
                self.storage.append(
                    AttentionKV(
                        *(
                            t.new_empty((*t.shape[:2], self.capacity, t.shape[-1]))
                            for t in (kv.key, kv.value)
                        )
                    )
                )
            destination = self.storage[index]
            destination.key[:, :, self.length : end].copy_(kv.key)
            destination.value[:, :, self.length : end].copy_(kv.value)
        self.length = end

    def layer_inputs(self, queries, positions, *, scores=None, alpha=0.0):
        index = (
            positions
            if positions is not None
            else torch.arange(self.length, device=queries.device)
        )
        entries = selected_layer_inputs(
            self.draft.config.draft,
            index[None],
            queries,
            queries.new_ones(1, dtype=torch.bool),
            scores=scores[None] if scores is not None else None,
            alpha=alpha,
        )
        output = []
        for entry, storage in zip(entries, self.storage, strict=True):
            keys, values = (
                storage.key[:, :, : self.length],
                storage.value[:, :, : self.length],
            )
            if positions is not None and positions.numel() != self.length:
                keys = keys.index_select(2, positions)
                values = values.index_select(2, positions)
            output.append(
                replace(
                    entry, position_ids=queries, kv_prefix=AttentionKV(keys, values)
                )
            )
        return tuple(output)


def verify_serial(target, ids, cache, layers, ema, length):
    features = []
    for index in range(ids.shape[1]):
        output = target.model(
            ids[:, index : index + 1],
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=True,
        )
        features.append(target_features(output, layers))
        if ema is not None:
            ema.commit(output, length + index, 1)
        anchor = target.lm_head(output.last_hidden_state).argmax(-1).to(ids.device)
        if index + 1 == ids.shape[1] or not torch.equal(
            ids[:, index + 1 : index + 2], anchor
        ):
            return index, anchor, torch.cat(features, dim=1)


@dataclass
class PrefilledPrefix:
    ids: torch.Tensor
    cache: DynamicCache
    features: tuple
    seconds: float
    chunk_size: int

    def fork(self):
        # Dynamic dense attention appends via concatenation. Qwen recurrent
        # layers update their state and length in place, so clone those.
        branch = copy(self.cache)
        branch.layers = []
        for layer in self.cache.layers:
            entry = copy(layer)
            if hasattr(layer, "recurrent_states"):
                entry.recurrent_states = {
                    k: v.clone() if v is not None else None
                    for k, v in layer.recurrent_states.items()
                }
                entry.conv_states = {
                    k: v.clone() if v is not None else None
                    for k, v in layer.conv_states.items()
                }
                entry.cumulative_length_linear = layer.cumulative_length_linear.clone()
            branch.layers.append(entry)
        return branch


@torch.inference_mode()
def prefill_shared_prefix(target, draft, ids, *, chunk_size=512, previous=None):
    if target.config.model_type != "qwen3_5_text" or not ids.shape[1] or ids.shape[1] % chunk_size:
        raise ValueError("Shared prefill requires an aligned, nonempty Qwen3.8 prefix")
    layers = draft.config.draft.spec_config.target_features.target_layer_ids
    start = 0 if previous is None else previous.ids.shape[1]
    if previous is not None and (
        previous.chunk_size != chunk_size or start > ids.shape[1]
        or not torch.equal(previous.ids, ids[:, :start])
    ):
        raise ValueError("New prefill must extend the previously prepared prefix")
    if start == ids.shape[1]:
        return previous
    cache = DynamicCache(config=target.config) if previous is None else previous.fork()
    features = [] if previous is None else list(previous.features)
    previous_seconds = 0.0 if previous is None else previous.seconds
    started = now(ids.device)
    for chunk in ids[:, start:].split(chunk_size, dim=1):
        result = target.model(
            chunk, past_key_values=cache, use_cache=True,
            output_hidden_states=True, capture_attention=False,
        )
        features.append(target_features(result, layers))
    return PrefilledPrefix(ids, cache, tuple(features), previous_seconds + now(ids.device) - started, chunk_size)


@torch.inference_mode()
def decode(
    target,
    draft,
    prompt,
    *,
    limit,
    eos,
    policy=None,
    tap=None,
    chunk_size=512,
    audit_logits=False,
    verification="block",
    prefix=None,
):
    config = draft.config.draft.spec_config
    protocol = config.protocol
    layers = tuple(config.target_features.target_layer_ids)
    if protocol.t1_input_slot is not None:
        raise ValueError("reference decode supports standard DFlash blocks")
    block_size = protocol.num_model_slots
    if tap is not None and (
        policy is None or block_size != 16 or verification != "block"
    ):
        raise ValueError("CUTLASS capture requires EMA and 16-token verification")
    if audit_logits and verification != "block":
        raise ValueError("logit auditing requires block verification")
    prefix_length = 0 if prefix is None else prefix.ids.shape[1]
    if prefix is not None and (
        prefix.chunk_size != chunk_size
        or prefix_length > prompt.shape[1] - 128
        or not torch.equal(prefix.ids, prompt[:, :prefix_length])
    ):
        raise ValueError("Shared prefill must match the prompt and precede the EMA warmup")
    cache = DynamicCache(config=target.config) if prefix is None else prefix.fork()
    draft_cache = DraftContextCache(draft, prompt.shape[1] + limit + block_size)
    trial = getattr(draft, "trial_history", None)
    if trial is not None and (
        policy is not None or verification != "block" or tap is not None
    ):
        raise ValueError(
            "layer history trials require block verification and use their persisted policy"
        )
    history = (
        HistoryFeatures((trial.memory,), target.device)
        if trial and trial.memory
        else None
    )
    if history is not None and prefix_length:
        for start in range(0, prefix_length, chunk_size):
            history.update(cache, start, min(start + chunk_size, prefix_length))
    ema = (
        target_attention_ema(target, layers)
        if policy is not None or (trial and trial.uses_ema)
        else None
    )
    chunks = [] if prefix is None else list(prefix.features)
    target_prefill = signal_prefill = 0.0
    device = prompt.device
    length = prompt.shape[1]
    hybrid = target.config.model_type in HYBRID_QWEN_TYPES
    for start in range(prefix_length, length, chunk_size):
        chunk = prompt[:, start : start + chunk_size]
        started = now(device)
        capture_opts = (
            {"capture_attention": start + chunk.shape[1] > length - 128}
            if hybrid
            else {}
        )
        output = target.model(
            chunk,
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=True,
            **capture_opts,
        )
        chunks.append(target_features(output, layers))
        target_prefill += now(device) - started
        if history is not None:
            started = now(device)
            history.update(cache, start, start + chunk.shape[1])
            signal_prefill += now(device) - started
        if ema is not None:
            started = now(device)
            ema.commit(
                output, start, chunk.shape[1], from_position=max(0, length - 128)
            )
            signal_prefill += now(device) - started
    started = now(device)
    anchor = target.lm_head(output.last_hidden_state[:, -1:]).argmax(-1).to(device)
    context = torch.cat(chunks, dim=1)
    del chunks, output
    target_prefill += now(device) - started
    tokens, rounds = [anchor.item()], []
    draft_windows = {
        cfg.sliding_window for cfg in draft.config.draft.attention_configs.values()
    }
    draft_window = (
        min(draft_windows)
        if len(draft_windows) == 1 and None not in draft_windows
        else None
    )
    if hybrid and verification == "block":
        cache.activate_past_recording(recurrent_states_to_keep=block_size)
    decode_start = now(device)
    while len(tokens) < limit and tokens[-1] not in eos:
        started = now(device)
        selected = prior = None
        if trial is not None:
            scores = ema.prefix_scores() if ema is not None else None
            positions = trial.decode_indices(length, device, scores)
        elif ema is not None:
            scores = ema.prefix_scores()
            selected = policy.select(scores)
            if policy.alpha:
                prior = scores[selected]
        elif draft_window is not None and length >= draft_window:
            selected = torch.arange(length - draft_window + 1, length, device=device)
        gather_ms = (now(device) - started) * 1000

        started = now(device)
        draft_cache.append(context)
        queries = torch.arange(length, length + block_size, device=device)[None]
        ids = torch.full_like(queries, config.target_features.mask_token_id)
        ids[:, :1] = anchor
        if trial is None:
            entries = draft_cache.layer_inputs(
                queries,
                selected,
                scores=prior,
                alpha=0.0 if policy is None else policy.alpha,
            )
        else:
            entries = []
            for mode, storage in zip(trial.modes, draft_cache.storage, strict=True):
                index = positions[mode]
                entry = layer_entry(
                    draft.config.draft,
                    mode,
                    index[None],
                    queries,
                    torch.ones(1, dtype=torch.bool, device=device),
                )
                if mode in PICKS:
                    kv = AttentionKV(
                        *(x.index_select(2, index) for x in (storage.key, storage.value))
                    )
                else:
                    start = trial.window_start(mode, length)
                    kv = AttentionKV(
                        storage.key[:, :, start:length], storage.value[:, :, start:length]
                    )
                entries.append(replace(entry, kv_prefix=kv, position_ids=queries))
            if history is not None:
                entries[MEMORY_LAYER] = replace(
                    entries[MEMORY_LAYER],
                    context_memory=history.read(cache, trial.memory)[None],
                )
        hidden = draft.backbone(draft.embed_tokens(ids), entries)
        ids[:, 1:] = propose(draft, hidden[:, 1:], anchor)
        draft_ms = (now(device) - started) * 1000

        started = now(device)
        if verification == "serial":
            accepted, anchor, context = verify_serial(
                target, ids, cache, layers, ema, length
            )
            length += accepted + 1
            verify_ms = (now(device) - started) * 1000
            for token in ids[0, 1 : accepted + 1].tolist() + [anchor.item()]:
                tokens.append(token)
                if len(tokens) >= limit or token in eos:
                    break
            rounds.append(
                {
                    "accepted": accepted,
                    "target_forwards": accepted + 1,
                    "gather_ms": gather_ms,
                    "draft_ms": draft_ms,
                    "verify_ms": verify_ms,
                    "stats_ms": 0.0,
                }
            )
            continue
        if tap is None:
            output = target.model(
                ids, past_key_values=cache, use_cache=True, output_hidden_states=True
            )
        else:
            with tap.capture():
                output = target.model(
                    ids,
                    past_key_values=cache,
                    use_cache=True,
                    output_hidden_states=True,
                )
        logits = target.lm_head(output.last_hidden_state)
        posterior = logits.argmax(-1).to(device)
        verify_ms = (now(device) - started) * 1000
        audit = {}
        if audit_logits:
            raw = logits.contiguous().view(torch.uint8).cpu().numpy()
            audit["logits_sha256"] = hashlib.sha256(raw).hexdigest()
            audit["verification_input_ids"] = ids[0].tolist()
        del logits

        started = now(device)
        accepted = int(
            (ids[:, 1:] == posterior[:, :-1]).long().cumprod(dim=1).sum().item()
        )
        committed = accepted + 1
        if hybrid or committed < block_size:
            cache.crop(committed - block_size)
        if ema is not None:
            ema.commit(output, length, committed, tap=tap)
        if history is not None:
            history.update(cache, length, length + committed)
        anchor = posterior[:, accepted : accepted + 1]
        length += committed
        context = target_features(output, layers)[:, :committed].contiguous()
        stats_ms = (now(device) - started) * 1000
        for token in ids[0, 1:committed].tolist() + [anchor.item()]:
            tokens.append(token)
            if len(tokens) >= limit or token in eos:
                break
        rounds.append(
            {
                "accepted": accepted,
                "target_forwards": 1,
                "gather_ms": gather_ms,
                "draft_ms": draft_ms,
                "verify_ms": verify_ms,
                "stats_ms": stats_ms,
                **audit,
            }
        )
    return tokens, {
        "rounds": rounds,
        "decode_seconds": now(device) - decode_start,
        "target_prefill_seconds": target_prefill,
        "signal_prefill_seconds": signal_prefill,
    }


@torch.inference_mode()
def greedy_reference(target, prompt, *, limit, eos, chunk_size=512, min_new=0):
    cache = DynamicCache(config=target.config)
    for chunk in prompt.split(chunk_size, dim=1):
        output = target.model(chunk, past_key_values=cache, use_cache=True)
    tokens = []
    for index in range(limit):
        logits = target.lm_head(output.last_hidden_state[:, -1:])
        if index < min_new and eos:
            logits[..., sorted(eos)] = -torch.inf
        token = logits.argmax(-1).to(prompt.device)
        tokens.append(token.item())
        if tokens[-1] in eos or index + 1 == limit:
            break
        output = target.model(token, past_key_values=cache, use_cache=True)
    return tokens
