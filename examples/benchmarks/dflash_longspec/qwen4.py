"""HF text-only hybrid Qwen targets and DFlash auxiliary capture."""

from contextlib import ExitStack
from types import SimpleNamespace

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

HYBRID_QWEN_TYPES = {"qwen4_moe_text", "qwen3_5_text"}


class HybridQwenTarget:
    def __init__(self, model, layers, *, capture_ema):
        self.text = model.model.language_model
        self.config = self.text.config
        self.lm_head = model.get_output_embeddings()
        self.generation_config = model.generation_config
        self.device = model.get_input_embeddings().weight.device
        self.layers = layers
        self.capture_ema = capture_ema
        self.qsa = self.config.model_type == "qwen4_moe_text"
        if self.qsa:
            if any(layer + 1 >= self.config.num_hidden_layers for layer in layers):
                raise ValueError(
                    "Qwen4 features require a following attention boundary"
                )
            if capture_ema and any(
                self.config.layer_types[layer] != "indexed_attention"
                for layer in layers
            ):
                raise ValueError("Qwen4 EMA features require QSA layers")
            self.ema_layers = tuple(layers)
        else:
            # Qwen3.8's published hidden taps include Gated DeltaNet layers.
            # Pair each tap with its latest full-attention layer for EMA.
            full = [
                i
                for i, kind in enumerate(self.config.layer_types)
                if kind == "full_attention"
            ]
            self.ema_layers = tuple(
                dict.fromkeys(max(i for i in full if i <= layer) for layer in layers)
            )

    def get_input_embeddings(self):
        return self.text.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def model(
        self,
        ids,
        *,
        past_key_values,
        use_cache,
        output_hidden_states=False,
        capture_attention=True,
    ):
        hidden = [None] * (self.config.num_hidden_layers + 1)
        rows = {}

        def capture_hidden(layer):
            def hook(_module, _inputs, output):
                hidden[layer + 1] = (output[0] if self.qsa else output).to(self.device)

            return hook

        def capture_attention(layer):
            def hook(_module, _inputs, output):
                rows[layer] = (
                    output[1].mean(dim=1, dtype=torch.float32)[0].to(self.device)
                )

            return hook

        with ExitStack() as stack:
            if output_hidden_states:
                for layer in self.layers:
                    module = self.text.layers[layer]
                    if self.qsa:
                        # Qwen4 serving captures the next merged attention input.
                        module = self.text.layers[layer + 1].attn_hyper_connection
                    stack.enter_context(
                        module.register_forward_hook(capture_hidden(layer))
                    )
                if self.capture_ema and capture_attention:
                    for layer in self.ema_layers:
                        stack.enter_context(
                            self.text.layers[layer].self_attn.register_forward_hook(
                                capture_attention(layer)
                            )
                        )
            result = self.text(ids, cache=past_key_values, use_cache=use_cache)
        return SimpleNamespace(
            last_hidden_state=result.last_hidden_state,
            hidden_states=hidden,
            attention_rows=rows,
        )


def load_target(path, layers, *, capture_ema, max_gpu_weight_gib=70):
    config = AutoConfig.from_pretrained(path)
    if config.model_type in {"qwen4_moe", "qwen3_5"}:
        # Leave the target's native QSA enabled. The eager backend exposes the
        # same weights used for V, so verification never recomputes QK for EMA.
        max_memory = {
            device: min(
                max_gpu_weight_gib * 2**30,
                torch.cuda.mem_get_info(device)[0] - 8 * 2**30,
            )
            for device in range(torch.cuda.device_count())
        }
        qsa = config.model_type == "qwen4_moe"
        required = 108 if qsa else 56
        if sum(max_memory.values()) < required * 2**30:
            raise RuntimeError(
                f"{config.model_type} BF16 needs {required} GiB of GPU weight capacity"
            )
        model_options = {"experts_implementation": "grouped_mm"} if qsa else {}
        model = AutoModelForImageTextToText.from_pretrained(
            path,
            config=config,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            device_map="auto",
            max_memory=max_memory,
            use_kernels=False,
            **model_options,
        ).eval()
        device_map = getattr(model, "hf_device_map", {})
        if model.get_input_embeddings().weight.device.type != "cuda" or {
            "cpu",
            "disk",
        } & set(device_map.values()):
            raise RuntimeError(f"Unexpected target offload: {device_map}")
        return HybridQwenTarget(model, layers, capture_ema=capture_ema)
    return (
        AutoModelForCausalLM.from_pretrained(
            path,
            config=config,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
