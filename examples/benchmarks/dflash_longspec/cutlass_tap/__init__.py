"""Capture Qwen3 verification attention from the SM80 PyTorch CUTLASS kernel."""

import ctypes
import threading
from contextlib import contextmanager

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

_SDPA_LOCK = threading.RLock()
SUPPORTED_TORCH = frozenset({"2.9.1", "2.14.1"})


@triton.jit(do_not_specialize=["total", "committed", "end", "start"])
def _reduce_ema(
    raw,
    lse,
    previous,
    output,
    total,
    committed,
    end,
    start,
    beta,
    TOKEN_BLOCK: tl.constexpr,
):
    positions = tl.program_id(0) * TOKEN_BLOCK + tl.arange(0, TOKEN_BLOCK)
    heads = tl.arange(0, 32)
    layer = tl.program_id(1)
    value = tl.load(previous + layer * start + positions, positions < start, other=0.0)
    for row in range(committed):
        normalizer = tl.load(lse + layer * 1024 + heads * 32 + row)
        scores = tl.load(
            raw
            + ((layer * 32 + heads[:, None]) * 16 + row) * total
            + positions[None, :],
            positions[None, :] < end,
            other=-float("inf"),
        )
        probability = tl.exp(scores - normalizer[:, None])
        value = value * beta + tl.sum(probability, axis=0) * ((1.0 - beta) / 32.0)
    tl.store(output + layer * end + positions, value, positions < end)


class CutlassAttentionTap:
    def __init__(self, target, layers, library_path):
        version = torch.__version__.partition("+")[0]
        config = target.config
        capabilities = (
            config.model_type,
            config._attn_implementation,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        )
        if (
            capabilities != ("qwen3", "sdpa", 32, 8, 128)
            or target.lm_head.weight.dtype != torch.bfloat16
            or torch.cuda.get_device_capability(target.lm_head.weight.device) != (8, 0)
            or version not in SUPPORTED_TORCH
        ):
            raise ValueError(
                "CUTLASS capture requires Qwen3 BF16 SDPA with 32/8 heads, SM80, "
                f"and PyTorch {' or '.join(sorted(SUPPORTED_TORCH))}"
            )
        self.config = config
        self.layers = {layer: index for index, layer in enumerate(layers)}
        self.library = ctypes.CDLL(str(library_path.resolve()))
        try:
            build_version = self.library.dflash_tap_torch_version
        except AttributeError:
            raise ValueError(
                f"build an updated CUTLASS tap to replace {library_path}"
            ) from None
        build_version.argtypes = []
        build_version.restype = ctypes.c_char_p
        if build_version().decode() != version:
            raise ValueError(f"{library_path} was not built for PyTorch {version}")
        self.tap = self.library.dflash_tap
        self.tap.argtypes = (
            [ctypes.c_void_p] * 7
            + [ctypes.POINTER(ctypes.c_int64)]
            + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        )
        self.tap.restype = ctypes.c_int
        self.clear()

    def clear(self):
        self.raw = self.lse = self.bias = self.output = None
        self.seen = set()

    @contextmanager
    def capture(self):
        """Install the dispatcher only while the target verifies one block."""
        self.clear()
        with _SDPA_LOCK:
            original = ALL_ATTENTION_FUNCTIONS["sdpa"]

            def dispatch(module, q, k, v, attention_mask, scaling, **kwargs):
                if module.config is self.config and module.layer_idx in self.layers:
                    return self._capture_attention(
                        module, q, k, v, attention_mask, scaling
                    )
                return original(
                    module, q, k, v, attention_mask, scaling=scaling, **kwargs
                )

            ALL_ATTENTION_FUNCTIONS.register("sdpa", dispatch)
            try:
                yield
                if self.seen != self.layers.keys():
                    raise RuntimeError(
                        "CUTLASS capture did not see every configured target layer"
                    )
            except BaseException:
                self.clear()
                raise
            finally:
                ALL_ATTENTION_FUNCTIONS.register("sdpa", original)

    def _capture_attention(self, module, q, k, v, mask, scale):
        keys = k.shape[-2]
        if (
            q.shape != (1, 32, 16, 128)
            or k.shape != (1, 8, keys, 128)
            or v.shape != k.shape
            or any(t.dtype != torch.bfloat16 or t.stride(-1) != 1 for t in (q, k, v))
            or mask is None
            or mask.dtype != torch.bool
            or mask.shape != (1, 1, 16, keys)
        ):
            raise ValueError(
                "CUTLASS capture requires batch 1, a 16-token verification block and its causal mask"
            )
        if self.raw is None:
            count = len(self.layers)
            self.output = q.new_empty((count, 1, 16, 32, 128))
            self.raw = q.new_empty((count, 32, 16, keys), dtype=torch.float32)
            self.lse = q.new_empty((count, 32, 32), dtype=torch.float32)
            bias = torch.zeros_like(mask, dtype=q.dtype).masked_fill_(~mask, -torch.inf)
            self.bias = F.pad(bias, (0, (-keys) % 8))[..., :keys].expand(
                1, 32, 16, keys
            )
        index = self.layers[module.layer_idx]
        out, lse, raw = self.output[index], self.lse[index], self.raw[index]
        strides = (ctypes.c_int64 * 12)(
            *(s for t in (q, k, v, self.bias) for s in t.stride()[:3])
        )
        status = self.tap(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            self.bias.data_ptr(),
            out.data_ptr(),
            lse.data_ptr(),
            raw.data_ptr(),
            strides,
            keys,
            16,
            scale,
            torch.cuda.current_stream(q.device).cuda_stream,
        )
        if status:
            raise RuntimeError(
                f"CUTLASS attention capture failed with CUDA error {status}"
            )
        self.seen.add(module.layer_idx)
        return out, None

    def update_ema(self, scores, start, committed, beta):
        """Reduce captured logits over heads and incorporate committed queries only."""
        if (
            self.raw is None
            or self.raw.shape[-1] != start + 16
            or not 1 <= committed <= 16
        ):
            raise RuntimeError(
                "Captured attention does not match the committed target block"
            )
        previous = torch.stack(scores)
        end = start + committed
        updated = previous.new_empty((len(scores), end))
        try:
            _reduce_ema[(triton.cdiv(end, 32), len(scores))](
                self.raw,
                self.lse,
                previous,
                updated,
                self.raw.shape[-1],
                committed,
                end,
                start,
                beta,
                32,
            )
        finally:
            self.clear()
        return list(updated.unbind())
