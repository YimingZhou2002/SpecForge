#include "kernel_gqa.h"

using Kernel = PyTorchMemEffAttention::AttentionKernel<
    cutlass::bfloat16_t, cutlass::arch::Sm80, true, 64, 128, 128, true, true>;

extern "C" const char* dflash_tap_torch_version() {
  return SPECFORGE_TORCH_VERSION;
}

extern "C" int dflash_tap(
    const void* q, const void* k, const void* v, const void* bias,
    void* out, float* lse, float* scores,
    const int64_t* strides, int keys, int capture_rows, float scale, cudaStream_t stream) {
  constexpr int queries = 16;
  constexpr int heads = 32;
  constexpr int channels = 128;
  if (capture_rows < 0 || capture_rows > queries) {
    return cudaErrorInvalidValue;
  }
  Kernel::Params p;
  p.query_ptr = static_cast<const Kernel::scalar_t*>(q);
  p.key_ptr = static_cast<const Kernel::scalar_t*>(k);
  p.value_ptr = static_cast<const Kernel::scalar_t*>(v);
  p.attn_bias_ptr = static_cast<const Kernel::scalar_t*>(bias);
  p.output_ptr = static_cast<Kernel::output_t*>(out);
  p.logsumexp_ptr = lse;
  p.captured_logits = scores;
  p.capture_rows = capture_rows;
  p.head_dim = channels;
  p.head_dim_value = channels;
  p.num_queries = queries;
  p.num_keys = keys;
  p.num_heads = heads;
#ifdef SPECFORGE_NATIVE_GQA
  p.q_heads_per_kv = 4;
#endif
  p.num_batches = 1;
  p.scale = scale;
  p.q_strideB = strides[0];
  p.q_strideH = strides[1];
  p.q_strideM = strides[2];
  p.k_strideB = strides[3];
  p.k_strideH = strides[4];
  p.k_strideM = strides[5];
  p.v_strideB = strides[6];
  p.v_strideH = strides[7];
  p.v_strideM = strides[8];
  p.bias_strideB = strides[9];
  p.bias_strideH = strides[10];
  p.bias_strideM = strides[11];
  p.o_strideM = heads * channels;
  auto kernel = PyTorchMemEffAttention::attention_kernel_batched_impl<Kernel>;
  constexpr auto shared_bytes = sizeof(Kernel::SharedStorage);
  if (shared_bytes > 0xc000) {
    const auto status = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
    if (status != cudaSuccess) {
      return status;
    }
  }
  kernel<<<p.getBlocksGrid(), p.getThreadsGrid(), shared_bytes, stream>>>(p);
  return cudaGetLastError();
}
