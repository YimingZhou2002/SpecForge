#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cutlass_root=${1:?Pass the root of the CUTLASS 4.0.0 source tree}
torch_info=$("${PYTHON:-python}" -c 'from pathlib import Path; import torch; print(torch.__version__.partition("+")[0]); print(Path(torch.__file__).parent / "include")')
mapfile -t torch_build <<< "$torch_info"
torch_version=${torch_build[0]}
torch_include=${torch_build[1]}
output=${2:-"$source_dir/tap_gqa-$torch_version.so"}
build_dir=$(mktemp -d)
trap 'rm -rf -- "$build_dir"' EXIT
source_header="$torch_include/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h"

native_gqa=()
case "$torch_version" in
    2.9.1) ;;
    2.14.1) native_gqa=(-DSPECFORGE_NATIVE_GQA) ;;
    *) echo "Unsupported PyTorch version for CUTLASS capture: $torch_version" >&2; exit 1 ;;
esac
patch --batch --fuzz=0 -o "$build_dir/kernel_gqa.h" "$source_header" "$source_dir/capture_logits.patch"
if [[ "$torch_version" == 2.9.1 ]]; then
    patch --batch --fuzz=0 "$build_dir/kernel_gqa.h" "$source_dir/legacy_gqa.patch"
fi

"${NVCC:-nvcc}" -O3 -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda \
    -arch=sm_80 -shared -Xcompiler=-fPIC \
    "-DSPECFORGE_TORCH_VERSION=\"$torch_version\"" "${native_gqa[@]}" \
    -I"$build_dir" \
    -I"$torch_include" -I"$cutlass_root/include" -I"$cutlass_root/tools/util/include" \
    "$source_dir/tap_gqa.cu" -o "$output"
