# DFlash context selection on LongSpec

The experiment uses the canonical Qwen3-8B DFlash preset with 16 slots per
block. All draft layers read the same positions. EMA averages target heads,
sums the five target layers, and advances once per committed query
(`beta = 0.9`). Its initial state uses the last 128 prefill queries over the
full prefix. The recent window and the older top-k are disjoint. Sparse
positions retain their original coordinates for RoPE.

The companion example runs a local HF target for research and parity checks.
SpecForge's inference plane and standard benchmark CLI use external servers.

## Training

Use the frozen LongSpec training and validation JSONL files containing
`id`, `prompt_ids`, and target-generated `response_ids`. Capture each split
once. All five training runs read the same capture records. Each record has
target hidden features and a compact set of indices and scores for the sampled
anchors. Capture files are offline feature files and can be removed once
training and comparison are complete.

To generate new target continuations from a tokenized prompt file, pass
`--regenerate-max-new 256`. Use the frozen regenerated files for comparisons
with the original run, which generated responses in batches.

```bash
python -m examples.benchmarks.dflash_longspec.prepare_features \
  --input /path/to/b_train_regen.jsonl --output-dir ./cache/longspec/train
python -m examples.benchmarks.dflash_longspec.prepare_features \
  --input /path/to/b_val_regen.jsonl --output-dir ./cache/longspec/val
```

Use `examples/configs/offline/colocated/qwen3-8b-dflash-longspec.yaml` with
`specforge train --config`. Set a separate `run_id` and `output_dir` for each
run. Use the same `initialization.checkpoint` for a matched fine-tune.

| Arm | Training overrides |
| --- | --- |
| Full DFlash | Use the example defaults |
| EMA 256 + window 256 | `training.objective_options.context_top_k=256 training.objective_options.context_window=256` |
| EMA 512 + window 512 | `training.objective_options.context_top_k=512 training.objective_options.context_window=512` |
| EMA 1024 + window 1024 | `training.objective_options.context_top_k=1024 training.objective_options.context_window=1024` |
| EMA mixture | `training.objective_options.context_top_k=512 training.objective_options.context_window=512 training.objective_options.context_ema_alpha=0.25 training.attention_backend=eager` |

The offline recipe uses captured anchors for the full control and the sparse
arms. Its EMA mixture interpolates the normalized draft history and target
EMA while preserving the probability mass on history and the draft block.

## Evaluation

Convert a trial checkpoint once or use a canonical checkpoint from training.
Conversion validates parameter names and shapes and preserves the recorded
evaluation policy. For checkpoints from the new training recipe, pass
`--top-k`, `--window`, and optionally `--alpha` for sparse arms. The frozen
manifest must sit beside its original tokenized prompt JSONL files.

```bash
python scripts/convert_dflash_context_checkpoint.py \
  --source /path/to/long_ema1024_window1024.pt \
  --draft-config specforge/config/draft/presets/qwen3-8b-dflash.yaml \
  --output ./outputs/converted-1024

python -m examples.benchmarks.dflash_longspec.evaluate \
  --checkpoint ./outputs/converted-1024 --manifest /path/to/manifest.json \
  --output-dir ./outputs/eval-1024 --split test --length 32768 \
  --max-new 2048 --compare-greedy
```

`samples.jsonl` records paired request IDs, generated token hashes and timings.
`reports/evaluation.json` includes throughput, acceptance, cohort hashes, and
greedy agreement. Evaluation uses the HF reference runner. The SGLang serving
export does not carry the EMA policy.

### CUTLASS target verification

EMA evaluation defaults to the tap on Qwen3 BF16, SM80, batch one, with a
16-token verification block. It reuses the scaled QK logits and LSE from
verification to update EMA. Prefill still computes the initial EMA from the
last 128 query rows. Full DFlash does not capture EMA.

Build the shared library once in the evaluation environment. The build
applies a small patch to the installed PyTorch attention header and uses
CUTLASS 4.0.0. PyTorch 2.14.1 has native grouped KV support; PyTorch 2.9.1
uses the additional grouped-KV patch. The library records its build version.

```bash
bash examples/benchmarks/dflash_longspec/cutlass_tap/build.sh /path/to/cutlass
```

Use `--cutlass-tap-library /path/to/tap.so` for a custom library location.
Use `--no-cutlass-tap` to run the QK recomputation control. The report records
which path produced the EMA. Benchmarking with `--audit-logits` records the
exact verification logits as hashes and adds synchronization overhead.
