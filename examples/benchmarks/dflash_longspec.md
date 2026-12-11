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

## DFlash2

Use `examples/configs/offline/colocated/qwen3-8b-dflash2-longspec.yaml` with
the same capture files and context overrides. Set
`initialization.weights_from.checkpoint` to the canonical Qwen3-8B DFlash
artifact shared by the five arms. The recipe adds grouped causal convolution
and the native DFlash2 candidate selector to that initialization.

The HF benchmark accepts DFlash2 checkpoints directly and verifies one greedy
chain from the native candidate selector. Pass the same context options as in
training. Use `--documents-per-domain` for a balanced LongSpec subset.

## Qwen4 full LongSpec run

Initialize from `incoai/Qwen4-35B-A3B-DFlash2` at
`c5a9152602aa9af9165e518f1df3aa09688217fe` with official BF16
`Qwen/Qwen4-35B-A3B` at `c93e56b88723044caa5fb44d752795e41f7a0cc8`.
`qwen4_import` verifies the serving artifact against the canonical model and
writes two initializations with identical tensors. `stock` keeps the released
2,048-token causal window. `global` removes the fixed window and retains
causal attention. Use `global` for the full-history and all four EMA arms.
The EMA mixture uses 512 retrieved tokens, 512 recent tokens and α = 0.25.
The draft keeps the released eight slots, convolutions and candidate selector.

`qwen4_data` freezes 8,192 training documents and 60 validation documents in
the historical LongSpec mixture using the Qwen4 tokenizer. It records any
same-domain replacements needed to reach exact 16K and 32K lengths. The full
test has 150 documents per length, evenly split among book, arXiv and code.

Launch `python -m examples.benchmarks.dflash_longspec.qwen4_full RUN` after
preparing the pinned input directories and their reports under `RUN`.
The runner uses Transformers 5.27, checks 32K greedy parity, regenerates up
to 256 new tokens from the new target per training prompt, then fine-tunes
each arm for two epochs with effective batch eight, 16 anchors per example,
and a peak learning rate of 5e-6. It validates every 256 updates and finishes
at step 2,048. One target process captures each scheduled training example
into a bounded shared-memory queue. The launcher deletes each record after
all six arms acknowledge it. Evaluation generates up to 2,048 tokens per
request and records per-document acceptance, tokens and latency.

Qwen4 uses the merged hidden state at the DFlash2 capture boundary and the
target's post-indexer QSA probabilities to update EMA on committed rows.
All arms use the same HF target arithmetic. Qwen4 does not use the Qwen3
CUTLASS tap. Logs are in `RUN/logs`, and `RUN/reports/full.json` records the
exit status, checkpoints and evaluation reports.

## Qwen3.8-27B

Use official BF16 `Qwen/Qwen3.8-27B` and the pretrained
`incoai/Qwen3.8-27B-DFlash2` at `015e795645c74b1a0eeef3b570031fb62e769bc5`.
Pass `--target /path/to/Qwen3.8-27B` to the same full runner. The release
uses an eight-slot, bidirectional draft block and a 2,048-token window.
The full-history and EMA arms retain the block layout and remove that window.
The draft's five hidden taps use zero-based layers 5, 19, 33, 47 and 61.
EMA uses the preceding full-attention layers 3, 19, 31, 47 and 59. One frozen
target forward provides the features and probabilities at each training anchor.

The runner first checks 8-token verification against target greedy at 32K.
If it finds a token difference, it verifies one token at a time for the
acceptance comparison. The report records `block` or `serial` verification.
The serial verifier issues one target forward per committed token. Use its
acceptance and greedy parity as correctness metrics. Its throughput describes
the reference harness. The block verifier issues one target forward per round.

Use `qwen38_verify_audit` to compare these paths on the same frozen LongSpec
requests. Use `qwen38_sglang_smoke` with the window checkpoint exported via
`specforge export --converter sglang` to compare native autoregressive and
DFlash2 decoding. The native benchmark sends the frozen prompt IDs to SGLang
and records both verification counts and output-token differences. EMA
selection and attention mixing require serving-side integration.
