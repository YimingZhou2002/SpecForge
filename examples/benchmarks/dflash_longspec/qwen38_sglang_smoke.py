"""Compare SGLang autoregressive decoding and exported DFlash2 on frozen prompts."""

import argparse
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path
from time import perf_counter

import requests

from specforge.benchmarks.client import Generation, SGLangClient
from specforge.benchmarks.config import BenchmarkConfig
from specforge.benchmarks.server import ManagedServer, build_server_args

from .data import load_longspec_requests
from .report import experiment_report


def generate(client, sample, limit):
    body = {
        "input_ids": sample["ids"],
        "sampling_params": {"temperature": 0, "top_k": 1, "max_new_tokens": limit},
        "stream": True,
    }
    start = perf_counter()
    first = None
    final = {}
    with requests.post(
        f"{client.base_url}/generate", json=body, stream=True,
        timeout=client.timeout_seconds,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b"data: "):
                continue
            if line[6:] == b"[DONE]":
                break
            final = json.loads(line[6:])
            if first is None and final.get("output_ids"):
                first = perf_counter()
            end = perf_counter()
    generation = Generation.from_response(final)
    ids = final.get("output_ids")
    if first is None or ids is None or len(ids) != generation.completion_tokens:
        raise RuntimeError("SGLang streaming response lacks cumulative token IDs")
    return {
        "source_id": sample["source_id"], "output_ids": ids,
        "completion_tokens": generation.completion_tokens,
        "verification_rounds": generation.spec_verify_count,
        "server_accept_length": generation.spec_accept_length,
        "ttft_seconds": first - start, "decode_seconds_after_first": end - first,
        "wall_seconds": end - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--port", type=int, default=37241)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--attention-backend", default="flashinfer")
    args = parser.parse_args()
    with experiment_report(args.run / "reports" / "sglang.json", "qwen38_sglang_smoke") as report:
        rows, protocol = load_longspec_requests(args.manifest, "test", 32768)
        counts = Counter()
        samples = []
        for row in rows:
            if counts[row["domain"]] == 0:
                samples.append(row)
            counts[row["domain"]] += 1
        config = BenchmarkConfig.model_validate({
            "model": args.target, "draft_model": args.draft,
            "tasks": [{"name": "jsonl", "path": str(args.manifest)}],
            "concurrency": 1,
            "server": {
                "launch": True, "base_url": f"http://127.0.0.1:{args.port}",
                "args": [
                    "--tp-size", "1", "--dtype", "bfloat16", "--context-length", "36864",
                    "--mem-fraction-static", "0.83", "--disable-radix-cache",
                    "--attention-backend", args.attention_backend,
                    "--disable-flashinfer-autotune", "--chunked-prefill-size", "2048",
                ],
            },
            "matrix": [
                {"label": "autoregressive"},
                {"label": "dflash2_window2048", "algorithm": "DFLASH", "draft_tokens": 8},
            ],
        })
        report.update(dataset=protocol, target=args.target, draft=args.draft,
                      max_new=args.max_new, gpu=args.gpu, evaluations={})
        client = SGLangClient(config.server.base_url, timeout_seconds=300)
        all_rows = []
        for entry in config.matrix:
            command = build_server_args(config, entry)
            with ManagedServer(client, command, env={"CUDA_VISIBLE_DEVICES": args.gpu}):
                generate(client, samples[0], 8)
                measured = [generate(client, sample, args.max_new) for sample in samples]
            all_rows.append(measured)
            path = args.run / f"sglang-{entry.label}.json"
            path.write_text(json.dumps(measured, indent=2) + "\n", encoding="utf-8")
            tokens = sum(row["completion_tokens"] for row in measured)
            rounds = [row["verification_rounds"] for row in measured]
            if entry.enabled and not all(value is not None and value > 0 for value in rounds):
                raise RuntimeError("SGLang DFlash2 did not report block verification")
            report["evaluations"][entry.label] = {
                "samples": len(measured), "tokens": tokens, "path": str(path),
                "end_to_end_tokens_per_second": tokens / sum(row["wall_seconds"] for row in measured),
                "decode_tokens_per_second": (tokens - len(measured)) / sum(
                    row["decode_seconds_after_first"] for row in measured
                ),
                "accept_length": tokens / sum(rounds) if entry.enabled else None,
            }
        report["first_output_differences"] = {
            ar["source_id"]: next(
                (i for i, (a, b) in enumerate(zip_longest(ar["output_ids"], spec["output_ids"]))
                 if a != b), None,
            )
            for ar, spec in zip(*all_rows, strict=True)
        }


if __name__ == "__main__":
    main()
