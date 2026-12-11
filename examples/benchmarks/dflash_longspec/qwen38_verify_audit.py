"""Compare serial and block verification on the same LongSpec requests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from .report import experiment_report


ARMS = ("stock_window2048", "ema1024_window1024")


def audit(run, source, target, arm, gpu):
    checkpoint = source / "models" / arm / "step-02048"
    manifest = source / "data" / "benchmark.json"
    results = {}
    for verification in ("block", "serial"):
        output = run / arm / verification
        output.mkdir(parents=True)
        args = [
            sys.executable, "-u", "-m", "examples.benchmarks.dflash_longspec.evaluate",
            "--target", str(target), "--checkpoint", str(checkpoint),
            "--manifest", str(manifest), "--output-dir", str(output),
            "--length", "32768", "--documents-per-domain", "1",
            "--max-new", "128", "--verification", verification, "--compare-greedy",
            "--draft-backend", "sdpa" if arm == ARMS[0] else "eager",
        ]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        with (output / "worker.log").open("w", encoding="utf-8") as stream:
            status = subprocess.run(
                args, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False
            ).returncode
        path = output / "reports" / "evaluation.json"
        if status or not path.is_file():
            results[verification] = {"exit_status": status, "log": str(output / "worker.log")}
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        with (output / "samples.jsonl").open(encoding="utf-8") as stream:
            divergences = {
                row["source_id"]: row["first_greedy_difference"]
                for line in stream
                for row in [json.loads(line)]
            }
        results[verification] = {
            **report["results"]["metrics"], "first_greedy_difference": divergences,
            "report": str(path), "exit_status": status,
        }
        print(json.dumps({"event": "audit_result", "arm": arm, "verification": verification,
                          **results[verification]}), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs=2, required=True)
    args = parser.parse_args()
    with experiment_report(args.run / "reports" / "full.json", "qwen38_verify_audit") as report:
        report.update(source=str(args.source), target=str(args.target), checkpoint_step=2048,
                      prompt_tokens=32768, max_new=128, gpus=args.gpus, evaluations={})
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {
                arm: pool.submit(audit, args.run, args.source, args.target, arm, gpu)
                for arm, gpu in zip(ARMS, args.gpus, strict=True)
            }
            for arm, future in jobs.items():
                report["evaluations"][arm] = future.result()
        if any(
            result["exit_status"]
            for arm in report["evaluations"].values() for result in arm.values()
        ):
            raise RuntimeError("A verification diagnostic failed")


if __name__ == "__main__":
    main()
