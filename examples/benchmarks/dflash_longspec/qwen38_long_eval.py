"""Queue CodeSpan and LongSWE-Bench evaluation after the Qwen3.8 LongSpec run."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
from queue import SimpleQueue
import subprocess
import sys
import time
from zipfile import ZipFile

from .data import load_frozen_requests, sha256
from .report import experiment_report


ARMS = (
    "stock_window2048",
    "ema1024_window1024",
    "ema1024_window1024_mix",
    "ema_chunk64_window1024",
)
WORKLOADS = {
    "codespan64": (
        "Hehy/CodeSpan", "d0ec254c54a4b9a6a5a3e4d6f650f99ca3c467af",
        "CodeSpan.jsonl", 65536, 65536, 65536 + 2048,
    ),
    "lswe128": (
        "Steefano/LCB", "989d5eff750d65a72c522e47f8f745ef2e22906b",
        "LongSWE_Bench.zip", 131072, 131072 - 8192, 131072,
    ),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def log(event, **fields):
    print(json.dumps({"event": event, "utc_seconds": time.time(), **fields}), flush=True)


def codespan(path, encode, maximum):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            published = row["prompt"].removeprefix("<|im_start|>user\n")
            text, marker, _ = published.rpartition("<|im_end|>")
            if not marker or len(row["input_ids"]) != 65536:
                raise ValueError(f"Invalid published CodeSpan prompt: {row['id']}")
            prefix, suffix = encode(text)
            n = len(prefix) + len(suffix)
            if n < maximum:
                raise ValueError(f"CodeSpan prompt has only {n} target tokens: {row['id']}")
            rows.append({
                "source_id": row["id"], "domain": "code", "source": row["source"],
                "original_target_tokens": n, "ids": prefix[:maximum - len(suffix)] + suffix,
            })
    if len(rows) != 32:
        raise ValueError(f"Expected all 32 published CodeSpan rows, found {len(rows)}")
    return rows, len(rows)


def longswe(path, encode, maximum):
    from pyarrow import ipc

    member = "LongSWE_Bench/128K/test/data-00000-of-00001.arrow"
    with ZipFile(path) as archive, archive.open(member) as stream:
        table = ipc.open_stream(stream).read_all().select(
            ["instance_id", "retrieval_strategy", "text"]
        )
    candidates = []
    for row_index, row in enumerate(table.to_pylist()):
        prefix, suffix = encode(row["text"])
        if 98304 <= len(prefix) + len(suffix) <= maximum:
            candidates.append({
                "source_id": row["instance_id"], "source_row": row_index,
                "domain": "code", "retrieval_strategy": row["retrieval_strategy"],
                "ids": prefix + suffix,
            })
    unique = {}
    for row in sorted(candidates, key=lambda row: (-len(row["ids"]), row["source_row"])):
        unique.setdefault(row["source_id"], row)
    if not unique:
        raise ValueError("No official LSWE prompts fit the requested length range")
    return list(unique.values())[:32], len(unique)


def prepare(run, target):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)

    def encode(text):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        prefix, marker, suffix = rendered.rpartition("<|im_end|>")
        if not marker:
            raise ValueError("Target chat template has no assistant boundary")
        return (
            tokenizer.encode(prefix, add_special_tokens=False),
            tokenizer.encode(marker + suffix, add_special_tokens=False),
        )

    manifests = {}
    data = run / "data"
    data.mkdir(exist_ok=True)
    download = read_json(run / "reports/download.json")
    if download["status"] != "completed":
        raise RuntimeError(f"Dataset download failed: {download.get('error')}")
    for name, (repo, revision, filename, length, max_input, budget) in WORKLOADS.items():
        source = run / "sources" / filename
        source_digest = sha256(source)
        if source_digest != download["results"][filename]["sha256"]:
            raise ValueError(f"Dataset source checksum changed: {source}")
        loader = codespan if name == "codespan64" else longswe
        rows, eligible = loader(source, encode, max_input)
        path = data / f"{name}.jsonl"
        path.write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
            encoding="utf-8",
        )
        manifest = {
            "repository": repo, "revision": revision, "source_sha256": source_digest,
            "tokenizer_sha256": sha256(target / "tokenizer.json"),
            "length": length, "max_input_tokens": max_input,
            "total_context_budget": budget, "eligible_documents": eligible,
            "test": {"path": path.name, "requests": len(rows), "sha256": sha256(path)},
        }
        manifest_path = data / f"{name}.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        _, protocol = load_frozen_requests(manifest_path, length, 2048)
        manifests[name] = manifest_path
        log("data_ready", workload=name, documents=len(rows), eligible=eligible, **protocol)
    return manifests


def wait_for_long_spec(previous, devices):
    full_pid = int((previous / "full.pid").read_text())
    log("waiting_for_longspec", pid=full_pid, path=str(previous / "reports/full.json"))
    proc = Path("/proc") / str(full_pid)
    while (proc / "cmdline").exists():
        try:
            command = (proc / "cmdline").read_bytes()
        except FileNotFoundError:
            break
        if str(previous).encode() not in command or b"qwen38_retrain" not in command:
            break
        time.sleep(20)
    while True:
        used = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits",
        ], text=True)
        memory = {int(gpu): int(mib) for gpu, mib in (line.split(",") for line in used.splitlines())}
        if all(memory[device] < 512 for device in devices):
            return
        time.sleep(20)


def evaluate(run, target, checkpoint, manifest, workload, arm, pair, *, smoke):
    length = WORKLOADS[workload][3]
    phase = "smoke" if smoke else "results"
    output = run / phase / f"{workload}-{arm}"
    output.mkdir(parents=True, exist_ok=True)
    args = [
        sys.executable, "-u", "-m", "examples.benchmarks.dflash_longspec.evaluate",
        "--target", str(target), "--checkpoint", str(checkpoint),
        "--requests-manifest", str(manifest), "--output-dir", str(output),
        "--length", str(length), "--verification", "block",
        "--target-weight-gib", "32", "--prefill-chunk-size", "256",
        "--draft-backend", "sdpa" if arm == ARMS[0] else "eager",
    ]
    args.extend(
        ["--limit", "1", "--max-new", "32", "--compare-greedy"] if smoke
        else ["--max-new", "2048"]
    )
    log("eval_started", workload=workload, arm=arm, phase=phase, gpus=pair)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, pair))}
    with (output / "worker.log").open("w", encoding="utf-8") as stream:
        result = subprocess.run(args, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
    path = output / "reports/evaluation.json"
    report = read_json(path) if path.is_file() else {}
    if result.returncode or report.get("status") != "completed":
        raise RuntimeError(f"{report.get('error') or result.returncode}; see {output / 'worker.log'}")
    metrics = report["results"]["metrics"]
    if metrics.get("target_forwards") != metrics["verification_rounds"]:
        raise RuntimeError(f"Expected one target forward per verification block: {path}")
    log("eval_completed", workload=workload, arm=arm, phase=phase, report=str(path))
    return {"path": str(path), **report["results"]["metrics"]}


def check_outputs(run, workload):
    outputs = {}
    for arm in ARMS:
        path = run / "results" / f"{workload}-{arm}" / "samples.jsonl"
        if path.is_file():
            with path.open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            outputs[arm] = {row["source_id"]: row["generated_sha256"] for row in rows}
    baseline = outputs.get(ARMS[0], {})
    return {
        arm: {
            "paired": len(baseline.keys() & hashes.keys()),
            "exact": sum(baseline[key] == hashes[key] for key in baseline.keys() & hashes.keys()),
        }
        for arm, hashes in outputs.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    pairs = ((0, 2), (3, 4), (5, 6))
    with (run / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = "prepare" if args.prepare_only else "full"
        with experiment_report(run / "reports" / f"{stage}.json", f"qwen38_long_eval_{stage}") as report:
            manifests = {
                workload: run / "data" / f"{workload}.json" for workload in WORKLOADS
            }
            if args.prepare_only or any(not path.is_file() for path in manifests.values()):
                manifests = prepare(run, args.target)
            report["manifests"] = {k: str(v) for k, v in manifests.items()}
            if args.prepare_only:
                return
            checkpoints = {
                arm: args.after / "models" / arm / "step-02048" for arm in ARMS
            }
            for arm, path in checkpoints.items():
                train = read_json(args.after / "reports" / f"train-{arm}.json")
                if train["status"] != "completed" or str(path) != train["results"]["checkpoint"]:
                    raise ValueError(f"Final checkpoint does not match the training report: {path}")
            report.update(
                checkpoints={k: str(v) for k, v in checkpoints.items()},
                target=str(args.target), max_new=2048, verification="block", evaluations={},
            )
            wait_for_long_spec(args.after, {gpu for pair in pairs for gpu in pair})
            devices = SimpleQueue()
            for pair in pairs:
                devices.put(pair)

            def work(workload, arm):
                pair = devices.get()
                try:
                    settings = (run, args.target, checkpoints[arm], manifests[workload], workload, arm, pair)
                    smoke = evaluate(*settings, smoke=True)
                    return {"status": "completed", "smoke": smoke, "metrics": evaluate(*settings, smoke=False)}
                except Exception as exc:
                    log("eval_failed", workload=workload, arm=arm, error=str(exc))
                    return {"status": "failed", "error": str(exc)}
                finally:
                    devices.put(pair)

            with ThreadPoolExecutor(max_workers=len(pairs)) as pool:
                jobs = {
                    f"{workload}-{arm}": pool.submit(work, workload, arm)
                    for workload in WORKLOADS for arm in ARMS
                }
                for name, future in jobs.items():
                    report["evaluations"][name] = future.result()
            report["output_parity_against_window"] = {
                workload: check_outputs(run, workload) for workload in WORKLOADS
            }
            failed = [k for k, v in report["evaluations"].items() if v["status"] != "completed"]
            if failed:
                raise RuntimeError(f"Unsuccessful evaluations: {', '.join(failed)}")


if __name__ == "__main__":
    main()
