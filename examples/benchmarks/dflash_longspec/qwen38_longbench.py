"""Evaluate matched Qwen3.8 DFlash2 checkpoints on the complete LongBench v1 test."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
from time import monotonic
from zipfile import ZipFile

import torch
from transformers import AutoTokenizer

from specforge.modeling.draft.hf_config import SpecForgeDraftConfig

from .data import sha256
from .decode import decode
from .evaluate import load_draft, make_policy
from .layer_trial import PICKS
from .qwen4 import load_target
from .qwen4_full import execute, log, wait_for_report
from .report import experiment_report


ARMS = ("stock_window2048", "ema1024_window1024", "ema1024_window1024_mix")
RAG_TASKS = ("hotpotqa", "2wikimqa", "musique", "dureader", "passage_retrieval_en", "passage_retrieval_zh")
RAW_PROMPT = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}
FIRST_LINE = {"trec", "triviaqa", "samsum", "lsht"}
REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
ARCHIVE_SHA = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
PROMPT_CAP = 32768


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def task_rows(archive, task):
    with archive.open(f"data/{task}.jsonl") as stream:
        yield from map(json.loads, (line for line in stream if line.strip()))


def encode(tokenizer, template, task, row):
    prompt = template.format_map(row)
    if task not in RAW_PROMPT:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
    ids = tokenizer.encode(prompt, add_special_tokens=False, verbose=False)
    size = len(ids)
    if size > PROMPT_CAP:
        ids = ids[:PROMPT_CAP // 2] + ids[-PROMPT_CAP // 2:]
    return ids, size


def score(metric, task, prediction, sample):
    if task in FIRST_LINE:
        prediction = prediction.lstrip("\n").split("\n")[0]
    return max(
        metric(prediction, answer, all_classes=sample["all_classes"])
        for answer in sample["answers"]
    )


def metrics(rows):
    rounds = sum(r["rounds"] for r in rows)
    accepted = sum(r["accepted"] for r in rows)
    tokens = sum(r["generated_tokens"] for r in rows)
    next_tokens = tokens - len(rows)
    return {
        "requests": len(rows),
        "score": 100 * mean(r["score"] for r in rows),
        "generated_tokens": tokens,
        "verification_rounds": rounds,
        "target_forwards": sum(r["target_forwards"] for r in rows),
        "mean_accept_length": 1 + accepted / rounds if rounds else None,
        "tpot_ms": (
            1000 * sum(r["decode_seconds"] for r in rows) / next_tokens if next_tokens else None
        ),
        "mean_prefill_seconds": mean(r["prefill_seconds"] for r in rows),
        "middle_truncated": sum(r["prompt_tokens"] != r["original_prompt_tokens"] for r in rows),
    }


def worker(args, arm, shard, shards, report, directory, templates, limits):
    # Use the official LongBench scoring functions at the recorded source revision.
    sys.path.insert(0, str(args.run / "sources" / "scoring"))
    sys.path.insert(0, str(directory))
    from eval import dataset2metric

    checkpoint = args.source / "models" / arm / f"step-{args.steps:05d}"
    settings = read_json(checkpoint / "dflash_context.json")["settings"]
    policy = make_policy(
        argparse.Namespace(top_k=None, window=None, alpha=None), settings
    )
    config = SpecForgeDraftConfig.from_json_file(checkpoint / "config.json")
    layers = config.draft.spec_config.target_features.target_layer_ids
    target = load_target(
        args.target,
        layers,
        capture_ema=policy is not None
        or any(mode in PICKS for mode in settings.get("layer_history", ())),
    )
    draft = load_draft(checkpoint, target, "eager" if policy and policy.alpha else "sdpa")
    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    eos = target.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else (eos,))
    output = args.run / "results" / f"{arm}-{shard}"
    output.mkdir(parents=True, exist_ok=True)
    names = args.tasks or (
        *RAG_TASKS,
        *(name for name in templates if name not in RAG_TASKS),
    )
    report.update(checkpoint=str(checkpoint), tasks={}, verification="block")
    with ZipFile(args.run / "sources" / "data.zip") as archive:
        for task in names:
            samples = list(task_rows(archive, task))[shard::shards]
            samples = samples[: args.limit_per_task]
            task_eos = (
                {tokenizer.eos_token_id, tokenizer.encode("\n", add_special_tokens=False)[-1]}
                if task == "samsum" else eos
            )
            path = output / f"{task}.jsonl"
            rows = []
            if path.exists():
                with path.open(encoding="utf-8") as saved:
                    rows = list(map(json.loads, saved))
            if [r["source_id"] for r in rows] != [s["_id"] for s in samples[:len(rows)]]:
                raise ValueError(f"Progress file does not match dataset order: {path}")
            if len(rows) < len(samples):
                log("longbench_task_started", arm=arm, shard=shard, task=task, samples=len(samples))
            with path.open("a", encoding="utf-8") as stream:
                for sample in samples[len(rows):]:
                    ids, length = encode(tokenizer, templates[task], task, sample)
                    tokens, timings = decode(
                        target, draft, torch.tensor([ids], device=target.device),
                        limit=limits[task], eos=task_eos, policy=policy, verification="block",
                    )
                    rounds = timings["rounds"]
                    if any(round_["target_forwards"] != 1 for round_ in rounds):
                        raise RuntimeError("Expected one target forward per verification block")
                    text = tokenizer.decode(tokens, skip_special_tokens=True)
                    row = {
                        "source_id": sample["_id"],
                        "score": score(dataset2metric[task], task, text, sample),
                        "prediction": text,
                        "generated_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                        "generated_tokens": len(tokens),
                        "prompt_tokens": len(ids),
                        "original_prompt_tokens": length,
                        "rounds": len(rounds),
                        "target_forwards": sum(x["target_forwards"] for x in rounds),
                        "accepted": sum(x["accepted"] for x in rounds),
                        "decode_seconds": timings["decode_seconds"],
                        "prefill_seconds": (
                            timings["target_prefill_seconds"] + timings["signal_prefill_seconds"]
                        ),
                    }
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    if len(rows) % 25 == 0:
                        log("longbench_progress", arm=arm, shard=shard, task=task,
                            completed=len(rows), total=len(samples))
            report["tasks"][task] = {"samples": str(path), **metrics(rows)}
            if task == RAG_TASKS[-1]:
                (output / "rag.done").touch()
            log("longbench_task_completed", arm=arm, shard=shard, task=task,
                **report["tasks"][task])


def summarize(arms, names):
    all_tasks = {}
    for task in names:
        cohorts = {}
        for arm, shards in arms.items():
            rows = {}
            for path in shards:
                with (path / f"{task}.jsonl").open(encoding="utf-8") as stream:
                    for line in stream:
                        row = json.loads(line)
                        if row["source_id"] in rows:
                            raise ValueError(f"Duplicate request in {task}: {row['source_id']}")
                        rows[row["source_id"]] = row
            cohorts[arm] = rows
        baseline = cohorts[ARMS[0]]
        if any(set(rows) != set(baseline) for rows in cohorts.values()):
            raise ValueError(f"Incomplete common cohort for {task}")
        matched = {
            key for key, row in baseline.items()
            if all(r[key]["generated_sha256"] == row["generated_sha256"] for r in cohorts.values())
        }
        all_tasks[task] = {
            arm: {
                **metrics(list(rows.values())),
                "exact_output_matches": sum(
                    row["generated_sha256"] == baseline[key]["generated_sha256"]
                    for key, row in rows.items()
                ),
                "common_exact_metrics": metrics([rows[key] for key in sorted(matched)]) if matched else None,
            }
            for arm, rows in cohorts.items()
        }
    return all_tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--gpus", nargs="+", default=("0", "2", "3", "4", "5", "6"))
    parser.add_argument("--worker", nargs=3)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--limit-per-task", type=int)
    args = parser.parse_args()
    stage = "full" if args.worker is None else f"{args.worker[0]}-{args.worker[1]}"
    with experiment_report(args.run / "reports" / f"{stage}.json", "qwen38_longbench") as report:
        directory = args.run / "sources" / "LongBench" / "LongBench"
        templates = read_json(directory / "config" / "dataset2prompt.json")
        limits = read_json(directory / "config" / "dataset2maxlen.json")
        if args.worker is not None:
            arm, shard, shards = args.worker
            worker(args, arm, int(shard), int(shards), report, directory, templates, limits)
            return
        if sha256(args.run / "sources" / "data.zip") != ARCHIVE_SHA:
            raise ValueError("Wrong LongBench v1 archive checksum")
        if len(set(args.gpus)) != len(args.gpus) or len(args.gpus) % len(ARMS):
            raise ValueError("GPU list must assign the same number of workers per arm")
        with ZipFile(args.run / "sources" / "data.zip") as archive:
            counts = {task: sum(1 for _ in task_rows(archive, task)) for task in templates}
        report.update(
            dataset="zai-org/LongBench", revision=REVISION, dataset_sha256=ARCHIVE_SHA,
            target=str(args.target), prompt_cap=PROMPT_CAP, verification="block",
            task_requests=counts, official_max_new=limits, rag_tasks=RAG_TASKS,
            scoring_revision="2e00731f8d0bff23dc4325161044d0ed8af94c1e",
            checkpoints={arm: str(args.source / "models" / arm / "step-02048") for arm in ARMS},
        )
        log("longbench_ready", tasks=len(counts), samples=sum(counts.values()), gpus=args.gpus)
        shards = len(args.gpus) // len(ARMS)
        jobs = {
            f"{arm}-{shard}": (
                args.gpus[index * shards + shard], "qwen38_longbench", [
                    args.run, "--source", args.source, "--target", args.target,
                    "--worker", arm, shard, shards,
                ]
            )
            for index, arm in enumerate(ARMS) for shard in range(shards)
        }
        outputs = {
            arm: [args.run / "results" / f"{arm}-{shard}" for shard in range(shards)]
            for arm in ARMS
        }
        rag_report = args.run / "reports" / "rag.json"
        last_poll = 0.0

        def finish_rag():
            nonlocal last_poll
            moment = monotonic()
            if moment - last_poll < 15 or rag_report.exists():
                return
            last_poll = moment
            if any(not (path / "rag.done").exists() for paths in outputs.values() for path in paths):
                return
            results = summarize(outputs, RAG_TASKS)
            if any(v["requests"] != counts[task] for task, arms in results.items() for v in arms.values()):
                return
            with experiment_report(rag_report, "qwen38_longbench_rag") as milestone:
                milestone.update(metrics=results, dataset=report["dataset"], checkpoints=report["checkpoints"])

        execute(jobs, args.run, poll=finish_rag)
        last_poll = 0.0
        finish_rag()
        for name in jobs:
            wait_for_report(args.run / "reports" / f"{name}.json")
        report["metrics"] = summarize(outputs, templates)
        for task, count in counts.items():
            if any(v["requests"] != count for v in report["metrics"][task].values()):
                raise ValueError(f"Incomplete official test split for {task}")
        report["macro_score"] = {
            arm: {
                "all_tasks": mean(report["metrics"][task][arm]["score"] for task in templates),
                "rag_tasks": mean(report["metrics"][task][arm]["score"] for task in RAG_TASKS),
            }
            for arm in ARMS
        }
        report["sample_outputs"] = {arm: list(map(str, paths)) for arm, paths in outputs.items()}


if __name__ == "__main__":
    main()
