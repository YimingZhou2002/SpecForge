"""Train and block-verify matched Qwen3.8 DFlash2 layer layouts."""

import argparse
import hashlib
import json
import random
import signal
import tempfile
from collections import Counter
from itertools import batched
from pathlib import Path

from .layer_trial import LAYOUTS
from .qwen4_full import execute, interrupted, wait_for_report
from .qwen4_train import SEED, log
from .report import experiment_report


def schedule(path, steps, batch, *, smoke):
    order = list(range(8192))
    random.Random(SEED).shuffle(order)
    if steps * batch > len(order):
        raise ValueError("The pilot uses one pass over the frozen training corpus")
    interval = 256 if smoke else 512
    validation = 1 if smoke else 60
    with path.open("w", encoding="utf-8") as stream:
        sequence = 0
        for samples in batched(order[: steps * batch], interval * batch):
            for index in samples:
                stream.write(
                    json.dumps(
                        dict(sequence=sequence, index=index, epoch=0, train=True)
                    )
                    + "\n"
                )
                sequence += 1
            for index in range(validation):
                stream.write(
                    json.dumps(
                        dict(
                            sequence=sequence,
                            index=index,
                            epoch=0,
                            train=False,
                            end_validation=index == validation - 1,
                        )
                    )
                    + "\n"
                )
                sequence += 1


def train(run, args, arms, devices):
    common = [
        "--run",
        run,
        "--target",
        args.target,
        "--steps",
        args.steps,
        "--batch",
        args.batch,
        "--shards",
        7,
        "--layer-trial",
        "--anchors",
        args.anchors,
    ]
    with tempfile.TemporaryDirectory(
        prefix="dflash2-layer-trial-", dir="/dev/shm"
    ) as temporary:
        queue = Path(temporary)
        common.extend(("--queue", queue))
        acknowledgments = {arm: queue / f"{arm}.ack" for arm in arms}
        for path in acknowledgments.values():
            path.write_text("0", encoding="utf-8")
        jobs = {}
        counts = Counter(devices)
        for arm, gpu in zip(arms, devices, strict=True):
            extra = ["--gpu-lock", queue / f"gpu-{gpu}.lock"] if counts[gpu] > 1 else []
            jobs[f"train-{arm}"] = (
                gpu,
                "qwen4_train",
                ["train", *common, "--arm", arm, *extra],
            )
        for rank, gpu in enumerate(args.producers):
            jobs[f"capture-{rank}"] = (
                gpu,
                "qwen4_train",
                [
                    "produce",
                    *common,
                    "--rank",
                    rank,
                    "--producers",
                    len(args.producers),
                    "--arms",
                    *arms,
                ],
            )
        retired = 0

        def evict():
            nonlocal retired
            consumed = min(
                int(path.read_text(encoding="utf-8"))
                for path in acknowledgments.values()
            )
            while retired < consumed:
                (queue / f"{retired}.pt").unlink()
                retired += 1

        log(
            "training_started",
            steps=args.steps,
            batch=args.batch,
            anchors=args.anchors,
            devices={name: job[0] for name, job in jobs.items()},
        )
        execute(jobs, run, poll=evict)
    return {arm: wait_for_report(run / "reports" / f"train-{arm}.json") for arm in arms}


def paired_metrics(paths):
    runs = {
        arm: {
            row["source_id"]: row
            for row in map(json.loads, path.read_text().splitlines())
        }
        for arm, path in paths.items()
    }
    base = next(iter(runs.values()))
    matches = {}
    for arm, rows in runs.items():
        if rows.keys() != base.keys():
            raise ValueError(f"Different evaluation prompts for {arm}")
        paired = [
            row
            for key, row in rows.items()
            if row["generated_sha256"] == base[key]["generated_sha256"]
        ]
        accept = [r["accepted"] for row in rows.values() for r in row["rounds"]]
        if any(
            r["target_forwards"] != 1 for row in rows.values() for r in row["rounds"]
        ):
            raise ValueError(f"Non-block verifier for {arm}")
        matches[arm] = {
            "matching_documents": len(paired),
            "prefix_acceptance": [
                sum(n >= k for n in accept) / len(accept) for k in range(1, 8)
            ],
            "by_domain": {
                domain: {
                    "documents": sum(row["domain"] == domain for row in rows.values()),
                    "mean_advance": sum(n + 1 for n in domain_accept)
                    / len(domain_accept),
                }
                for domain in sorted({row["domain"] for row in rows.values()})
                if (
                    domain_accept := [
                        r["accepted"]
                        for row in rows.values()
                        if row["domain"] == domain
                        for r in row["rounds"]
                    ]
                )
            },
        }
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--longbench", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--producers", nargs="+", default=("0", "2"))
    parser.add_argument("--trainers", nargs="+", default=("3", "4", "5", "6", "7"))
    parser.add_argument("--arms", nargs="+", choices=LAYOUTS, default=tuple(LAYOUTS))
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--anchors", type=int, default=8)
    parser.add_argument("--documents-per-domain", type=int, default=8)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--qa-per-task", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    if len(set((*args.trainers, *args.producers))) != len(args.trainers) + len(
        args.producers
    ):
        parser.error("Physical trainer and producer GPUs must be distinct")
    if len(set(args.arms)) != len(args.arms):
        parser.error("Each arm must be unique")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    with experiment_report(
        run / "reports" / "full.json", "qwen38_layer_pilot"
    ) as report:
        (run / "logs").mkdir(exist_ok=True)
        data = run / "data"
        data.mkdir()
        (run / "initialization").symlink_to(
            args.source / "initialization", target_is_directory=True
        )
        for path in (args.source / "data").glob("*.json*"):
            if path.is_file() and path.name != "schedule.jsonl":
                (data / path.name).symlink_to(path)
        order = data / "schedule.jsonl"
        schedule(order, args.steps, args.batch, smoke=args.smoke)
        assigned = iter(
            args.trainers[i % (len(args.trainers) - 1)] for i in range(len(args.arms))
        )
        devices = [
            args.trainers[-1] if arm == "full_last" else next(assigned)
            for arm in args.arms
        ]
        report.update(
            target=str(args.target),
            initialization=str((run / "initialization" / "global").resolve()),
            steps=args.steps,
            batch=args.batch,
            anchors=args.anchors,
            documents=args.steps * args.batch,
            schedule_sha256=hashlib.sha256(order.read_bytes()).hexdigest(),
            dataset=str((data / "train.jsonl").resolve()),
            arms={k: LAYOUTS[k] for k in args.arms},
            stage="training",
        )
        report["training"] = train(run, args, args.arms, devices)
        report.update(stage="evaluation", evaluation={}, longbench={})
        evaluation_gpus = [*args.producers, *args.trainers]
        qa_sources = run / "sources"
        qa_sources.symlink_to(args.longbench / "sources", target_is_directory=True)
        paths = {}
        tasks = ("hotpotqa", "2wikimqa", "musique", "lcc")
        for group in batched(args.arms, len(evaluation_gpus)):
            jobs = {}
            for gpu, arm in zip(evaluation_gpus, group):
                output = run / "results" / f"longspec-{arm}"
                paths[arm] = output / "samples.jsonl"
                jobs[f"eval-{arm}"] = (
                    gpu,
                    "evaluate",
                    [
                        "--target",
                        args.target,
                        "--manifest",
                        data / "benchmark.json",
                        "--checkpoint",
                        report["training"][arm]["checkpoint"],
                        "--output-dir",
                        output,
                        "--length",
                        32768,
                        "--documents-per-domain",
                        args.documents_per_domain,
                        "--max-new",
                        args.max_new,
                        "--draft-backend",
                        "sdpa",
                        "--verification",
                        "block",
                    ],
                )
            execute(jobs, run)
            for arm in group:
                path = paths[arm].parent / "reports" / "evaluation.json"
                report["evaluation"][arm] = {
                    **wait_for_report(path),
                    "report": str(path),
                }
        report["paired"] = paired_metrics(paths)
        log(
            "longspec_evaluation_complete",
            metrics={k: v["metrics"] for k, v in report["evaluation"].items()},
        )
        if not args.smoke:
            for group in batched(args.arms, len(evaluation_gpus)):
                jobs = {
                    f"qa-{arm}": (
                        gpu,
                        "qwen38_longbench",
                        [
                            run,
                            "--source",
                            run,
                            "--target",
                            args.target,
                            "--steps",
                            args.steps,
                            "--worker",
                            arm,
                            0,
                            1,
                            "--tasks",
                            *tasks,
                            "--limit-per-task",
                            args.qa_per_task,
                        ],
                    )
                    for gpu, arm in zip(evaluation_gpus, group)
                }
                execute(jobs, run)
                for arm in group:
                    path = run / "reports" / f"{arm}-0.json"
                    report["longbench"][arm] = {
                        **wait_for_report(path),
                        "report": str(path),
                    }
        report["stage"] = "complete"


if __name__ == "__main__":
    main()
