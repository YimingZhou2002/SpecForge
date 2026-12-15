"""Run a full hybrid-Qwen LongSpec comparison after the inputs are ready."""

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from .qwen4_import import import_checkpoint
from .qwen4_train import DEFAULT_ARMS as ARMS
from .qwen4_train import SEED, log
from .report import experiment_report

PACKAGE = "examples.benchmarks.dflash_longspec"
PAIR = ("0,1", "2,3", "4,5", "6,7")
STEPS = 2048
BATCH = 8


def wait_for_report(path):
    while not path.is_file():
        time.sleep(10)
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["exit_status"]:
        raise RuntimeError(f"Dependency failed at {path}: {report.get('error')}")
    return report["results"]


def execute(jobs, run, *, poll=None):
    processes = {}
    try:
        for name, (devices, module, arguments) in jobs.items():
            with (run / "logs" / f"{name}.log").open("w", encoding="utf-8") as stream:
                processes[name] = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        f"{PACKAGE}.{module}",
                        *map(str, arguments),
                    ],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env={
                        **os.environ,
                        "CUDA_VISIBLE_DEVICES": devices,
                        "OMP_NUM_THREADS": "2",
                    },
                )
        while True:
            statuses = {name: process.poll() for name, process in processes.items()}
            failed = {
                name: status
                for name, status in statuses.items()
                if status not in (None, 0)
            }
            if failed:
                raise RuntimeError(
                    f"Workers exited with errors: {failed}. See {run / 'logs'}"
                )
            if poll:
                poll()
            if all(status == 0 for status in statuses.values()):
                break
            time.sleep(0.25 if poll else 2)
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
        for process in processes.values():
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def schedule(run):
    def plan():
        order = list(range(8192))
        for epoch in range(2):
            random.Random(SEED + epoch).shuffle(order)
            for start in range(0, len(order), 256 * BATCH):
                for index in order[start : start + 256 * BATCH]:
                    yield {"epoch": epoch, "index": index, "train": True}
                for index in range(60):
                    yield {
                        "epoch": 0,
                        "index": index,
                        "train": False,
                        "end_validation": index == 59,
                    }

    with (run / "data" / "schedule.jsonl").open("w", encoding="utf-8") as stream:
        for sequence, job in enumerate(plan()):
            stream.write(json.dumps({"sequence": sequence, **job}) + "\n")


def train(
    run,
    common,
    draft_devices,
    producer_devices,
    *,
    arms=ARMS,
    match_eager=False,
    start_sequence=0,
):
    with tempfile.TemporaryDirectory(
        prefix="dflash2-longspec-", dir="/dev/shm"
    ) as temporary:
        queue = Path(temporary)
        args = [
            *common,
            "--queue",
            queue,
            "--steps",
            STEPS,
            "--batch",
            BATCH,
            "--start-sequence",
            start_sequence,
        ]
        acknowledgments = {arm: queue / f"{arm}.ack" for arm in arms}
        for path in acknowledgments.values():
            path.write_text(str(start_sequence), encoding="utf-8")
        users = Counter(draft_devices)
        jobs = {}
        for device, arm in zip(draft_devices, arms, strict=True):
            arguments = ["train", *args, "--arm", arm]
            if match_eager:
                arguments.append("--match-eager")
            if users[device] > 1:
                arguments.extend(("--gpu-lock", queue / f"gpu-{device}.lock"))
            jobs[f"train-{arm}"] = (device, "qwen4_train", arguments)
        jobs.update(
            {
                f"capture-{rank}": (
                    gpu,
                    "qwen4_train",
                    [
                        "produce",
                        *args,
                        "--rank",
                        rank,
                        "--producers",
                        len(producer_devices),
                        "--arms",
                        *arms,
                    ],
                )
                for rank, gpu in enumerate(producer_devices)
            }
        )
        retired = start_sequence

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
            optimizer_steps=STEPS,
            effective_batch=BATCH,
            start_sequence=start_sequence,
            queue=str(queue),
            devices={name: job[0] for name, job in jobs.items()},
        )
        execute(jobs, run, poll=evict)
    return {arm: wait_for_report(run / "reports" / f"train-{arm}.json") for arm in arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--target", type=Path, help="Use a local Qwen3.8-27B target")
    parser.add_argument("--devices", nargs="+", help="Physical GPU IDs for Qwen3.8")
    parser.add_argument(
        "--reuse-smoke",
        action="store_true",
        help="Use matching successful smoke reports",
    )
    parser.add_argument(
        "--use-pilot-report",
        action="store_true",
        help="Also test a completed pilot checkpoint",
    )
    args = parser.parse_args()
    run = args.run.resolve()
    qwen38 = args.target is not None
    target = args.target or run / "weights" / "target-modelscope"
    devices = tuple(args.devices or map(str, range(8))) if qwen38 else PAIR
    if args.devices and (
        not qwen38 or len(set(devices)) != len(devices) or len(devices) <= len(ARMS)
    ):
        parser.error(
            "Qwen3.8 needs distinct GPU IDs for all draft arms and at least one producer"
        )
    init = run / "initialization" / "stock"
    common = ["--run", run, "--target", target, "--shards", len(devices)]
    eval_args = ["--target", target, "--manifest", run / "data" / "benchmark.json"]
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)

    with experiment_report(
        run / "reports" / "full.json",
        "qwen38_dflash2_longspec_full" if qwen38 else "qwen4_dflash2_longspec_full",
    ) as report:
        report.update(
            arms=list(ARMS),
            optimizer_steps=STEPS,
            effective_batch=BATCH,
            stage="waiting_for_inputs",
            target=str(target),
        )
        waiting = {
            name: run / "reports" / f"{name}.json"
            for name in ("download-target-mirror", "download-draft-mirror", "data")
        }
        if qwen38:
            waiting.pop("download-target-mirror")
        if args.use_pilot_report:
            waiting["pilot"] = run / "reports" / "pilot.json"
        log(
            "pipeline_queued",
            run=str(run),
            inputs=list(waiting),
            report=str(run / "reports" / "full.json"),
        )
        while waiting:
            for name, path in list(waiting.items()):
                if path.is_file():
                    report[name] = wait_for_report(path)
                    log("input_ready", name=name, report=str(path))
                    del waiting[name]
            if waiting:
                time.sleep(10)
        if qwen38 and not (init.parent / "global" / "model.safetensors").is_file():
            report["stage"] = "import_draft"
            count = import_checkpoint(
                run / "weights" / "draft-modelscope", target, init.parent
            )
            report["imported_tensors"] = count
            log(
                "checkpoint_imported",
                tensors=count,
                stock=str(init),
                full=str(init.parent / "global"),
            )
        if not (init / "model.safetensors").is_file():
            raise FileNotFoundError(init)
        report["stage"] = "greedy_parity"
        smoke_options = [
            *eval_args,
            "--length",
            32768,
            "--limit",
            2,
            "--max-new",
            96,
            "--compare-greedy",
        ]
        smoke_arms = {
            "stock": (init, []),
            "ema_mix": (
                init.parent / "global",
                ["--top-k", 512, "--window", 512, "--alpha", 0.25],
            ),
        }
        if args.use_pilot_report:
            smoke_arms["pilot_ema_mix"] = (Path(report["pilot"]["checkpoint"]), [])

        def smoke(verification):
            directory = run / "smoke" / verification if qwen38 else run / "smoke"

            def completed(arm, checkpoint):
                path = directory / arm / "reports" / "evaluation.json"
                if not args.reuse_smoke or not path.is_file():
                    return False
                previous = json.loads(path.read_text(encoding="utf-8"))
                result = previous["results"]
                return (
                    previous["exit_status"] == 0
                    and result.get("target") == str(target)
                    and result.get("checkpoint") == str(checkpoint)
                    and result.get("verification") == verification
                    and result.get("metrics", {}).get("documents") == 2
                    and result["metrics"].get("target_forwards")
                    == result["metrics"].get("verification_rounds")
                )

            execute(
                {
                    f"smoke-{verification}-{arm}": (
                        gpu,
                        "evaluate",
                        [
                            *smoke_options,
                            "--checkpoint",
                            checkpoint,
                            "--output-dir",
                            directory / arm,
                            "--verification",
                            verification,
                            *options,
                        ],
                    )
                    for (arm, (checkpoint, options)), gpu in zip(
                        smoke_arms.items(), devices[-len(smoke_arms) :], strict=True
                    )
                    if not completed(arm, checkpoint)
                },
                run,
            )
            return {
                arm: wait_for_report(directory / arm / "reports" / "evaluation.json")[
                    "metrics"
                ]
                for arm in smoke_arms
            }

        verification = "block"
        report["smoke"] = smoke(verification)
        if any(
            metrics["greedy_exact_matches"] != 2 for metrics in report["smoke"].values()
        ):
            if not qwen38:
                raise RuntimeError(
                    "Qwen4 block verification diverged from greedy during the 32K smoke check"
                )
            log(
                "greedy_parity_difference",
                verification=verification,
                metrics=report["smoke"],
            )
        if any(
            metrics.get("target_forwards") != metrics["verification_rounds"]
            for metrics in report["smoke"].values()
        ):
            raise RuntimeError("Expected one target forward per verification block")
        report["verification"] = verification
        report["stage"] = "regeneration"
        log("regeneration_started", train=8192, validation=60, devices=devices)
        execute(
            {
                f"regen-{i}": (
                    pair,
                    "qwen4_train",
                    ["regenerate", *common, "--rank", i, "--batch", 2],
                )
                for i, pair in enumerate(devices)
            },
            run,
        )
        schedule(run)
        report["stage"] = "training"
        draft_devices = (
            devices[: len(ARMS)] if qwen38 else tuple(map(str, range(len(ARMS))))
        )
        producer_devices = devices[len(ARMS) :] if qwen38 else devices[-1:]
        models = train(run, common, draft_devices, producer_devices)
        report["training"] = models
        report["stage"] = "evaluation"
        evaluations = {}
        for arm, model in models.items():
            for length in (16384, 32768):
                name = f"eval-{arm}-{length}"
                destination = run / "results" / name
                arguments = [
                    *eval_args,
                    "--checkpoint",
                    model["checkpoint"],
                    "--output-dir",
                    destination,
                    "--length",
                    length,
                    "--max-new",
                    2048,
                    "--verification",
                    verification,
                ]
                evaluations[name] = (
                    "evaluate",
                    arguments,
                    destination / "reports" / "evaluation.json",
                )
        log(
            "evaluation_started",
            jobs=len(evaluations),
            documents_per_job=150,
            devices=devices,
        )
        names = list(evaluations)
        report["evaluations"] = {}
        for start in range(0, len(names), len(devices)):
            group = names[start : start + len(devices)]
            execute(
                {
                    name: (pair, *evaluations[name][:2])
                    for name, pair in zip(group, devices)
                },
                run,
            )
            for name in group:
                path = evaluations[name][2]
                report["evaluations"][name] = wait_for_report(path) | {
                    "report": str(path)
                }
        report["stage"] = "complete"


def interrupted(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    main()
