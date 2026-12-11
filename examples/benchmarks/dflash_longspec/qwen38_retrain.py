"""Train four Qwen3.8 DFlash2 arms from frozen LongSpec continuations."""

import argparse
import json
import signal
from itertools import batched
from pathlib import Path

from .qwen4_full import (
    BATCH,
    STEPS,
    execute,
    interrupted,
    schedule,
    train,
    wait_for_report,
)
from .qwen4_train import CHUNK_ARM, log
from .report import experiment_report

ARMS = ("stock_window2048", "ema1024_window1024", "ema1024_window1024_mix", CHUNK_ARM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--producers", nargs=4, required=True)
    parser.add_argument("--drafts", nargs=4, required=True)
    parser.add_argument("--resume-step", type=int, default=0)
    parser.add_argument("--allow-optimizer-reset", action="store_true")
    parser.add_argument("--capture-after", type=Path)
    parser.add_argument("--verification", choices=("block", "serial"), default="block")
    args = parser.parse_args()
    producers, drafts = args.producers, args.drafts
    if len(set(producers)) != 4 or set(producers) & set(drafts) or len(set(drafts)) < 3:
        parser.error(
            "Use four distinct producers and three or four other GPUs for the four drafts"
        )
    run, source = args.run.resolve(), args.source.resolve()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    with experiment_report(
        run / "reports" / "full.json", "qwen38_chunk_longspec"
    ) as report:
        report.update(
            stage="inputs",
            arms=ARMS,
            target=str(args.target),
            optimizer_steps=STEPS,
            effective_batch=BATCH,
            producer_gpus=producers,
            draft_gpus=drafts,
            verification=args.verification,
            resume_step=args.resume_step,
        )
        report["dataset"] = wait_for_report(source / "reports" / "data.json")
        report["published_draft"] = wait_for_report(
            source / "reports" / "download-draft-mirror.json"
        )
        shards = len(list((source / "data").glob("train_responses_*.jsonl")))
        if not shards or any(
            not (source / "data" / f"{split}_responses_{rank}.jsonl").is_file()
            for split in ("train", "val")
            for rank in range(shards)
        ):
            raise ValueError("Expected all frozen continuation shards")
        (run / "logs").mkdir(exist_ok=True)
        init = run / "initialization"
        data = run / "data"
        if not args.resume_step:
            init.symlink_to(source / "initialization", target_is_directory=True)
            data.mkdir()
            for f in (source / "data").glob("*.json*"):
                if f.name != "schedule.jsonl" and f.is_file():
                    (data / f.name).symlink_to(f)
            schedule(run)
        elif init.resolve() != (source / "initialization").resolve():
            raise ValueError("The original initialization directory changed")
        start_sequence = 0
        if args.resume_step:
            examples = 0
            with (data / "schedule.jsonl").open() as stream:
                for line in stream:
                    job = json.loads(line)
                    examples += int(job["train"])
                    if (
                        job.get("end_validation")
                        and examples == args.resume_step * BATCH
                    ):
                        start_sequence = job["sequence"] + 1
                        break
            if not start_sequence:
                raise ValueError("Resume only at a completed validation checkpoint")
        report["stage"] = "training"
        common = [
            "--run",
            run,
            "--target",
            args.target,
            "--shards",
            shards,
            "--resume-step",
            args.resume_step,
            "--save-optimizer",
        ]
        if args.allow_optimizer_reset:
            common.append("--allow-optimizer-reset")
        if args.capture_after:
            common.extend(("--capture-after", args.capture_after))
        models = train(
            run,
            common,
            drafts,
            producers,
            arms=ARMS,
            match_eager=True,
            start_sequence=start_sequence,
        )
        report.update(stage="evaluation", training=models, evaluations={})
        devices = list(dict.fromkeys((*drafts, *producers)))
        jobs = [
            (arm, checkpoint, length)
            for arm, checkpoint in models.items()
            for length in (16384, 32768)
        ]
        log(
            "evaluation_started", jobs=len(jobs), documents_per_job=150, devices=devices
        )
        for group in batched(jobs, len(devices)):
            active, paths = {}, {}
            for device, (arm, checkpoint, length) in zip(devices, group):
                name = f"eval-{arm}-{length}"
                destination = run / "results" / name
                paths[name] = destination / "reports" / "evaluation.json"
                active[name] = (
                    device,
                    "evaluate",
                    [
                        "--target",
                        args.target,
                        "--manifest",
                        data / "benchmark.json",
                        "--checkpoint",
                        checkpoint["checkpoint"],
                        "--length",
                        length,
                        "--output-dir",
                        destination,
                        "--verification",
                        args.verification,
                        "--draft-backend",
                        "sdpa" if arm == "stock_window2048" else "eager",
                    ],
                )
            execute(active, run)
            for name, path in paths.items():
                report["evaluations"][name] = wait_for_report(path) | {
                    "report": str(path)
                }
        report["stage"] = "complete"


if __name__ == "__main__":
    main()
