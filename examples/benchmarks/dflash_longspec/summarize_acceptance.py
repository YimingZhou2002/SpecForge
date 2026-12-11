"""Compare per-slot acceptance on document-matched DFlash2 evaluations."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


ARMS = (
    "stock_window2048",
    "ema1024_window1024",
    "ema1024_window1024_mix",
    "ema_chunk64_window1024",
)


def load_samples(directory, *, allow_partial):
    report = directory / "reports" / "evaluation.json"
    if not allow_partial and (
        not report.is_file() or json.loads(report.read_text())["status"] != "completed"
    ):
        raise ValueError(f"Evaluation has not completed: {directory}")
    rows = {}
    with (directory / "samples.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if allow_partial and not line.endswith("\n"):
                break
            sample = json.loads(line)
            key = sample["source_id"]
            if key in rows:
                raise ValueError(f"Duplicate source ID {key} in {directory}")
            rows[key] = sample
    return rows


def slot_counts(row, slots):
    # The final round can straddle EOS or the generation limit.
    accepted = [item["accepted"] for item in row["rounds"][:-1]]
    if any(count < 0 or count > slots for count in accepted):
        raise ValueError(f"Invalid acceptance count in {row['source_id']}")
    frequencies = np.bincount(np.asarray(accepted, dtype=np.int64), minlength=slots + 1)
    return frequencies[::-1].cumsum()[::-1]


def rates(counts):
    return {
        "rounds": int(counts[0]),
        "prefix_probability": (counts[1:] / counts[0]).tolist(),
        "conditional_probability": [
            float(accepted / reached) if reached else None
            for accepted, reached in zip(counts[1:], counts[:-1], strict=True)
        ],
        "mean_accepted_proposals": float(counts[1:].sum() / counts[0]),
    }


def compare(cohorts, *, slots, bootstrap):
    ids = sorted(set.intersection(*(set(rows) for rows in cohorts.values())))
    if not ids:
        raise ValueError("The evaluations share no documents")
    baseline = cohorts[ARMS[0]]
    domains = np.asarray([baseline[key]["domain"] for key in ids])
    for key in ids:
        if any(
            (rows[key]["domain"], rows[key]["generated_sha256"])
            != (baseline[key]["domain"], baseline[key]["generated_sha256"])
            for rows in cohorts.values()
        ):
            raise ValueError(f"Outputs or domains differ across arms for {key}")
    counts = {
        arm: np.stack([slot_counts(rows[key], slots) for key in ids])
        for arm, rows in cohorts.items()
    }
    if any(matrix[:, 0].sum() == 0 for matrix in counts.values()):
        raise ValueError("No nonterminal verification rounds")
    report = {
        "documents": len(ids), "domains": dict(Counter(domains)),
        "verified_output_matches": len(ids), "drop_terminal_round": True,
        "proposal_slots": slots, "arms": {},
    }
    # Draw identical documents within each domain for every arm.
    rng = np.random.default_rng(20261211)
    indices = np.concatenate([
        rng.choice(group, size=(bootstrap, len(group)), replace=True)
        for domain in sorted(set(domains))
        for group in [np.flatnonzero(domains == domain)]
    ], axis=1)
    bootstrap_counts = {
        arm: matrix[indices].sum(axis=1) for arm, matrix in counts.items()
    }
    stock = bootstrap_counts[ARMS[0]]
    for arm, matrix in counts.items():
        data = rates(matrix.sum(axis=0))
        data["by_domain"] = {
            domain: rates(matrix[domains == domain].sum(axis=0))
            for domain in sorted(set(domains))
            if matrix[domains == domain, 0].sum() > 0
        }
        sample = bootstrap_counts[arm]
        valid = (sample[:, 0] > 0) & (stock[:, 0] > 0)
        diff = (
            sample[valid, 1:] / sample[valid, :1]
            - stock[valid, 1:] / stock[valid, :1]
        )
        data["prefix_delta_vs_stock_ci95"] = np.quantile(diff, [0.025, 0.975], axis=0).T.tolist()
        report["arms"][arm] = data
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    cohorts = {
        arm: load_samples(
            args.results / f"eval-{arm}-{args.length}", allow_partial=args.allow_partial
        )
        for arm in ARMS
    }
    result = compare(cohorts, slots=7, bootstrap=4096)
    result["prompt_tokens"] = args.length
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
