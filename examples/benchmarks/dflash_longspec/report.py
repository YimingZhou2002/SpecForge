"""Write a completion record alongside a standalone experiment's results."""

import json
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def experiment_report(path: Path, stage: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    status, error = 0, None
    try:
        yield results
    except BaseException as exc:
        status, error = 1, f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report = {
            "event": "experiment_finished",
            "stage": stage,
            "status": "failed" if status else "completed",
            "exit_status": status,
            "results": results,
        }
        if error is not None:
            report["error"] = error
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        print(json.dumps({**report, "report": str(path)}), flush=True)
