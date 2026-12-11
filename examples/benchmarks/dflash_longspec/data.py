"""Load the frozen tokenized LongSpec requests used for DFlash comparisons."""

import hashlib
import json
from collections import Counter


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_frozen_requests(manifest_path, length, max_new):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = manifest["test"]
    path = manifest_path.parent / spec["path"]
    if length != manifest["length"] or sha256(path) != spec["sha256"]:
        raise ValueError("Workload length or prompt checksum differs from its manifest")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    sizes = [len(row["ids"]) for row in rows]
    if (
        len(rows) != spec["requests"]
        or len({row["source_id"] for row in rows}) != len(rows)
        or not sizes
        or min(sizes) < 1
        or max(sizes) > manifest["max_input_tokens"]
        or max(sizes) + max_new > manifest["total_context_budget"]
    ):
        raise ValueError("Frozen workload contains invalid requests or exceeds its token budget")
    return rows, {
        "dataset": manifest["repository"],
        "revision": manifest["revision"],
        "split": "test",
        "prompt_tokens_range": [min(sizes), max(sizes)],
        "total_context_budget": manifest["total_context_budget"],
        "manifest_sha256": sha256(manifest_path),
        "prompts_sha256": spec["sha256"],
    }


def load_longspec_requests(manifest_path, split, length):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = manifest["splits"][split]
    path = manifest_path.parent / spec["path"]
    if length not in manifest["lengths"] or sha256(path) != spec["sha256"]:
        raise ValueError("LongSpec length or prompt checksum differs from the manifest")
    selected = []
    ids = set()
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            size = len(row["ids"])
            key = (row["source_id"], size)
            if key in ids or size not in manifest["lengths"]:
                raise ValueError(f"duplicate or invalid LongSpec request: {key}")
            ids.add(key)
            if size == length:
                selected.append(row)
    counts = Counter(row["domain"] for row in selected)
    expected = dict.fromkeys(("book", "arxiv", "code"), spec["documents_per_domain"])
    if counts != expected or len(ids) != spec["requests"]:
        raise ValueError(
            "LongSpec cohort is missing requests or has an uneven domain balance"
        )
    return selected, {
        "dataset": manifest["repository"],
        "revision": manifest["revision"],
        "split": split,
        "prompt_tokens": length,
        "manifest_sha256": sha256(manifest_path),
        "prompts_sha256": spec["sha256"],
    }
