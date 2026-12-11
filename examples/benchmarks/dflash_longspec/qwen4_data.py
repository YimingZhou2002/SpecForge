"""Retokenize the frozen LongSpec document cohorts for the selected target."""

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from transformers import AutoTokenizer

from .data import sha256
from .report import experiment_report

LENGTHS = (16384, 32768)
CONTINUE = "Continue the following document with a coherent next passage. Output only the continuation.\n\n"
SUMMARIZE = "Write a concise summary of the following text.\n\n"


def wrappers(tokenizer, instruction):
    marker = "LONGSPEC_DOCUMENT_PLACEHOLDER"

    marked = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction + marker}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=False,
    )
    # Preserve exactly the wrapper from native text formatting, including
    # whitespace that may merge into the marker's first token.
    raw = tokenizer.decode(marked, skip_special_tokens=False)
    before, after = raw.split(marker)
    return tuple(
        tokenizer.encode(part, add_special_tokens=False) for part in (before, after)
    )


def read_source(base, repo, revision, name, offset):
    url = f"{base}/datasets/{repo}/resolve/{revision}/{name}"
    for width in (1 << 19, 1 << 21, 1 << 23, 1 << 25):
        end = offset + width - 1
        request = Request(
            f"{url}?slice={offset}-{end}", headers={"Range": f"bytes={offset}-{end}"}
        )
        for attempt in range(4):
            try:
                with urlopen(request, timeout=30) as stream:
                    if stream.status != 206 or not stream.headers[
                        "Content-Range"
                    ].startswith(f"bytes {offset}-"):
                        raise ValueError(f"Invalid LongSpec byte range at {offset}")
                    line = stream.readline()
                break
            except (URLError, TimeoutError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        if line.endswith(b"\n") or len(line) < width:
            return json.loads(line)
    raise ValueError(
        f"LongSpec document at {offset} exceeds the supported source row size"
    )


def json_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_rows(path, rows):
    counts = Counter()
    temporary = path.with_suffix(".part")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            counts[len(row.get("ids", row.get("prompt_ids")))] += 1
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    temporary.replace(path)
    return counts


def body_text(raw, sft):
    if sft:
        return (
            raw.get("prefix")
            or raw.get("report")
            or raw.get("document")
            or raw.get("transcript")
        )
    return "\n".join(raw["article"]) if raw["source"] == "arxiv" else raw.get("text")


def nearby_rows(base, repo, revision, name, offset):
    # Skip the partial line at the beginning of the range.
    start = max(0, offset - (8 << 20))
    end = start + (32 << 20) - 1
    url = f"{base}/datasets/{repo}/resolve/{revision}/{name}?slice={start}-{end}"
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=60) as stream:
        if stream.status != 206 or not stream.headers["Content-Range"].startswith(
            f"bytes {start}-"
        ):
            raise ValueError(f"Invalid replacement range at {start}")
        cursor = start + len(stream.readline()) if start else 0
        for line in stream:
            if not line.endswith(b"\n"):
                break
            yield cursor, json.loads(line)
            cursor += len(line)


def retokenize(args, report):
    old = AutoTokenizer.from_pretrained(args.old_target)
    new = AutoTokenizer.from_pretrained(args.target, trust_remote_code=True)

    def encode_body(body):
        if new.is_fast:
            return new.encode(
                body, add_special_tokens=False, split_special_tokens=True, verbose=False
            )
        return new.encode(body, allow_special_tokens=False)

    # The legacy prompt wrapper split the rendered string before BPE.
    marker = "LONGSPEC_TRAIN_TEXT_PLACEHOLDER"
    old_wrap = {}
    for instruction in (CONTINUE, SUMMARIZE):
        rendered = old.apply_chat_template(
            [{"role": "user", "content": instruction + marker}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        old_wrap[instruction] = [
            old.encode(piece, add_special_tokens=False)
            for piece in rendered.split(marker)
        ]
    new_wrap = {instruction: wrappers(new, instruction) for instruction in old_wrap}
    manifest = json.loads(args.benchmark.read_text(encoding="utf-8"))
    repo, revision = manifest["repository"], manifest["revision"]
    prompt_files = {"train": args.train, "val": args.val}
    provenance = {
        split: json.loads(
            (args.benchmark.parent / spec["provenance"]).read_text(encoding="utf-8")
        )
        for split, spec in manifest["splits"].items()
    }
    used = {
        row["document"] for source in prompt_files.values() for row in json_rows(source)
    }
    used.update(
        doc["sha256"] for meta in provenance.values() for doc in meta["documents"]
    )
    report["replacements"] = []

    def replacement(
        old_doc, *, split, domain, offset, length, sft=False, summary=False
    ):
        head, tail = new_wrap[SUMMARIZE if summary else CONTINUE]
        size = length - len(head) - len(tail)
        name = "long_sft_data.jsonl" if sft else manifest["filename"]
        for start, raw in nearby_rows(args.endpoint, repo, revision, name, offset):
            if raw.get("source") != domain or (
                sft and ("prefix" not in raw) != summary
            ):
                continue
            body = body_text(raw, sft)
            if not body or len(body) < size:
                continue
            digest = hashlib.sha256(body.encode()).hexdigest()
            if digest in used:
                continue
            ids = encode_body(body)
            if len(ids) < size + (128 if not sft else 0):
                continue
            used.add(digest)
            report["replacements"].append(
                {
                    "split": split,
                    "domain": domain,
                    "length": length,
                    "removed": old_doc,
                    "added": digest,
                    "offset": start,
                }
            )
            return (
                head + (ids[-size:] if sft and not summary else ids[:size]) + tail,
                digest,
                start,
            )
        raise ValueError(
            f"No eligible LongSpec {domain} replacement near byte {offset}"
        )

    def convert(ids, length, *, document, offset, cut, sft=False, summary=False):
        instruction = SUMMARIZE if summary else CONTINUE
        old_head, old_tail = old_wrap[instruction]
        if ids[: len(old_head)] != old_head or ids[-len(old_tail) :] != old_tail:
            raise ValueError(f"Unexpected frozen chat wrapper for {document}")
        head, tail = new_wrap[instruction]
        size = length - len(head) - len(tail)
        preceding = old.decode(
            ids[len(old_head) : -len(old_tail)], clean_up_tokenization_spaces=False
        )
        tokens = encode_body(preceding)
        if len(tokens) < size:
            raw = read_source(
                args.endpoint,
                repo,
                revision,
                "long_sft_data.jsonl" if sft else manifest["filename"],
                offset,
            )
            body = body_text(raw, sft)
            if hashlib.sha256(body.encode()).hexdigest() != document:
                raise ValueError(
                    f"Original LongSpec document checksum differs at byte {offset}"
                )
            if cut is not None:
                original = old.encode(body, add_special_tokens=False, verbose=False)
                prefix = old.decode(original[:cut], clean_up_tokenization_spaces=False)
                tokens = encode_body(prefix)
                if len(tokens) < size:
                    tokens = encode_body(body)[:size]
            else:
                tokens = encode_body(body)
        if len(tokens) < size:
            return None
        return head + (tokens[:size] if summary else tokens[-size:]) + tail

    def train_row(row):
        ids = row["prompt_ids"]
        sft = row["id"].startswith("longspec_sft:")
        summary = sft and tuple(ids[: len(old_wrap[SUMMARIZE][0])]) == tuple(
            old_wrap[SUMMARIZE][0]
        )
        return (
            row,
            sft,
            summary,
            convert(
                ids,
                len(ids),
                document=row["document"],
                offset=row["offset"],
                cut=None if sft else int(row["id"].rsplit(":", 1)[1]),
                sft=sft,
                summary=summary,
            ),
        )

    def finish_train(rows, split):
        for row, sft, summary, ids in rows:
            if ids is None:
                ids, digest, start = replacement(
                    row["document"],
                    split=split,
                    domain=row["domain"],
                    offset=row["offset"],
                    length=len(row["prompt_ids"]),
                    sft=sft,
                    summary=summary,
                )
                row = row | {
                    "document": digest,
                    "offset": start,
                    "id": f"longspec_qwen4:{digest}",
                }
            yield row | {"prompt_ids": ids}

    def test_rows(row):
        doc = documents[row["source_id"]]
        ids = convert(
            row["ids"],
            max(LENGTHS),
            document=doc["sha256"],
            offset=doc["byte_offset"],
            cut=doc["document_cut"],
        )
        return row, doc, ids

    def finish_test(rows, split):
        head, _ = new_wrap[CONTINUE]
        for row, doc, ids in rows:
            if ids is None:
                ids, digest, start = replacement(
                    doc["sha256"],
                    split=split,
                    domain=row["domain"],
                    offset=doc["byte_offset"],
                    length=max(LENGTHS),
                )
                row = row | {"source_id": f"longspec:{row['domain']}:{start}"}
                doc.update(
                    source_id=row["source_id"],
                    sha256=digest,
                    byte_offset=start,
                    document_cut=None,
                )
            for size in LENGTHS:
                yield row | {
                    "ids": head + ids[-(size - len(head)) :],
                    "dataset": f"longspec_{size // 1024}k",
                }

    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for split, source, count in (
            ("train", args.train, 8192),
            ("val", args.val, 60),
        ):
            path = args.output / f"{split}.jsonl"
            rows = list(json_rows(source))
            if len(rows) != count or len({row["document"] for row in rows}) != count:
                raise ValueError(f"Incomplete or duplicate frozen {split} documents")
            counts = write_rows(path, finish_train(pool.map(train_row, rows), split))
            if counts != Counter(len(row["prompt_ids"]) for row in rows):
                raise ValueError(
                    f"Retokenization changed the {split} length distribution"
                )
            report[split] = {
                "path": str(path),
                "lengths": dict(counts),
                "sha256": sha256(path),
            }
        updated = {}
        for split, spec in manifest["splits"].items():
            meta = provenance[split]
            documents = {doc["source_id"]: doc for doc in meta["documents"]}
            source = args.benchmark.parent / spec["path"]
            if sha256(source) != spec["sha256"]:
                raise ValueError(f"Frozen {split} prompts differ from their manifest")
            path = args.output / f"benchmark_{split}.jsonl"
            long_rows = (
                row for row in json_rows(source) if len(row["ids"]) == max(LENGTHS)
            )
            counts = write_rows(
                path, finish_test(pool.map(test_rows, long_rows), split)
            )
            if counts != dict.fromkeys(LENGTHS, len(documents)):
                raise ValueError(f"Incomplete frozen {split} cohort")
            provenance_path = path.with_suffix(".provenance.json")
            provenance_path.write_text(
                json.dumps(meta | {"lengths": LENGTHS}, indent=2) + "\n",
                encoding="utf-8",
            )
            updated[split] = spec | {
                "path": path.name,
                "provenance": provenance_path.name,
                "sha256": sha256(path),
                "requests": sum(counts.values()),
            }
    path = args.output / "benchmark.json"
    path.write_text(
        json.dumps(
            manifest
            | {"lengths": LENGTHS, "splits": updated, "tokenizer": str(args.target)},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    report["benchmark"] = str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "val", "benchmark", "old-target", "target", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    with experiment_report(
        args.output.parent / "reports" / "data.json", "qwen4_longspec_tokenization"
    ) as report:
        retokenize(args, report)


if __name__ == "__main__":
    main()
