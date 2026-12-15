"""Run the three DLite-style agentic workloads with the matched DFlash2 drafts."""

import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import string
import sys
from tempfile import TemporaryDirectory

import torch
from transformers import AutoTokenizer

from specforge.modeling.draft.hf_config import SpecForgeDraftConfig

from . import qwen38_bfcl as bfcl
from .data import sha256
from .decode import decode, prefill_shared_prefix
from .evaluate import load_draft, make_policy
from .qwen4 import load_target
from .qwen4_full import execute, log, wait_for_report
from .qwen38_longbench import ARMS
from .report import experiment_report


SEED = 1215
CONTEXT_CAP = 126976
BENCHMARKS = ("alb", "memagent", "bfcl")
DEVICES = ("0,2", "3,4", "5,6")
BFCL_ROOT = Path("bfcl/berkeley-function-call-leaderboard")
ALB_SHA256 = "5414f8fc051ff0421cc7e8e09380b037ea1c4d6b0c6e8d5f94e87902aeb69d30"


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def tokenize(tokenizer, messages, tools=None):
    text = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return tokenizer.encode(text, add_special_tokens=False, verbose=False)


def alb_messages(messages):
    for message in messages:
        for call in message.get("tool_calls") or ():
            function = call.get("function", call)
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    pass
                function["arguments"] = arguments if isinstance(arguments, dict) else {"raw_arguments": arguments}
    return messages


def prepare_alb(sources, encoder):
    from eval.common.mapping import infer_context_from_path
    from eval.common.question_logic import build_prompt

    rng = random.Random(SEED)
    groups = []
    for path in sorted((sources / "benchmark").glob("*/64k/*/*.jsonl")):
        _, knowledge, _, history = infer_context_from_path(path)
        items = jsonl(path)
        rng.shuffle(items)
        groups.append((path.relative_to(sources).as_posix(), knowledge, history, iter(items)))
    if len(groups) != 32:
        raise ValueError(f"Expected 32 AgentLongBench 64K setting/type groups, found {len(groups)}")
    rng.shuffle(groups)
    selected = []
    while len(selected) < 50:
        remaining = []
        for path, knowledge, history, items in groups:
            for item in items:
                kind = item["question_type"]
                ids = encoder(alb_messages(build_prompt(kind, item, history, knowledge)))
                if 32000 < len(ids) <= 85000:
                    selected.append({
                        "id": f"{path}:{item['id']}", "sample_id": item["id"],
                        "file": path, "group": kind, "ids": ids,
                    })
                    remaining.append((path, knowledge, history, items))
                    break
            if len(selected) == 50:
                return selected
        if not remaining:
            raise ValueError("Insufficient AgentLongBench 64K prompts")
        groups = remaining


def group_prefix(cases):
    first = min((c["ids"] for c in cases), key=len)
    overlap = next(
        (n for n, value in enumerate(first) if any(row["ids"][n] != value for row in cases)),
        len(first),
    )
    return first[:min(len(first) - 128, overlap) // 512 * 512]


def prepare_mem(sources, encoder):
    import pyarrow.parquet as pq
    from utils.templates import get_template

    rng = random.Random(SEED)
    groups = []
    specifications = {
        "Conflict_Resolution": (
            lambda source: source in {"factconsolidation_mh_64k", "factconsolidation_sh_64k"},
            "FactConsolidation", 100,
        ),
        "Accurate_Retrieval": (lambda source: source == "eventqa_65536", "EventQA", 50),
        "Long_Range_Understanding": (lambda source: source == "detective_qa", "DetectiveQA", 30),
    }
    for split, (match, group, quota) in specifications.items():
        data = pq.read_table(sources / "mem_data" / f"{split}.parquet")
        selected = 0
        buckets = []
        for index, row in enumerate(data.to_pylist()):
            meta = row["metadata"]
            source = meta["source"]
            if not match(source):
                continue
            agent = "Long_context_agent"
            template = get_template(source, "query", agent)
            history = [
                {"role": "system", "content": get_template(source, "system", agent)},
                {"role": "user", "content": get_template(source, "memorize", agent).format(
                    context=row["context"], time_stamp=""
                )},
            ]
            candidates = []
            order = list(range(len(row["questions"])))
            rng.shuffle(order)
            for i in order:
                question = row["questions"][i]
                answers = row["answers"][i]
                if group == "DetectiveQA":
                    question = re.split(r"\n\s*A\. ", question.rsplit("Now Answer the Question:", 1)[-1])[0].strip()
                    answers = [re.sub(r"^[A-D]\.\s*", "", answer) for answer in answers]
                    query = f"Answer from the book. Give just the answer.\n\nQuestion: {question}"
                else:
                    query = template.format(question=question)
                ids = encoder([*history, {"role": "user", "content": query}])
                if len(ids) <= CONTEXT_CAP:
                    candidates.append({
                        "id": f"{split}:{index}:{meta['qa_pair_ids'][i]}",
                        "group": group, "ids": ids, "answers": answers,
                    })
                elif not candidates:
                    # Each row shares its document. An oversized document
                    # typically leaves no eligible questions.
                    break
            if candidates:
                buckets.append(candidates)
        allocated = [[] for _ in buckets]
        for offset in range(max(map(len, buckets), default=0)):
            for i, bucket in enumerate(buckets):
                if selected < quota and offset < len(bucket):
                    allocated[i].append(bucket[offset])
                    selected += 1
            if selected == quota:
                break
        if selected != quota:
            raise ValueError(f"Insufficient {group} questions fitting the context: {selected}/{quota}")
        for cases in filter(None, allocated):
            prefix = group_prefix(cases)
            for row in cases:
                row["ids"] = row["ids"][len(prefix):]
            groups.append({"group": group, "prefix": prefix, "questions": cases})
    return groups


def prepare_bfcl(sources, encoder):
    data = sources / BFCL_ROOT / "data"
    file = f"{bfcl.CATEGORY}.json"
    answers = {row["id"]: row["ground_truth"] for row in jsonl(data / "possible_answer" / file)}
    candidates, invalid = [], []
    for case in jsonl(data / file):
        key = case["id"]
        try:
            length = bfcl.reference_profile(case, answers[key], encoder)
        except (AttributeError, SyntaxError, ValueError) as exc:
            invalid.append({"id": key, "reason": type(exc).__name__})
            continue
        if length <= CONTEXT_CAP:
            candidates.append((length, key))
    rng = random.Random(SEED)
    rng.shuffle(candidates)
    eligible = [item for item in candidates if item[0] > 32768]
    selection = eligible[:41]
    if len(selection) < 41:
        selection.extend(sorted(
            (item for item in candidates if item[0] <= 32768), reverse=True,
        )[:41 - len(selection)])
    if len(selection) != 41:
        raise ValueError("Insufficient BFCL-v3 sessions with valid reference calls")
    return {"sessions": [{"id": k, "gold_max_tokens": n} for n, k in selection], "invalid": invalid,
            "gold_sessions_above_32k": len(eligible)}


def configure_sources(sources):
    sys.path.insert(0, str(sources / BFCL_ROOT))
    sys.path.insert(0, str(sources / "mem"))
    sys.path.insert(0, str(sources / "alb"))


def prepare(run, model, report):
    sources = run / "sources"
    configure_sources(sources)
    if sha256(sources / "alb.tar.gz") != ALB_SHA256:
        raise ValueError("AgentLongBench archive checksum differs")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)

    def encoder(messages, tools=None):
        return tokenize(tokenizer, messages, tools)

    data = run / "data"
    data.mkdir(exist_ok=True)
    protocol = report["data"] = {}
    alb = prepare_alb(sources, encoder)
    write_jsonl(data / "alb.jsonl", alb)
    protocol["alb"] = {
        "count": len(alb), "tokens": [min(len(x["ids"]) for x in alb), max(len(x["ids"]) for x in alb)]
    }
    log("agent_dataset_prepared", benchmark="alb", **protocol["alb"])
    mem = prepare_mem(sources, encoder)
    write_jsonl(data / "memagent.jsonl", mem)
    sizes = [len(g["prefix"]) + len(x["ids"]) for g in mem for x in g["questions"]]
    protocol["memagent"] = {"count": len(sizes), "tokens": [min(sizes), max(sizes)], "documents": len(mem)}
    log("agent_dataset_prepared", benchmark="memagent", **protocol["memagent"])
    cases = prepare_bfcl(sources, encoder)
    (data / "bfcl.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    protocol["bfcl"] = cases
    log("agent_dataset_prepared", benchmark="bfcl", count=len(cases["sessions"]),
        gold_sessions_above_32k=cases["gold_sessions_above_32k"])


def digest(values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def metrics(rows):
    rounds = sum(x["rounds"] for x in rows)
    times = sum(x["decode_seconds"] for x in rows)
    tokens = sum(x["generated_tokens"] for x in rows)
    return {
        "requests": len(rows), "generated_tokens": tokens, "rounds": rounds,
        "target_forwards": sum(x["target_forwards"] for x in rows),
        "mean_advance": 1 + sum(x["accepted"] for x in rows) / rounds if rounds else None,
        "tpot_ms": 1000 * times / (tokens - len(rows)) if tokens > len(rows) else None,
        "prefix_reuse_seconds": sum(x["prefix_reuse_seconds"] for x in rows),
        "mean_cold_prefill_seconds": sum(x["cold_prefill_seconds"] for x in rows) / len(rows) if rows else None,
        "prompt_tokens": [min(x["prompt_tokens"] for x in rows), max(x["prompt_tokens"] for x in rows)]
        if rows else None,
    }


def score_alb(sources, rows):
    from eval.common.mapping import infer_context_from_path
    from eval.common.question_logic import parse_response
    from eval.evaluate import evaluate

    files = defaultdict(list)
    scores = {}
    with TemporaryDirectory() as directory:
        prediction_path = Path(directory) / "predictions.jsonl"
        for row in rows:
            path = sources / row["file"]
            _, _, _, history = infer_context_from_path(path)
            prediction, _ = parse_response(row["group"], history, row["prediction"])
            files[path].append({"id": row["sample_id"], "pred_answer": prediction})
        for path, predictions in files.items():
            write_jsonl(prediction_path, predictions)
            scores[path.relative_to(sources).as_posix()] = evaluate(path, prediction_path)
    return {
        "score": sum(x["score"] * x["matched"] for x in scores.values()) / len(rows),
        "files": scores,
    }


def worker(args, arm, report):
    sources, data = args.run / "sources", args.run / "data"
    configure_sources(sources)
    checkpoint = args.source / "models" / arm / "step-02048"
    settings = read_json(checkpoint / "dflash_context.json")["settings"]
    policy = make_policy(argparse.Namespace(top_k=None, window=None, alpha=None), settings)
    config = SpecForgeDraftConfig.from_json_file(checkpoint / "config.json")
    target = load_target(args.target, config.draft.spec_config.target_features.target_layer_ids,
                         capture_ema=policy is not None, max_gpu_weight_gib=32)
    draft = load_draft(checkpoint, target, "eager" if policy and policy.alpha else "sdpa")
    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    stop = target.generation_config.eos_token_id
    eos = set(stop if isinstance(stop, list) else (stop,))
    path = args.run / "results" / arm
    path.mkdir(parents=True, exist_ok=True)
    report.update(checkpoint=str(checkpoint), verification="block", datasets={})

    def publish(name, values):
        report["datasets"][name] = values
        with experiment_report(args.run / "reports" / f"{arm}-{name}.json", f"agent_{name}") as done:
            done.update(arm=arm, checkpoint=str(checkpoint), **values)

    def generate(ids, *, limit, prefix=None, chunk_size=512, reused_seconds=0.0):
        tokens, times = decode(
            target, draft, torch.tensor([ids], device=target.device),
            eos=eos, limit=limit, policy=policy, verification="block", prefix=prefix,
            chunk_size=chunk_size,
        )
        rounds = times["rounds"]
        if any(r["target_forwards"] != 1 for r in rounds):
            raise RuntimeError("Expected exactly one target forward per verification round")
        prefix_seconds = prefix.seconds if prefix is not None else 0.0
        return {
            "prediction": tokenizer.decode(tokens, skip_special_tokens=True),
            "generated_tokens": len(tokens), "rounds": len(rounds), "target_forwards": len(rounds),
            "prompt_tokens": len(ids), "prompt_digest": digest(ids), "output_digest": digest(tokens),
            "accepted": sum(item["accepted"] for item in rounds),
            "decode_seconds": times["decode_seconds"],
            "prefix_reuse_seconds": reused_seconds,
            "cold_prefill_seconds": prefix_seconds + times["target_prefill_seconds"] + times["signal_prefill_seconds"],
        }

    def evaluate(name, items, evaluate_item):
        outfile = path / f"{name}.jsonl"
        existing = jsonl(outfile) if outfile.is_file() else []
        if [x["id"] for x in existing] != [x["id"] for x in items[:len(existing)]]:
            raise ValueError(f"Progress does not match the frozen order: {outfile}")
        rows = list(existing)
        with outfile.open("a", encoding="utf-8") as stream:
            for item in items[len(existing):]:
                row = evaluate_item(item)
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if len(rows) % 5 == 0 or len(rows) == len(items):
                    log("agent_eval_progress", arm=arm, benchmark=name, done=len(rows), total=len(items))
        return rows

    if "alb" in args.benchmarks:
        items = jsonl(data / "alb.jsonl")
        rows = evaluate("alb", items, lambda x: {
            **{k: x[k] for k in ("id", "sample_id", "file", "group")},
            **generate(x["ids"], limit=256),
        })
        publish("alb", {"metrics": metrics(rows), **score_alb(sources, rows)})
    if "memagent" in args.benchmarks:
        groups = jsonl(data / "memagent.jsonl")
        items = [{"id": x["id"], "data": x, "document": g} for g in groups for x in g["questions"]]
        previous, prefix = None, None

        def mem_item(item):
            nonlocal previous, prefix
            doc, question = item["document"], item["data"]
            if doc is not previous:
                prefix = None
                if doc["prefix"]:
                    prefix = prefill_shared_prefix(
                        target, draft, torch.tensor([doc["prefix"]], device=target.device),
                        chunk_size=256,
                    )
                previous = doc
                reused = 0.0
            else:
                reused = prefix.seconds if prefix is not None else 0.0
            row = generate(doc["prefix"] + question["ids"], limit=128, prefix=prefix,
                           chunk_size=256, reused_seconds=reused)
            return {**row, "id": item["id"], "group": question["group"],
                    "score": float(any(normalize(a) in normalize(row["prediction"]) for a in question["answers"]))}

        rows = evaluate("memagent", items, mem_item)
        prefix = None
        publish("memagent", {
            "metrics": metrics(rows),
            "groups": {name: {"metrics": metrics(group), "score": sum(r["score"] for r in group) / len(group)}
                       for name, group in grouped(rows).items()},
        })
    if "bfcl" in args.benchmarks:
        files = sources / BFCL_ROOT / "data"
        name = f"{bfcl.CATEGORY}.json"
        cases = {x["id"]: x for x in jsonl(files / name)}
        answers = {x["id"]: x["ground_truth"] for x in jsonl(files / "possible_answer" / name)}
        selected = read_json(data / "bfcl.json")["sessions"]

        def bfcl_item(item):
            prefix, prefix_ids = None, []

            def query(ids, *, limit):
                nonlocal prefix, prefix_ids
                width = (len(ids) - 128) // 512 * 512
                if width < 4096:
                    return generate(ids, limit=limit)
                current = ids[:width]
                if len(prefix_ids) > width or current[:len(prefix_ids)] != prefix_ids:
                    prefix = None
                reused = prefix.seconds if prefix is not None else 0.0
                prefix = prefill_shared_prefix(
                    target, draft, torch.tensor([current], device=target.device), previous=prefix,
                )
                prefix_ids = current
                return generate(ids, limit=limit, prefix=prefix, reused_seconds=reused)

            key = item["id"]
            return bfcl.session(
                cases[key], answers[key], query,
                lambda messages, tools: tokenize(tokenizer, messages, tools), context_cap=CONTEXT_CAP,
            )

        rows = evaluate("bfcl", selected, bfcl_item)
        calls = list(itertools.chain.from_iterable(x["calls"] for x in rows))
        publish("bfcl", {
            "sessions": len(rows), "completed": sum(x["completed"] for x in rows),
            "score": sum(x["score"] for x in rows) / len(rows),
            "metrics": metrics(calls), "long_calls": metrics([r for r in calls if r["prompt_tokens"] > 32768]),
            "tool_seconds": sum(x["tool_seconds"] for x in rows),
        })


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    return groups


def compare_arms(run, benchmarks):
    results = {}
    for benchmark in benchmarks:
        cohorts = {}
        for arm in ARMS:
            base = jsonl(run / "results" / arm / f"{benchmark}.jsonl")
            if benchmark == "bfcl":
                cohorts[arm] = {(x["id"], row["turn"], row["step"]): row
                                for x in base for row in x["calls"]}
            else:
                cohorts[arm] = {x["id"]: x for x in base}
        common = set.intersection(*(set(x) for x in cohorts.values()))
        same_prompt = sorted(k for k in common if len({x[k]["prompt_digest"] for x in cohorts.values()}) == 1)
        matched = [k for k in same_prompt if len({x[k]["output_digest"] for x in cohorts.values()}) == 1]
        results[benchmark] = {
            "comparable_calls": len(same_prompt), "exact_outputs": len(matched),
            "exact_metrics": {a: metrics([rows[k] for k in matched]) for a, rows in cohorts.items()},
        }
        if benchmark == "bfcl":
            long = [k for k in matched if cohorts[ARMS[0]][k]["prompt_tokens"] > 32768]
            results[benchmark]["exact_long_metrics"] = {
                a: metrics([rows[k] for k in long]) for a, rows in cohorts.items()
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=BENCHMARKS)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    stage = args.arm or ("prepare" if args.prepare_only else "full")
    with experiment_report(args.run / "reports" / f"{stage}.json", f"qwen38_agent_{stage}") as report:
        report.update(target=str(args.target), benchmarks=args.benchmarks, verification="block",
                      context_cap=CONTEXT_CAP)
        if args.prepare_only:
            prepare(args.run, args.target, report)
        elif args.arm is not None:
            worker(args, args.arm, report)
        else:
            report["cohorts"] = wait_for_report(args.run / "reports" / "prepare.json")["data"]
            jobs = {
                arm: (gpus, "qwen38_agent_eval", [
                    args.run, "--source", args.source, "--target", args.target,
                    "--benchmarks", *args.benchmarks, "--arm", arm,
                ])
                for arm, gpus in zip(ARMS, DEVICES, strict=True)
            }
            execute(jobs, args.run)
            report["arms"] = {arm: wait_for_report(args.run / "reports" / f"{arm}.json") for arm in ARMS}
            report["paired"] = compare_arms(args.run, args.benchmarks)


if __name__ == "__main__":
    main()
