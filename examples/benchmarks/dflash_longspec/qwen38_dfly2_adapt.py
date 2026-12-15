"""Fit two small adapters for the frozen DFly2 correction head and replay them."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

from specforge.modeling.draft.hf_config import SpecForgeDraftConfig
from specforge.modeling.draft.layers.attention.backends.dense import EagerAttentionBackend

from .data import load_longspec_requests, sha256
from .decode import propose
from .evaluate import load_draft
from .qwen38_context_replay import PAIRS, prepare_entries, replay, sample_docs
from .qwen38_dfly2_head import DONOR_REVISION, DONOR_SHA256, FrozenDFly2Head, metrics
from .qwen4 import load_target
from .qwen4_full import execute, log, wait_for_report
from .report import experiment_report


POLICIES = {"swa2048": "W", "ema1024_window1024": "E"}
DOMAINS = {"arxiv", "book", "code"}
LENGTH, CONTINUATION, BLOCK = 32768, 64, 8
SEED, RANK, LR = 20261214, 8, 0.001


class HeadAdapter(nn.Module):
    def __init__(self, width, hidden_size, device):
        super().__init__()
        self.history = self.low_rank(width, device)
        self.output = self.low_rank(hidden_size, device)
        self.gain = nn.Parameter(torch.tensor(0.1, device=device))

    @staticmethod
    def low_rank(width, device):
        down = nn.Linear(width, RANK, bias=False, device=device)
        up = nn.Linear(RANK, width, bias=False, device=device)
        nn.init.zeros_(up.weight)
        return nn.Sequential(down, up)

    def adapt_history(self, history):
        return history + self.history(history)

    def correct(self, hidden, delta):
        delta = delta.float()
        return (hidden.float() + self.gain * delta + self.output(delta)).to(hidden.dtype)


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def training_documents(data, count):
    responses = {
        row["index"]: row["response_ids"][:CONTINUATION]
        for path in sorted(data.glob("train_responses_*.jsonl")) for row in jsonl(path)
        if len(row["response_ids"]) >= CONTINUATION
    }
    excluded = {
        int(row["source_id"].rsplit(":", 1)[-1])
        for split in ("dev", "test") for row in jsonl(data / f"benchmark_{split}.jsonl")
    }
    counts, documents, seen = Counter(), [], set()
    for row in jsonl(data / "train.jsonl"):
        domain, document = row["domain"], row["document"]
        if (
            domain not in DOMAINS or counts[domain] >= count or len(row["prompt_ids"]) != LENGTH
            or row["index"] not in responses or document in seen or row["offset"] in excluded
        ):
            continue
        counts[domain] += 1
        seen.add(document)
        documents.append(dict(row, response_ids=responses[row["index"]]))
        if len(documents) == count * len(DOMAINS):
            random.Random(SEED).shuffle(documents)
            return documents
    raise ValueError(f"Insufficient 32K training documents: {counts}")


class PilotHead(FrozenDFly2Head):
    def __init__(self, draft, donor, training):
        super().__init__(draft, donor)
        torch.manual_seed(SEED)
        initial = HeadAdapter(self.width, self.hidden_size, self.device)
        self.adapters = {name: deepcopy(initial) for name in POLICIES}
        self.settings = ()
        if training:
            self.optimizers = {
                name: torch.optim.AdamW(adapter.parameters(), lr=LR)
                for name, adapter in self.adapters.items()
            }
            self.losses = {name: [] for name in POLICIES}
        else:
            self.settings = (
                "dflash2_selector", "unary_argmax",
                *(f"{state}_{name}" for state in ("zero_shot", "trained") for name in POLICIES),
            )

    def paths(self, cache, position_sets, scores, queries, anchor, embedded, previous):
        entries = prepare_entries(cache, ("W",) * 5, position_sets, scores, queries, 0)
        hidden = self.draft.backbone(embedded, entries)
        previous = anchor.new_tensor([previous])
        training = hasattr(self, "optimizers")
        predictions = {}
        if not training:
            predictions["dflash2_selector"] = propose(self.draft, hidden[:, 1:], anchor).flatten()
            predictions["unary_argmax"] = self.draft.compute_logits(hidden[:, 1:]).argmax(-1).flatten()
        for name, mode in POLICIES.items():
            positions = position_sets[mode]
            past = self.history.index_select(0, positions)
            kwargs = dict(history=past, positions=positions, window=mode == "W")
            args = (hidden[0], anchor, previous, queries, 0.1)
            adapter = self.adapters[name]
            if training:
                offset = cache.length - LENGTH
                gold = self.response[offset:offset + BLOCK]
                optimizer = self.optimizers[name]
                optimizer.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    logits = self.sequence(*args, **kwargs, adapter=adapter, teacher=gold)
                    loss = F.cross_entropy(logits, gold[1:])
                    loss.backward()
                nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                self.losses[name].append(loss.item())
            else:
                predictions[f"zero_shot_{name}"] = self.sequence(*args, **kwargs)
                predictions[f"trained_{name}"] = self.sequence(*args, **kwargs, adapter=adapter)
        return predictions


def train(args, report, target, draft, backend, head):
    docs = training_documents(args.source / "data", args.train_per_domain)
    report.update(
        dataset="sail/longspec-data train, local 32K corpus split with Qwen3.8-27B continuations",
        documents=[{k: row[k] for k in ("index", "id", "domain", "offset")} for row in docs],
        parameters_per_arm=sum(p.numel() for p in next(iter(head.adapters.values())).parameters()),
        learning_rate=LR,
        loss="teacher-forced full-vocabulary CE, seven draft slots",
    )
    with torch.no_grad():
        for i, doc in enumerate(docs):
            head.response = torch.tensor(doc["response_ids"], device=head.device)
            replay(target, draft, backend, doc["prompt_ids"], continuation=CONTINUATION, stride=BLOCK,
                   head=head, reference=doc["response_ids"])
            log("adapter_document_completed", completed=i + 1, total=len(docs), domain=doc["domain"],
                step=len(next(iter(head.losses.values()))),
                loss={name: sum(values[-8:]) / 8 for name, values in head.losses.items()})
    report["losses"] = head.losses
    report["checkpoints"] = {}
    for name, adapter in head.adapters.items():
        path = args.run / f"{name}.pt"
        torch.save(adapter.state_dict(), path)
        report["checkpoints"][name] = str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--train-per-domain", type=int, default=4)
    parser.add_argument("--test-per-domain", type=int, default=4)
    parser.add_argument("--worker")
    args = parser.parse_args()
    stage = args.worker or "full"
    with experiment_report(args.run / "reports" / f"{stage}.json", "qwen38_dfly2_adapt") as report:
        checkpoint = args.source / "initialization" / "global"
        donor = args.run / "donor"
        report.update(checkpoint=str(checkpoint), target=str(args.target), donor_revision=DONOR_REVISION,
                      prompt_tokens=LENGTH, continuation_tokens=CONTINUATION, stride=BLOCK,
                      backbone_context="SWA 2048 for all arms", head_context=list(POLICIES))
        if args.worker is None:
            if sha256(donor / "correction.safetensors") != DONOR_SHA256:
                raise ValueError("Unexpected donor tensor checksum")
            arguments = [
                args.run, "--source", args.source, "--target", args.target,
                "--train-per-domain", args.train_per_domain, "--test-per-domain", args.test_per_domain,
            ]
            execute({"train": (PAIRS[0], "qwen38_dfly2_adapt", [*arguments, "--worker", "train"])}, args.run)
            training_path = args.run / "reports" / "train.json"
            report.update(training_report=str(training_path), training=wait_for_report(training_path))
            jobs = {
                f"eval-{i}": (pair, "qwen38_dfly2_adapt", [*arguments, "--worker", f"eval-{i}"])
                for i, pair in enumerate(PAIRS)
            }
            execute(jobs, args.run)
            paths = [args.run / "reports" / f"{name}.json" for name in jobs]
            shards = [wait_for_report(path) for path in paths]
            records = [row for shard in shards for row in shard["records"]]
            report.update(evaluation_reports=list(map(str, paths)), dataset=shards[0]["dataset"],
                          records=records, metrics=metrics(records))
            return
        layers = SpecForgeDraftConfig.from_json_file(
            checkpoint / "config.json"
        ).draft.spec_config.target_features.target_layer_ids
        target = load_target(args.target, layers, capture_ema=True, max_gpu_weight_gib=32)
        backend = EagerAttentionBackend()
        draft = load_draft(checkpoint, target, backend).requires_grad_(False)
        head = PilotHead(draft, donor, training=stage == "train")
        if stage == "train":
            train(args, report, target, draft, backend, head)
            return
        for name, adapter in head.adapters.items():
            adapter.load_state_dict(torch.load(args.run / f"{name}.pt", weights_only=True))
        rows, protocol = load_longspec_requests(args.source / "data" / "benchmark.json", "test", LENGTH)
        docs = sample_docs(rows, args.test_per_domain)
        shard = int(stage.removeprefix("eval-"))
        report.update(dataset=protocol, records=[])
        with torch.inference_mode():
            for doc in docs[shard::len(PAIRS)]:
                values = replay(target, draft, backend, doc["ids"], continuation=CONTINUATION,
                                stride=BLOCK, head=head)
                report["records"].append(dict(source_id=doc["source_id"], domain=doc["domain"],
                                              acceptance=values))
                log("adapter_replay_completed", source_id=doc["source_id"], domain=doc["domain"],
                    anchors=len(values["dflash2_selector"]), shard=shard)


if __name__ == "__main__":
    main()
