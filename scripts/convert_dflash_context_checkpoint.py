#!/usr/bin/env python3
"""Convert a context-trial DFlash .pt into a canonical SpecForge artifact."""

import argparse
import json
from pathlib import Path

import torch
import yaml

from specforge.checkpoint.draft_dir import write_artifact
from specforge.config.draft.codec import parse_draft
from specforge.modeling import build_draft_model


def convert(source, draft_config, output):
    draft = parse_draft(
        yaml.safe_load(draft_config.read_text(encoding="utf-8")), target_config=None
    )
    model = build_draft_model(draft, device="meta")
    payload = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    settings = payload["settings"]
    features = draft.spec_config.target_features
    if (
        tuple(settings["layers"]) != tuple(features.target_layer_ids)
        or settings["mask_id"] != features.mask_token_id
        or settings["block"] != draft.spec_config.protocol.num_draft_tokens
    ):
        raise ValueError(
            "checkpoint layer IDs, mask token or block size differ from the draft config"
        )
    prefixes = {
        "layers": "backbone.layers",
        "norm": "backbone.final_norm",
        "fc": "fusion.fc",
        "hidden_norm": "fusion.hidden_norm",
    }
    weights = {}
    for key, tensor in payload["state"].items():
        prefix, suffix = key.split(".", 1)
        weights[f"{prefixes[prefix]}.{suffix}"] = tensor
    expected = model.state_dict()
    if weights.keys() != expected.keys():
        raise ValueError(
            f"checkpoint keys differ: {sorted(weights.keys() ^ expected.keys())}"
        )
    for key, weight in weights.items():
        if weight.shape != expected[key].shape:
            raise ValueError(f"checkpoint shape differs for {key}")

    def write_recipe(path):
        data = {"settings": settings, "steps": payload["steps"], "source": source.name}
        (path / "dflash_context.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )

    write_artifact(output, model.config.to_dict(), weights, write_code=write_recipe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--draft-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.source, args.draft_config, args.output)


if __name__ == "__main__":
    main()
