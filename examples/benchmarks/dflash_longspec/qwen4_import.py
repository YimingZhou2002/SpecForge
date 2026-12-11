"""Import published DFlash2 weights without changing tensors."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from scripts.legacy_checkpoint.reader import read_legacy
from specforge.checkpoint.draft_dir import write_artifact
from specforge.checkpoint.resolve import read_target_config
from specforge.checkpoint.tensors import TensorStore
from specforge.modeling import build_draft_model
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig


def strip_metadata(payload, expected):
    for name, value in expected.items():
        if name in payload and payload.pop(name) != value:
            raise ValueError(f"Unsupported Qwen4 DFlash2 serving field {name}")


def import_checkpoint(source, target, output):
    payload = json.loads((source / "config.json").read_text(encoding="utf-8"))
    artifact = payload.pop("specforge_artifact", {"format": "sglang"})
    if artifact["format"] != "sglang" or payload["architectures"] != [
        "DFlash2DraftModel"
    ]:
        raise ValueError("Expected a supported published DFlash2 artifact")
    strip_metadata(
        payload,
        {
            "has_embed_tokens": False,
            "use_gemma_norm": False,
            "rope_is_neox_style": True,
            "is_neox_style": True,
            "attention_sink_bias": False,
        },
    )
    strip_metadata(
        payload["dflash_config"],
        {
            "mask_token": "<|MASK|>",
            "attention_sink_bias": False,
            "attention_value_scale": None,
            "num_target_layers": None,
        },
    )
    for name in ("rope_parameters", "rope_scaling"):
        if name in payload:
            strip_metadata(payload[name], {"use_fope": False})
    target_config = read_target_config(target)
    if target_config["model_type"] not in {"qwen4_moe_text", "qwen3_5_text"}:
        raise ValueError("Expected a Qwen3.8 or Qwen4 target configuration")
    target_depth = payload.get("num_target_layers")
    if target_depth is None:
        payload.pop("num_target_layers", None)
    elif target_depth != target_config["num_hidden_layers"]:
        raise ValueError("The pretrained draft expects a different target depth")
    stock, refs = read_legacy(payload, TensorStore(source), target_config)
    global_context = replace(
        stock,
        attention_configs={
            name: replace(attention, sliding_window=None)
            for name, attention in stock.attention_configs.items()
        },
    )
    preview = build_draft_model(stock, device="meta", dtype=torch.bfloat16)
    weights = {name: ref.read() for name, ref in refs.items()}
    preview.load_state_dict(weights, strict=True, assign=True)
    for name, config in (("stock", stock), ("global", global_context)):
        write_artifact(output / name, SpecForgeDraftConfig(config).to_dict(), weights)
    return len(weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    print(
        f"Imported {import_checkpoint(args.source, args.target, args.output)} trained tensors"
    )


if __name__ == "__main__":
    main()
