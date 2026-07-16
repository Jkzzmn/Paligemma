"""Checkpoint loader for the educational from-scratch implementation.

Production inference and quantization use :mod:`paligemma.runtime`. This loader
is kept to validate the custom architecture against official safetensors.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from .modeling_gemma import PaliGemmaConfig, PaliGemmaForConditionalGeneration


def load_custom_checkpoint(
    model_path: str | Path,
    device: str = "cpu",
) -> tuple[PaliGemmaForConditionalGeneration, AutoTokenizer]:
    model_path = Path(model_path)
    config_data = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    config = PaliGemmaConfig(**config_data)

    checkpoint_files = sorted(model_path.glob("*.safetensors"))
    if not checkpoint_files:
        raise FileNotFoundError(f"No safetensors found under {model_path}")

    state_dict: dict[str, torch.Tensor] = {}
    for checkpoint_file in checkpoint_files:
        with safe_open(checkpoint_file, framework="pt", device="cpu") as shard:
            state_dict.update({key: shard.get_tensor(key) for key in shard.keys()})

    model = PaliGemmaForConditionalGeneration(config).to(torch.bfloat16)
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(
            "Custom checkpoint mapping: "
            f"missing={len(incompatible.missing_keys)}, "
            f"unexpected={len(incompatible.unexpected_keys)}"
        )
    model.tie_weights()
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="right")
    return model, tokenizer


# Backward-compatible name used by the legacy notebook.
load_hf_model_mps_optimized = load_custom_checkpoint
