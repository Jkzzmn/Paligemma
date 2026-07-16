"""Activation-weighted module sensitivity profiling for hybrid Metal INT4."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .runtime import DEFAULT_MODEL, QUALITY_MODULES, load_model, prepare_inputs, synchronize


TARGET_PREFIX = "model.language_model.layers."


def _target_linears(model: torch.nn.Module) -> dict[str, torch.nn.Linear]:
    return {
        name: module
        for name, module in model.named_modules()
        if name.startswith(TARGET_PREFIX) and isinstance(module, torch.nn.Linear)
    }


@torch.inference_mode()
def collect_activation_energy(
    model: torch.nn.Module,
    processor: Any,
    cases: list[dict[str, Any]],
    device: str,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """Collect diagonal second moments E[x^2] for each decoder Linear input."""
    modules = _target_linears(model)
    sums = {
        name: torch.zeros(module.in_features, dtype=torch.float32, device=device)
        for name, module in modules.items()
    }
    counts = dict.fromkeys(modules, 0)
    handles = []

    def make_hook(name: str):
        def hook(_module, inputs):
            values = inputs[0].detach().float()
            reduction_dims = tuple(range(values.ndim - 1))
            sums[name].add_(values.square().sum(dim=reduction_dims))
            counts[name] += values.numel() // values.shape[-1]

        return hook

    for name, module in modules.items():
        handles.append(module.register_forward_pre_hook(make_hook(name)))

    try:
        for index, case in enumerate(cases, start=1):
            image = Image.open(case["image"]).convert("RGB")
            inputs = prepare_inputs(processor, image, case["prompt"], model, device)
            model(**inputs, use_cache=False, logits_to_keep=1)
            synchronize(device)
            print(f"Calibration forward {index}/{len(cases)}: {case['id']}")
    finally:
        for handle in handles:
            handle.remove()

    return sums, counts


@torch.inference_mode()
def activation_weighted_quantization_error(
    weight: torch.Tensor,
    activation_sum_squares: torch.Tensor,
    group_size: int,
    bits: int = 4,
    output_chunk_size: int = 256,
) -> float:
    """Approximate E[||(W-Q(W))x||^2] / E[||Wx||^2] with diagonal E[xx^T]."""
    if weight.shape[1] % group_size:
        raise ValueError(f"in_features={weight.shape[1]} is not divisible by group_size={group_size}")

    moment = activation_sum_squares.float().clamp_min(1e-12)
    levels = (1 << bits) - 1
    error_energy = torch.zeros((), device=weight.device, dtype=torch.float32)
    signal_energy = torch.zeros((), device=weight.device, dtype=torch.float32)

    for start in range(0, weight.shape[0], output_chunk_size):
        values = weight[start : start + output_chunk_size].float()
        grouped = values.reshape(values.shape[0], -1, group_size)
        minimum = grouped.amin(dim=-1, keepdim=True)
        maximum = grouped.amax(dim=-1, keepdim=True)
        scale = ((maximum - minimum) / levels).clamp_min(1e-8)
        quantized = ((grouped - minimum) / scale).round().clamp_(0, levels)
        restored = (quantized * scale + minimum).reshape_as(values)
        error_energy += ((values - restored).square() * moment).sum()
        signal_energy += (values.square() * moment).sum()

    return float((error_energy / signal_energy.clamp_min(1e-24)).cpu())


def select_sensitive_modules(
    records: list[dict[str, Any]],
    preserve_fraction: float,
) -> list[str]:
    budget = sum(record["parameter_count"] for record in records) * preserve_fraction
    selected = []
    selected_parameters = 0
    for record in sorted(records, key=lambda item: item["sensitivity"], reverse=True):
        if selected_parameters >= budget:
            break
        selected.append(record["module"])
        selected_parameters += record["parameter_count"]
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "mps"], default="auto")
    parser.add_argument("--group-size", type=int, choices=[32, 64, 128], default=64)
    parser.add_argument("--preserve-fraction", type=float, default=0.15)
    parser.add_argument("--output", type=Path, default=Path("artifacts/calibration/awmp_profile.json"))
    args = parser.parse_args()
    if not 0 < args.preserve_fraction < 1:
        raise ValueError("preserve-fraction must be between 0 and 1")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    model, processor, load_info = load_model(args.model, "bf16", args.device)
    modules = _target_linears(model)
    activation_sums, activation_counts = collect_activation_energy(model, processor, cases, load_info.device)

    records = []
    for index, (name, module) in enumerate(modules.items(), start=1):
        sensitivity = activation_weighted_quantization_error(
            module.weight,
            activation_sums[name],
            group_size=args.group_size,
        )
        records.append(
            {
                "module": name,
                "sensitivity": sensitivity,
                "parameter_count": module.weight.numel(),
                "activation_samples": activation_counts[name],
            }
        )
        print(f"Scored {index}/{len(modules)}: {name} = {sensitivity:.8f}")

    selected = select_sensitive_modules(records, args.preserve_fraction)
    quantizable_parameters = sum(record["parameter_count"] for record in records)
    preserved_parameters = sum(
        record["parameter_count"] for record in records if record["module"] in selected
    )
    profile = {
        "method": "AWMP-4",
        "description": "Activation-Weighted Module Preservation for Metal INT4",
        "model": args.model,
        "calibration_manifest": str(args.manifest),
        "calibration_samples": len(cases),
        "bits": 4,
        "group_size": args.group_size,
        "requested_preserve_fraction": args.preserve_fraction,
        "actual_preserved_parameter_fraction": preserved_parameters / quantizable_parameters,
        "fixed_bf16_modules": QUALITY_MODULES,
        "preserve_modules": selected,
        "module_scores": sorted(records, key=lambda item: item["sensitivity"], reverse=True),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {len(selected)}/{len(records)} modules; wrote {args.output}")

    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
