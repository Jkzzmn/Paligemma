"""Benchmark compact instruction-tuned VLMs on the COCO caption holdout."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

from .benchmark import reference_metrics
from .runtime import model_storage_bytes, synchronize


def prepare_chat_inputs(
    processor: Any,
    image_path: str,
    prompt: str,
    device: str,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "url": str(Path(image_path).resolve())},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs.pop("labels", None)
    return {
        key: value.to(device=device, dtype=dtype) if value.is_floating_point() else value.to(device)
        for key, value in inputs.items()
    }


@torch.inference_mode()
def run_model(
    specification: dict[str, Any],
    cases: list[dict[str, Any]],
    device: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    path = specification["local_dir"]
    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(path)
    model = AutoModelForMultimodalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map=device,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).eval()
    load_seconds = time.perf_counter() - started
    storage_gib = model_storage_bytes(model) / 1024**3
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    outputs = []

    for index, case in enumerate(cases, start=1):
        inputs = prepare_chat_inputs(
            processor,
            case["image"],
            specification["prompt"],
            device,
            torch.bfloat16,
        )
        synchronize(device)
        started = time.perf_counter()
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        synchronize(device)
        elapsed = time.perf_counter() - started
        prompt_tokens = inputs["input_ids"].shape[-1]
        new_ids = generated_ids[:, prompt_tokens:]
        text = processor.batch_decode(new_ids, skip_special_tokens=True)[0].strip()
        generated_tokens = new_ids.shape[-1]
        outputs.append(
            {
                "id": case["id"],
                "output": text,
                "generated_tokens": generated_tokens,
                "generation_seconds": elapsed,
                "tokens_per_second": generated_tokens / elapsed,
                "human_reference_metrics": reference_metrics(text, case["references"]),
            }
        )
        print(
            f"[{specification['name']}] {index}/{len(cases)} {case['id']}: {text}",
            flush=True,
        )

    total_tokens = sum(case["generated_tokens"] for case in outputs)
    total_seconds = sum(case["generation_seconds"] for case in outputs)
    result = {
        "name": specification["name"],
        "model_id": specification["model_id"],
        "family": specification["family"],
        "precision": "BF16",
        "parameter_count": parameter_count,
        "parameter_storage_gib": storage_gib,
        "load_seconds": load_seconds,
        "prompt": specification["prompt"],
        "aggregate": {
            "sample_count": len(outputs),
            "mean_max_token_f1": mean(
                case["human_reference_metrics"]["max_token_f1"] for case in outputs
            ),
            "mean_max_rouge_l": mean(
                case["human_reference_metrics"]["max_rouge_l"] for case in outputs
            ),
            "total_generated_tokens": total_tokens,
            "total_generation_seconds": total_seconds,
            "tokens_per_second": total_tokens / total_seconds,
        },
        "cases": outputs,
    }
    del model, processor
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/model_comparison.json"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--device", choices=["mps"], default="mps")
    parser.add_argument("--only", action="append", help="Run only the named model (repeatable).")
    parser.add_argument("--limit", type=int, help="Limit cases for a smoke run.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/results/compact_vlm_comparison.json")
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = manifest["cases"][: args.limit] if args.limit else manifest["cases"]

    specifications = config["models"]
    if args.only:
        specifications = [model for model in specifications if model["name"] in args.only]
        missing = set(args.only) - {model["name"] for model in specifications}
        if missing:
            raise ValueError(f"Unknown model names: {sorted(missing)}")
    results = [
        run_model(model, cases, args.device, args.max_new_tokens)
        for model in specifications
    ]
    report = {
        "experiment": {
            "manifest": str(args.manifest),
            "holdout_samples": len(cases),
            "max_new_tokens": args.max_new_tokens,
            "decoding": "greedy",
            "metric_note": "Token-F1 and ROUGE-L are lexical diagnostics, not official CIDEr.",
        },
        "environment": {"platform": platform.platform(), "torch": torch.__version__},
        "models": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "aggregates": {
        model["name"]: model["aggregate"] for model in results
    }}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
