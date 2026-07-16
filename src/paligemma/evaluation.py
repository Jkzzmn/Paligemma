"""Compare PaliGemma BF16 and Metal quantization on identical inputs."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from dataclasses import asdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from .runtime import DEFAULT_MODEL, generate, load_model, prepare_inputs, synchronize


def release() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@torch.inference_mode()
def last_token_logits(model: torch.nn.Module, processor: Any, image: Image.Image, prompt: str, device: str) -> torch.Tensor:
    inputs = prepare_inputs(processor, image, prompt, model, device)
    logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
    synchronize(device)
    return logits


def distribution_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float | bool]:
    ref_log_prob = F.log_softmax(reference, dim=-1)
    cand_log_prob = F.log_softmax(candidate, dim=-1)
    ref_prob = ref_log_prob.exp()
    return {
        "top1_agreement": bool(reference.argmax() == candidate.argmax()),
        "cosine_similarity": round(float(F.cosine_similarity(reference, candidate, dim=0)), 8),
        "kl_divergence": round(float((ref_prob * (ref_log_prob - cand_log_prob)).sum()), 8),
    }


def run_variant(args: argparse.Namespace, precision: str) -> tuple[dict[str, Any], torch.Tensor]:
    started = time.perf_counter()
    model, processor, info = load_model(args.model, precision, args.device, args.group_size)
    load_seconds = time.perf_counter() - started
    image = Image.open(args.image).convert("RGB")
    logits = last_token_logits(model, processor, image, args.prompt, info.device)
    output, timing = generate(model, processor, args.image, args.prompt, info.device, args.max_new_tokens)
    result = {
        "load": asdict(info),
        "load_seconds": round(load_seconds, 4),
        "output": output,
        "timing": timing,
    }
    del model
    release()
    return result, logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--image", default="data/samples/sample.jpg")
    parser.add_argument("--prompt", default="caption en")
    parser.add_argument(
        "--candidate",
        choices=["metal8-mixed", "metal4-mixed", "metal4-all"],
        default="metal8-mixed",
    )
    parser.add_argument("--device", choices=["auto", "mps"], default="auto")
    parser.add_argument("--group-size", type=int, choices=[32, 64, 128], default=64)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("artifacts/results/quantization_comparison.json"))
    args = parser.parse_args()

    reference, ref_logits = run_variant(args, "bf16")
    candidate, candidate_logits = run_variant(args, args.candidate)
    ref_text, candidate_text = reference["output"], candidate["output"]
    comparison = distribution_metrics(ref_logits, candidate_logits)
    comparison.update(
        {
            "text_similarity": round(SequenceMatcher(None, ref_text, candidate_text).ratio(), 6),
            "storage_reduction_percent": round(
                (1 - candidate["load"]["parameter_storage_gib"] / reference["load"]["parameter_storage_gib"]) * 100,
                2,
            ),
            "throughput_speedup": round(
                candidate["timing"]["tokens_per_second"] / reference["timing"]["tokens_per_second"], 3
            ),
        }
    )
    report = {
        "environment": {"platform": platform.platform(), "torch": torch.__version__},
        "input": {"model": args.model, "image": args.image, "prompt": args.prompt},
        "reference": reference,
        "candidate": candidate,
        "comparison": comparison,
        "interpretation": {
            "quality_gate_pass": bool(
                comparison["top1_agreement"]
                and comparison["cosine_similarity"] >= 0.99
                and comparison["kl_divergence"] <= 0.05
                and comparison["text_similarity"] >= 0.9
            ),
            "quality_gate": "top1=true, cosine>=0.99, KL<=0.05, text_similarity>=0.90",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
