"""Paper-style multi-image benchmark for PaliGemma Metal quantization."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import re
import time
from dataclasses import asdict
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from PIL import Image

from .evaluation import distribution_metrics, last_token_logits
from .runtime import DEFAULT_MODEL, generate, load_model


def release() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def token_f1(candidate: str, reference: str) -> float:
    candidate_words, reference_words = words(candidate), words(reference)
    if not candidate_words or not reference_words:
        return float(candidate_words == reference_words)
    candidate_counts = {word: candidate_words.count(word) for word in set(candidate_words)}
    reference_counts = {word: reference_words.count(word) for word in set(reference_words)}
    overlap = sum(min(count, reference_counts.get(word, 0)) for word, count in candidate_counts.items())
    if overlap == 0:
        return 0.0
    precision = overlap / len(candidate_words)
    recall = overlap / len(reference_words)
    return 2 * precision * recall / (precision + recall)


def rouge_l(candidate: str, reference: str) -> float:
    left, right = words(candidate), words(reference)
    if not left or not right:
        return float(left == right)
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, reference_token in enumerate(right, start=1):
            current.append(
                previous[index - 1] + 1
                if token == reference_token
                else max(previous[index], current[-1])
            )
        previous = current
    lcs = previous[-1]
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(left), lcs / len(right)
    return 2 * precision * recall / (precision + recall)


def reference_metrics(output: str, references: list[str]) -> dict[str, float]:
    return {
        "max_token_f1": max(token_f1(output, reference) for reference in references),
        "max_rouge_l": max(rouge_l(output, reference) for reference in references),
    }


def run_variant(
    args: argparse.Namespace,
    cases: list[dict[str, Any]],
    name: str,
    precision: str,
    preserve_modules: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    started = time.perf_counter()
    model, processor, load_info = load_model(
        args.model,
        precision,
        args.device,
        args.group_size,
        preserve_modules=preserve_modules,
    )
    load_seconds = time.perf_counter() - started
    results: list[dict[str, Any]] = []
    logits: dict[str, torch.Tensor] = {}

    for index, case in enumerate(cases, start=1):
        image = Image.open(case["image"]).convert("RGB")
        logits[case["id"]] = last_token_logits(
            model, processor, image, case["prompt"], load_info.device
        )
        output, timing = generate(
            model,
            processor,
            case["image"],
            case["prompt"],
            load_info.device,
            args.max_new_tokens,
        )
        results.append(
            {
                "id": case["id"],
                "output": output,
                "timing": timing,
                "human_reference_metrics": reference_metrics(output, case["references"]),
            }
        )
        print(f"[{name}] {index}/{len(cases)} {case['id']}: {output}", flush=True)

    total_tokens = sum(item["timing"]["generated_tokens"] for item in results)
    total_seconds = sum(item["timing"]["generation_seconds"] for item in results)
    aggregate = {
        "sample_count": len(results),
        "mean_max_token_f1": mean(item["human_reference_metrics"]["max_token_f1"] for item in results),
        "mean_max_rouge_l": mean(item["human_reference_metrics"]["max_rouge_l"] for item in results),
        "total_generated_tokens": total_tokens,
        "total_generation_seconds": round(total_seconds, 4),
        "tokens_per_second": round(total_tokens / total_seconds, 4),
    }
    variant = {
        "name": name,
        "load": asdict(load_info),
        "load_seconds": round(load_seconds, 4),
        "aggregate": aggregate,
        "cases": results,
    }
    del model, processor
    release()
    return variant, logits


def compare_to_reference(
    reference: dict[str, Any],
    reference_logits: dict[str, torch.Tensor],
    candidate: dict[str, Any],
    candidate_logits: dict[str, torch.Tensor],
) -> dict[str, Any]:
    reference_cases = {case["id"]: case for case in reference["cases"]}
    case_metrics = []
    for case in candidate["cases"]:
        reference_case = reference_cases[case["id"]]
        distribution = distribution_metrics(
            reference_logits[case["id"]], candidate_logits[case["id"]]
        )
        case_metrics.append(
            {
                "id": case["id"],
                "generation_exact_match": case["output"] == reference_case["output"],
                "text_similarity": SequenceMatcher(
                    None, reference_case["output"], case["output"]
                ).ratio(),
                **distribution,
            }
        )

    aggregate = {
        "generation_exact_match_rate": mean(item["generation_exact_match"] for item in case_metrics),
        "mean_text_similarity": mean(item["text_similarity"] for item in case_metrics),
        "next_token_top1_agreement_rate": mean(item["top1_agreement"] for item in case_metrics),
        "mean_cosine_similarity": mean(item["cosine_similarity"] for item in case_metrics),
        "mean_kl_divergence": mean(item["kl_divergence"] for item in case_metrics),
        "storage_reduction_percent": round(
            (1 - candidate["load"]["parameter_storage_gib"] / reference["load"]["parameter_storage_gib"])
            * 100,
            2,
        ),
        "throughput_vs_bf16": round(
            candidate["aggregate"]["tokens_per_second"]
            / reference["aggregate"]["tokens_per_second"],
            4,
        ),
    }
    aggregate["quality_gate_pass"] = bool(
        aggregate["generation_exact_match_rate"] >= 0.90
        and aggregate["next_token_top1_agreement_rate"] >= 0.95
        and aggregate["mean_cosine_similarity"] >= 0.99
        and aggregate["mean_kl_divergence"] <= 0.05
    )
    return {"aggregate": aggregate, "cases": case_metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--awmp-profile", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "mps"], default="auto")
    parser.add_argument("--group-size", type=int, choices=[32, 64, 128], default=64)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/results/coco22_paper_benchmark.json")
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    profile = json.loads(args.awmp_profile.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    variants: dict[str, dict[str, Any]] = {}
    all_logits: dict[str, dict[str, torch.Tensor]] = {}
    specifications = [
        ("BF16", "bf16", None),
        ("Metal INT8 mixed", "metal8-mixed", None),
        ("Metal INT4 mixed", "metal4-mixed", None),
        ("AWMP-4", "metal4-awmp", profile["preserve_modules"]),
    ]
    for name, precision, preserve_modules in specifications:
        variants[name], all_logits[name] = run_variant(
            args, cases, name, precision, preserve_modules
        )

    comparisons = {
        name: compare_to_reference(
            variants["BF16"], all_logits["BF16"], variants[name], all_logits[name]
        )
        for name, _, _ in specifications[1:]
    }
    report = {
        "experiment": {
            "model": args.model,
            "manifest": str(args.manifest),
            "calibration_profile": str(args.awmp_profile),
            "calibration_samples": profile["calibration_samples"],
            "holdout_samples": len(cases),
            "prompt": sorted({case["prompt"] for case in cases}),
            "decoding": "greedy",
            "max_new_tokens": args.max_new_tokens,
            "quality_gate": "exact>=0.90, top1>=0.95, cosine>=0.99, KL<=0.05",
            "human_reference_metric_note": "Diagnostic lexical metrics; not official COCO CIDEr.",
        },
        "environment": {"platform": platform.platform(), "torch": torch.__version__},
        "awmp_profile_summary": {
            "method": profile["method"],
            "selected_modules": len(profile["preserve_modules"]),
            "total_scored_modules": len(profile["module_scores"]),
            "actual_preserved_parameter_fraction": profile["actual_preserved_parameter_fraction"],
        },
        "variants": variants,
        "comparisons_to_bf16": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "variant_aggregates": {name: value["aggregate"] for name, value in variants.items()},
        "comparisons_to_bf16": {name: value["aggregate"] for name, value in comparisons.items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
