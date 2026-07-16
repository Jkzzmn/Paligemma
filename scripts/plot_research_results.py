"""Generate publication-ready figures from benchmark JSON artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {
    "BF16": "#4C78A8",
    "INT8": "#59A14F",
    "INT4": "#E15759",
    "AWMP": "#F28E2B",
    "Smol": "#B07AA1",
    "Qwen": "#76B7B2",
}


def save(fig: plt.Figure, output_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def label_bars(axis: plt.Axes, values: list[float], fmt: str = ".3f") -> None:
    for patch, value in zip(axis.patches, values):
        axis.annotate(
            format(value, fmt),
            (patch.get_x() + patch.get_width() / 2, patch.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quant-results", type=Path, required=True)
    parser.add_argument("--model-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    quant = json.loads(args.quant_results.read_text(encoding="utf-8"))
    external = json.loads(args.model_results.read_text(encoding="utf-8"))

    rows = []
    short_names = {
        "BF16": "PaliGemma BF16",
        "Metal INT8 mixed": "PaliGemma INT8",
        "Metal INT4 mixed": "PaliGemma INT4",
        "AWMP-4": "PaliGemma AWMP-4",
    }
    for name, variant in quant["variants"].items():
        rows.append(
            {
                "name": short_names[name],
                "family": "PaliGemma",
                "storage_gib": variant["load"]["parameter_storage_gib"],
                "token_f1": variant["aggregate"]["mean_max_token_f1"],
                "rouge_l": variant["aggregate"]["mean_max_rouge_l"],
                "tokens_per_second": variant["aggregate"]["tokens_per_second"],
            }
        )
    for model in external["models"]:
        rows.append(
            {
                "name": model["name"].replace("-Instruct", ""),
                "family": model["family"],
                "storage_gib": model["parameter_storage_gib"],
                "token_f1": model["aggregate"]["mean_max_token_f1"],
                "rouge_l": model["aggregate"]["mean_max_rouge_l"],
                "tokens_per_second": model["aggregate"]["tokens_per_second"],
            }
        )

    with (args.output_dir / "model_comparison_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    plt.style.use("seaborn-v0_8-whitegrid")
    names = [row["name"] for row in rows]
    colors = [
        COLORS["AWMP"] if "AWMP" in name else
        COLORS["INT8"] if "INT8" in name else
        COLORS["INT4"] if "INT4" in name else
        COLORS["Smol"] if "Smol" in name else
        COLORS["Qwen"] if "Qwen" in name else COLORS["BF16"]
        for name in names
    ]

    fig, axis = plt.subplots(figsize=(8.2, 5.2))
    for row, color in zip(rows, colors):
        axis.scatter(row["storage_gib"], row["token_f1"], s=90, color=color, zorder=3)
        offset, alignment = (6, 5), "left"
        if "Qwen" in row["name"]:
            offset, alignment = (-6, 6), "right"
        elif "INT8" in row["name"]:
            offset = (6, 10)
        elif "Smol" in row["name"]:
            offset = (6, 2)
        axis.annotate(
            row["name"],
            (row["storage_gib"], row["token_f1"]),
            xytext=offset,
            textcoords="offset points",
            ha=alignment,
            fontsize=8,
        )
    axis.set_xlabel("Parameter storage (GiB, lower is better)")
    axis.set_ylabel("Mean max Token-F1 (higher is better)")
    axis.set_title("Memory–caption quality Pareto comparison (COCO holdout, n=22)")
    save(fig, args.output_dir, "memory-quality-pareto")

    x = np.arange(len(rows))
    width = 0.37
    f1 = [row["token_f1"] for row in rows]
    rouge = [row["rouge_l"] for row in rows]
    fig, axis = plt.subplots(figsize=(10.5, 5.2))
    axis.bar(x - width / 2, f1, width, label="Token-F1", color="#4C78A8")
    axis.bar(x + width / 2, rouge, width, label="ROUGE-L", color="#F28E2B")
    axis.set_xticks(x, names, rotation=25, ha="right")
    axis.set_ylim(0, max(f1 + rouge) * 1.18)
    axis.set_ylabel("Score")
    axis.set_title("Human-reference lexical caption quality")
    axis.legend()
    save(fig, args.output_dir, "caption-quality-comparison")

    throughput = [row["tokens_per_second"] for row in rows]
    fig, axis = plt.subplots(figsize=(10.5, 5.2))
    axis.bar(x, throughput, color=colors)
    axis.set_xticks(x, names, rotation=25, ha="right")
    axis.set_ylabel("Generated tokens / second")
    axis.set_title("End-to-end greedy generation throughput")
    label_bars(axis, throughput, ".2f")
    save(fig, args.output_dir, "throughput-comparison")

    storage = [row["storage_gib"] for row in rows]
    fig, axis = plt.subplots(figsize=(10.5, 5.2))
    axis.bar(x, storage, color=colors)
    axis.set_xticks(x, names, rotation=25, ha="right")
    axis.set_ylabel("GiB")
    axis.set_title("Runtime parameter storage")
    label_bars(axis, storage, ".2f")
    save(fig, args.output_dir, "model-storage-comparison")

    comparisons = quant["comparisons_to_bf16"]
    quant_names = ["Metal INT8 mixed", "Metal INT4 mixed", "AWMP-4"]
    display = ["INT8 mixed", "Uniform INT4", "AWMP-4"]
    exact = [comparisons[name]["aggregate"]["generation_exact_match_rate"] for name in quant_names]
    similarity = [comparisons[name]["aggregate"]["mean_text_similarity"] for name in quant_names]
    cosine = [comparisons[name]["aggregate"]["mean_cosine_similarity"] for name in quant_names]
    metric_values = np.array([exact, similarity, cosine])
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), sharey=True)
    for axis, values, title in zip(axes, metric_values, ["Exact generation", "Text similarity", "Logit cosine"]):
        axis.bar(display, values, color=[COLORS["INT8"], COLORS["INT4"], COLORS["AWMP"]])
        axis.set_title(title)
        axis.set_ylim(0, 1.08)
        axis.tick_params(axis="x", rotation=25)
        label_bars(axis, list(values), ".3f")
    axes[0].set_ylabel("Agreement with PaliGemma BF16")
    fig.suptitle("Quantization fidelity: uniform policies vs AWMP-4", y=1.02)
    save(fig, args.output_dir, "quantization-fidelity")

    uniform = comparisons["Metal INT4 mixed"]["aggregate"]
    awmp = comparisons["AWMP-4"]["aggregate"]
    improvements = [
        (awmp["generation_exact_match_rate"] - uniform["generation_exact_match_rate"]) * 100,
        (awmp["mean_text_similarity"] / uniform["mean_text_similarity"] - 1) * 100,
        (1 - awmp["mean_kl_divergence"] / uniform["mean_kl_divergence"]) * 100,
    ]
    fig, axis = plt.subplots(figsize=(7.5, 4.7))
    labels = ["Exact match\n(%p)", "Text similarity\n(relative %)", "KL reduction\n(relative %)"]
    axis.bar(labels, improvements, color=COLORS["AWMP"])
    axis.axhline(0, color="#777777", linewidth=0.8)
    axis.set_ylabel("Improvement over uniform INT4")
    axis.set_title("AWMP-4 contribution isolated from the INT4 baseline")
    label_bars(axis, improvements, ".2f")
    save(fig, args.output_dir, "awmp-improvement")


if __name__ == "__main__":
    main()
