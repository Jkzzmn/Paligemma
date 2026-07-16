"""Build a deterministic COCO Caption 2017 subset via the HF Dataset API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests


DATASET = "lmms-lab/COCO-Caption2017"
ROWS_API = "https://datasets-server.huggingface.co/rows"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--calibration-count", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("data/benchmarks/coco20"))
    args = parser.parse_args()

    response = requests.get(
        ROWS_API,
        params={
            "dataset": DATASET,
            "config": "default",
            "split": "val",
            "offset": args.offset,
            "length": args.count,
        },
        timeout=120,
    )
    response.raise_for_status()
    rows = response.json()["rows"]
    if len(rows) != args.count:
        raise RuntimeError(f"Expected {args.count} rows, received {len(rows)}")

    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for item in rows:
        row = item["row"]
        # COCO's image host currently publishes these assets over HTTP; forcing
        # HTTPS produces a hostname-mismatch certificate on this endpoint.
        image_url = row["coco_url"]
        image_path = image_dir / row["file_name"]
        if not image_path.exists():
            image_response = requests.get(image_url, timeout=120)
            image_response.raise_for_status()
            image_path.write_bytes(image_response.content)
        cases.append(
            {
                "id": row["question_id"],
                "image": str(image_path),
                "prompt": "caption en",
                "references": row["answer"],
                "source_url": image_url,
            }
        )
        print(f"Downloaded {image_path.name}")

    manifest = {
        "name": f"COCO-Caption2017-val-offset{args.offset}-n{args.count}",
        "source": DATASET,
        "split": "val",
        "offset": args.offset,
        "sample_count": len(cases),
        "cases": cases,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    split_at = min(args.calibration_count, len(cases))
    for split_name, split_cases in (
        ("calibration", cases[:split_at]),
        ("evaluation", cases[split_at:]),
    ):
        split_manifest = {
            **{key: value for key, value in manifest.items() if key not in {"cases", "sample_count"}},
            "split_role": split_name,
            "sample_count": len(split_cases),
            "cases": split_cases,
        }
        (args.output_dir / f"{split_name}_manifest.json").write_text(
            json.dumps(split_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
