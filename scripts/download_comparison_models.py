"""Download the compact VLM baselines declared in a JSON configuration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/model_comparison.json")
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for model in config["models"]:
        destination = Path(model["local_dir"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {model['model_id']} -> {destination}", flush=True)
        resolved = snapshot_download(
            repo_id=model["model_id"],
            local_dir=destination,
            ignore_patterns=["*.gguf", "*.onnx", "*.msgpack", "*.h5"],
        )
        print(f"Ready: {resolved}", flush=True)


if __name__ == "__main__":
    main()
