"""Download an inference-ready PaliGemma checkpoint from Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import get_token, snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="google/paligemma-3b-mix-224")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/models"))
    args = parser.parse_args()

    if not get_token():
        raise SystemExit(
            "Hugging Face 인증이 없습니다. 모델 페이지에서 Gemma 이용약관에 "
            "동의한 뒤 `.venv/bin/hf auth login`을 실행하세요."
        )

    destination = args.output_dir / args.model.rsplit("/", 1)[-1]
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.model} -> {destination}")
    snapshot_download(
        repo_id=args.model,
        local_dir=destination,
        allow_patterns=[
            "*.json",
            "*.model",
            "*.safetensors",
            "*.safetensors.index.json",
            "tokenizer*",
            "preprocessor_config.json",
        ],
    )
    print(f"Download complete: {destination}")


if __name__ == "__main__":
    main()
