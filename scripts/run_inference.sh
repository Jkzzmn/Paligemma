#!/usr/bin/env bash
set -euo pipefail

.venv/bin/paligemma-infer \
  --model "${MODEL_PATH:-google/paligemma-3b-mix-224}" \
  --image "${IMAGE_PATH:-data/samples/sample.jpg}" \
  --prompt "${PROMPT:-caption en}" \
  --precision "${PRECISION:-metal8-mixed}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-64}" \
  --json-output "${OUTPUT_PATH:-artifacts/results/latest_inference.json}"
