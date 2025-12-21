#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname "$0")" && pwd)"
MODEL_REPO="${ROOT_DIR}/model_repository"
TRITON_IMAGE="${TRITON_IMAGE:-nvcr.io/nvidia/tritonserver:25.08-py3}"

echo "Starting Triton with repo: ${MODEL_REPO}"
docker run --rm -it \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v "${MODEL_REPO}:/models" \
  --shm-size=1g \
  "${TRITON_IMAGE}" bash -lc "\
    python3 -m pip install --no-cache-dir Pillow && \
    tritonserver \
      --model-repository=/models \
      --exit-on-error=false \
      --log-verbose=0"
