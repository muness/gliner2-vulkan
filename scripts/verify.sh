#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
mkdir -p artifacts/graphs
uv run --frozen python export_vulkan.py artifacts/base artifacts/graphs
uv run --frozen python export_heads.py artifacts/base artifacts/graphs/entity_heads.onnx
test -s artifacts/graphs/encoder-v1.json
uv run --frozen python benchmark.py artifacts/base artifacts/graphs artifacts/benchmark_statistical.py artifacts/result.json
