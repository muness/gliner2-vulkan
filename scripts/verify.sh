#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
variant=${1:-base}
case "$variant" in
    base) graphs=artifacts/graphs; result=artifacts/result.json ;;
    large) graphs=artifacts/graphs-large; result=artifacts/large-result.json ;;
    *) echo "Usage: $0 [base|large]" >&2; exit 2 ;;
esac
checkpoint="artifacts/$variant"
mkdir -p "$graphs"
uv run --frozen python export_vulkan.py "$checkpoint" "$graphs"
uv run --frozen python export_heads.py "$checkpoint" "$graphs/entity_heads.onnx"
test -s "$graphs/encoder-v1.json"
uv run --frozen python benchmark.py "$checkpoint" "$graphs" artifacts/benchmark_statistical.py "$result" \
    --model "fastino/gliner2-$variant-v1" --expected-entities 31
