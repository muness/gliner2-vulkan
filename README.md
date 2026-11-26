# GLiNER2 on Linux Vulkan

GPU-accelerated [GLiNER2](https://github.com/fastino-ai/GLiNER2) entity extraction for Apple Silicon Macs running Linux.

GLiNER2 pulls named entities out of text for whatever labels you give it at call time, such as `company` or `person`. On a Mac running Linux there is no CUDA and no Metal, so GLiNER2 normally runs on the CPU. This project runs its encoder on the GPU through Vulkan and returns the same entities, with the same character offsets, as CPU PyTorch.

You keep calling the normal GLiNER2 Python API. `open_engine` wraps it and sends entity extraction to the GPU.

## Status and limits

- **Hardware:** tested only on an Apple M2 Max running Arch Linux aarch64 with the Borealis Vulkan driver, built from [aurora-silicon/mesa](https://github.com/aurora-silicon/mesa) at commit [`d4ad4a4dce`](https://github.com/aurora-silicon/mesa/commit/d4ad4a4dce). Borealis is derived from Asahi's Honeykrisp driver. Stock Asahi Mesa is untested. The worker checks the GPU at startup and refuses to run on any other device.
- **Models:** Fastino GLiNER2 Base v1 and Large v1.
- **Tasks:** entity extraction runs on the GPU. Every other GLiNER2 task falls back to GLiNER2's own CPU implementation.
- **Environment:** Python 3.12 on Linux aarch64, plus Node.js. The verified toolchain used Python 3.12.15 and Node.js 26.13.1.

## Results

Eight inputs of 36 tokens each, 100 timed calls after 10 warmups, measured end to end on the M2 Max:

| Model | Encoder | Mean | Median |
| --- | --- | ---: | ---: |
| Base v1 | ONNX encoder on the GPU | 54.08 ms | 51.67 ms |
| Base v1 | Fused Vulkan encoder (this project) | 36.23 ms | 33.63 ms |
| Large v1 | ONNX encoder on the GPU | 130.73 ms | 129.31 ms |
| Large v1 | Fused Vulkan encoder (this project) | 81.95 ms | 80.03 ms |

Every timed call returned the 31 reference entities, and all offset checks matched CPU PyTorch.

## Quick start

Install uv, Node.js with npm, curl, and the Borealis Vulkan driver (see [Status and limits](#status-and-limits)). Then:

```sh
git clone https://github.com/muness/gliner2-vulkan.git
cd gliner2-vulkan
uv sync --frozen --python 3.12
npm ci

# Base v1
./scripts/fetch-inputs.sh
./scripts/verify.sh

# Large v1 (about a 1.95 GB download)
./scripts/fetch-inputs.sh large
./scripts/verify.sh large
```

`fetch-inputs.sh` downloads the pinned checkpoint and benchmark fixture and verifies them by SHA-256. `verify.sh` exports the GPU weights, runs the benchmark, and checks the results against CPU PyTorch. Any mismatch exits with an error. A passing run writes `artifacts/result.json` for Base or `artifacts/large-result.json` for Large.

Latency depends on the machine and its load. The pass/fail check is about correctness: the extracted entities and their offsets.

## Use it from Python

After the quick start, the Base checkpoint is in `artifacts/base` and its exported weights are in `artifacts/graphs`. For Large, use `artifacts/large` and `artifacts/graphs-large`.

```python
from pathlib import Path
from engine import open_engine

checkpoint, graphs = Path("artifacts/base"), Path("artifacts/graphs")
texts = ["Google hired Tim Cook."]

with open_engine(checkpoint, graphs) as model:
    entities = model.batch_extract_entities(texts, ["company", "person"])
```

To export a checkpoint yourself instead of running `verify.sh`:

```sh
CHECKPOINT=artifacts/base
GRAPHS=artifacts/graphs
mkdir -p "$GRAPHS"
uv run --frozen python export_vulkan.py "$CHECKPOINT" "$GRAPHS"
uv run --frozen python export_heads.py "$CHECKPOINT" "$GRAPHS/entity_heads.onnx"
```

## How it works

`engine.py` loads GLiNER2 in Python and starts a Node.js worker (`worker.mjs`) that drives the GPU through WebGPU on Vulkan. GLiNER2 still tokenizes each batch and decodes the entity spans. Only the encoder and entity heads run on the GPU.

- **Packed batches.** The encoder packs the real tokens from every input in the batch, so padding does no work. Original token positions map results back to the right input.
- **Fused dense kernel.** Each encoder layer uses a tiled FP16 kernel for its four dense projections. The kernel also adds the bias and applies GELU on the up projection.
- **Attention kernel.** A subgroup kernel computes content and relative-position attention within each input.
- **One command buffer.** The whole encoder runs in a single GPU submission, and its hidden states go straight to the ONNX entity heads.
- **Buffer reuse.** While the batch shape and active token count stay the same, the worker reuses its GPU buffers and dispatch bindings.

The worker uses the fused encoder when the graph directory contains `encoder-v1.json`. Older exports that contain `encoder.onnx` use the ONNX encoder instead. To reproduce the ONNX baseline, export the heads and run `export_encoder.py` into a separate graph directory.

## Benchmark details

Both models use the same public fixture. The download script pins both checkpoint revisions and the fixture commit: [upstream fixture](https://github.com/Andrew-Chen-Wang/gliner2-mlx/blob/78ed37d8252c1f67c1f3a8e8bb8222b9040f31d8/benchmark_statistical.py) · [Base v1 checkpoint](https://huggingface.co/fastino/gliner2-base-v1/tree/f9634218e53580c56edf0de97ca1a7d3f1c2354e) · [Large v1 checkpoint](https://huggingface.co/fastino/gliner2-large-v1/tree/d7aa8a2850d175a9227ff80358ea380723d03ad2).

**What a timed call includes:** tokenization, encoder and head inference, readback, and decoding. The harness checks the returned labels and text after stopping the timer. The first-call measurement includes opening the engine and loading the model.

**Correctness checks:** the harness compares labels, text, and character offsets against CPU PyTorch across six cases: the timed fixture, a short text, a long text, mixed lengths, edited texts, and partial batches. Some cases use different label sets. These cover batch sizes 1, 2, 3, and 8 and sequence lengths from 16 to 295 tokens. The benchmark also confirms that every row in each case went through the GPU path.

### Base v1

With the fused encoder, 69 of the 100 timed calls finished within 35 ms. With the ONNX encoder, none did.

In a separate profiled call, GPU timestamps put the ONNX encoder's matrix multiplies at 27.07 ms. The fused dense kernels took 15.86 ms and the attention kernel took 2.16 ms. Profiling splits dispatches into individual passes, so these numbers are not comparable to the end-to-end timings. [Per-call measurements](result.json) · [GPU timings](profile.json)

### Large v1

All 100 timed calls returned the same 31 entities as the Large v1 CPU reference, and all six correctness cases matched CPU PyTorch. The ONNX encoder baseline passed the same checks. [v0.2 benchmark results](https://github.com/muness/gliner2-vulkan/releases/tag/v0.2)
