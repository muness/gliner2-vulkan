# GLiNER2 on Linux Vulkan

The worker runs Fastino GLiNER2 Base v1 and Large v1 on the M2 Max with the Linux Borealis Vulkan driver. GLiNER2 tokenizes each batch and decodes the entity spans. The engine takes the shape from the tokenizer and reuses GPU buffers and dispatch bindings while the shape and active token count stay the same.

The encoder packs the active tokens across the batch. Each encoder layer uses a tiled FP16 kernel for the four dense projections. The kernel adds the bias and applies GELU on the up projection. A subgroup kernel computes content and relative-position attention within each input. The worker runs the encoder in one GPU command buffer and passes the hidden states directly to the ONNX entity heads. Original token positions map the results back to the correct input.

## Reproduce the benchmarks

Tested on an Apple M2 Max running Arch Linux aarch64 with Mesa Borealis `d4ad4a4dce`. The worker checks the GPU identity at startup. Install uv, Node.js with npm, curl, and the Vulkan driver for your GPU. The verified toolchain used Python 3.12.15 and Node.js 26.13.1.

```sh
git clone https://github.com/muness/gliner2-vulkan.git
cd gliner2-vulkan
uv sync --frozen --python 3.12
npm ci
./scripts/fetch-inputs.sh
./scripts/verify.sh
./scripts/fetch-inputs.sh large
./scripts/verify.sh large
```

The download script verifies the public checkpoint and benchmark fixture by SHA-256. The verification script exports the weights and entity heads locally, checks 100 timed eight-text extractions against CPU PyTorch, then compares labels, text, and character offsets across six cases for each checkpoint. A failed check exits with an error. Successful runs write `artifacts/result.json` for Base and `artifacts/large-result.json` for Large. Each compares against the same checkpoint on CPU. The Large checkpoint download is about 1.95 GB. Latency depends on the machine and load. The release gate checks the extracted entities and their offsets.

## Use the engine

After setup, the checkpoint is in `artifacts/base` and the exported weights are in `artifacts/graphs`. For Large, use `artifacts/large` and `artifacts/graphs-large`. To export either checkpoint separately, use the locked Python environment.

```sh
CHECKPOINT=artifacts/base
GRAPHS=artifacts/graphs
mkdir -p "$GRAPHS"
uv run --frozen python export_vulkan.py "$CHECKPOINT" "$GRAPHS"
uv run --frozen python export_heads.py "$CHECKPOINT" "$GRAPHS/entity_heads.onnx"
```

```python
from pathlib import Path
from engine import open_engine

checkpoint, graphs = Path("artifacts/base"), Path("artifacts/graphs")
texts = ["Google hired Tim Cook."]

with open_engine(checkpoint, graphs) as model:
    entities = model.batch_extract_entities(texts, ["company", "person"])
```

The worker selects the fused encoder when the graph directory contains its exported weight index, `encoder-v1.json`. Older exports containing `encoder.onnx` use the ONNX encoder. To reproduce that control, export the heads and run `export_encoder.py` in a separate graph directory.

The GPU path handles entity extraction. Other task types use GLiNER2's reference implementation. The benchmark checks that every row in each shape test went through the GPU path.

## Benchmark provenance

Both models use the same public fixture. The download script pins both checkpoint revisions and the fixture commit. [Upstream fixture](https://github.com/Andrew-Chen-Wang/gliner2-mlx/blob/78ed37d8252c1f67c1f3a8e8bb8222b9040f31d8/benchmark_statistical.py) · [Base v1 checkpoint](https://huggingface.co/fastino/gliner2-base-v1/tree/f9634218e53580c56edf0de97ca1a7d3f1c2354e) · [Large v1 checkpoint](https://huggingface.co/fastino/gliner2-large-v1/tree/d7aa8a2850d175a9227ff80358ea380723d03ad2)

Each timed call includes tokenization, encoder and head inference, readback, and decoding. The harness checks the returned labels and text per input after stopping the timer. It also compares character offsets against CPU PyTorch on edited texts, different label sets, mixed lengths and partial batches. The first-call measurement includes opening the engine and loading the model. [End-to-end timings and shape checks](result.json) · [GPU dispatch profile](profile.json)

## Base v1 measured on the M2 Max

| 8 inputs × 36 tokens, 100 warm calls | ONNX encoder | Fused Vulkan encoder |
| --- | ---: | ---: |
| Mean latency | 54.08 ms | 36.23 ms |
| Median latency | 51.67 ms | 33.63 ms |
| Calls within 35 ms | 0 | 69 |

Each timed call returned the 31 reference entities. The separate offset checks matched PyTorch across batch sizes 1, 2, 3 and 8 and sequence lengths from 16 to 295 tokens. GPU timestamps put the previous encoder’s matrix multiplies at 27.07 ms. The fused dense kernels used 15.86 ms and the complete attention kernel used 2.16 ms in the profiled call. Profiling splits dispatches into individual passes, so these GPU measurements are separate from the end-to-end timings. [Per-call measurements](result.json) · [GPU timings](profile.json)

## Large v1 measured on the M2 Max

On the same 8 × 36 fixture, the fused Vulkan encoder ran at 81.95 ms mean and 80.03 ms median after 10 warmups. All 100 timed calls returned the same 31 entities as the Large v1 CPU reference. All six cases also matched PyTorch on labels, text, and character offsets. [v0.2 benchmark results](https://github.com/muness/gliner2-vulkan/releases/tag/v0.2)
