import { loadEncoder } from "./vulkan_encoder.mjs";
import fs from "node:fs/promises";
import { createInterface } from "node:readline";
import { create, globals } from "webgpu";

Object.assign(globalThis, globals);
const gpu = create(["backend=vulkan"]);
Object.defineProperty(globalThis, "navigator", {
  value: { gpu },
  configurable: true,
});
const ort = await import("onnxruntime-web/webgpu");
const adapter = await gpu.requestAdapter({
  powerPreference: "high-performance",
});
if (!adapter || !adapter.info.device.includes("apple-m2-max")) {
  throw new Error(
    `Expected the M2 Max Vulkan device. Found ${adapter?.info.description ?? "no adapter"}`,
  );
}
console.error(
  "WebGPU Vulkan device:",
  adapter.info.description,
  adapter.info.device,
);
const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits;
ort.env.webgpu.device = await adapter.requestDevice({
  requiredFeatures: ["shader-f16"],
  requiredLimits: { maxBufferSize, maxStorageBufferBindingSize },
});
ort.env.wasm.numThreads = 1;
const modelDir = process.argv[2];
async function openModel() {
  const graph = await fs.readFile(modelDir + "/encoder.onnx");

  return await ort.InferenceSession.create(graph, {
    executionProviders: ["webgpu"],
    preferredOutputLocation: { hidden: "gpu-buffer" },
    graphOptimizationLevel: "all",
  });
}
const manifest = await fs
  .readFile(modelDir + "/encoder-v1.json", "utf8")
  .then(JSON.parse)
  .catch((error) => {
    if (error.code === "ENOENT") return null;
    throw error;
  });
const model = manifest ? null : await openModel();
const input = (data, shape) =>
  new ort.Tensor(
    "int64",
    BigInt64Array.from(data, (x) => BigInt(x)),
    shape,
  );

const heads = await ort.InferenceSession.create(
  await fs.readFile(modelDir + "/entity_heads.onnx"),
  {
    executionProviders: ["webgpu"],
    graphOptimizationLevel: "all",
    preferredOutputLocation: {
      starts: "gpu-buffer",
      ends: "gpu-buffer",
      queries: "gpu-buffer",
      bias: "gpu-buffer",
    },
  },
);
// Session creation publishes the device that owns the head tensors.
const device = ort.env.webgpu.device;
const encode = manifest
  ? await loadEncoder(device, modelDir, manifest, ort)
  : null;
console.error("Vulkan encoder:", encode ? "fused" : "ONNX");
const shader = await fs.readFile(
  new URL("./span_scores.wgsl", import.meta.url),
  "utf8",
);
let pipeline;
async function score({ starts, ends, queries, bias }) {
  pipeline ??= await device.createComputePipelineAsync({
    label: "SpanScoreReduction",
    layout: "auto",
    compute: {
      module: device.createShaderModule({ code: shader }),
      entryPoint: "main",
    },
  });
  const [batch, words, features] = starts.dims;
  const labels = queries.dims[1],
    widths = 8;
  const bytes = batch * words * labels * widths * 4;
  const params = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(
    params,
    0,
    new Uint32Array([words, labels, features / 4, widths]),
  );
  const output = device.createBuffer({
    size: bytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const host = device.createBuffer({
    size: bytes,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const buffers = [
      starts.gpuBuffer,
      ends.gpuBuffer,
      queries.gpuBuffer,
      bias.gpuBuffer,
      output,
      params,
    ];
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });
    const enc = device.createCommandEncoder(),
      pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(words * widths, labels, batch);
    pass.end();
    enc.copyBufferToBuffer(output, 0, host, 0, bytes);
    device.queue.submit([enc.finish()]);
    await host.mapAsync(GPUMapMode.READ);
    return {
      dims: [batch, labels, words, widths],
      data: new Float32Array(host.getMappedRange().slice(0)),
    };
  } finally {
    host.destroy();
    output.destroy();
    params.destroy();
  }
}
for await (const line of createInterface({ input: process.stdin })) {
  const { ids, mask, shape, words, schema } = JSON.parse(line);
  const feeds = encode
    ? {}
    : {
        input_ids: input(ids, shape),
        attention_mask: input(mask, shape),
      };

  const hidden = encode
    ? encode(ids, mask, shape)
    : (await model.run(feeds)).hidden;

  if (hidden.location !== "gpu-buffer") throw Error(hidden.location);
  const indices = (rows) => input(rows.flat(), [rows.length, rows[0].length]);
  const wi = indices(words),
    si = indices(schema);
  const projected = await heads.run({ hidden, words: wi, schema: si });
  const counts = projected.counts;
  const logits = await score(projected);
  const header = Buffer.from(
    JSON.stringify({
      dims: logits.dims,
      counts: Array.from(counts.data),
      countDims: counts.dims,
    }) + "\n",
  );
  const data = logits.data;
  const bytes = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
  process.stdout.write(header);
  await new Promise((resolve, reject) =>
    process.stdout.write(bytes, (err) => (err ? reject(err) : resolve())),
  );
  for (const tensor of [
    wi,
    si,
    hidden,
    ...Object.values(projected),
    ...Object.values(feeds),
  ])
    tensor.dispose();
}
await heads.release();
await model?.release();
