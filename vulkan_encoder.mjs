import fs from "node:fs/promises";
import path from "node:path";

// The checkpoint fixes the layer widths. Each tokenized batch supplies rows and sequence length.
export async function loadEncoder(device, directory, manifest, ort) {
  const raw = await fs.readFile(path.join(directory, "encoder-v1.bin"));
  const weights = {};
  const usage = GPUBufferUsage;
  for (const [name, [offset, size]] of Object.entries(manifest)) {
    if (offset + size > raw.length)
      throw Error("Truncated encoder weight: " + name);
    const buffer = device.createBuffer({
      size,
      usage: usage.STORAGE | usage.COPY_DST,
    });
    device.queue.writeBuffer(buffer, 0, raw.subarray(offset, offset + size));
    weights[name] = buffer;
  }
  async function pipeline(name, constants = {}) {
    const source = await fs.readFile(
      new URL(name + ".wgsl", import.meta.url),
      "utf8",
    );
    return device.createComputePipelineAsync({
      label: constants.gelu ? "dense_gelu" : name,
      layout: "auto",
      compute: {
        module: device.createShaderModule({ code: source }),
        entryPoint: "main",
        constants,
      },
    });
  }
  const [embedding, dense, denseGelu, attention, norm, cast] =
    await Promise.all([
      pipeline("embedding"),
      pipeline("dense"),
      pipeline("dense", { gelu: 1 }),
      pipeline("attention"),
      pipeline("layer_norm"),
      pipeline("cast_hidden"),
    ]);
  function prepare(batch, tokens, rows) {
    const allocations = [];
    const steps = [];
    function buffer(size, flags = usage.STORAGE) {
      const result = device.createBuffer({ size, usage: flags });
      allocations.push(result);
      return result;
    }
    function dimensions(inner, columns) {
      const shape = buffer(16, usage.UNIFORM | usage.COPY_DST);
      device.queue.writeBuffer(
        shape,
        0,
        new Uint32Array([rows, inner, columns, tokens]),
      );
      return shape;
    }
    function dispatch(pipeline, buffers, ...grid) {
      const entries = buffers.map((buffer, binding) => ({
        binding,
        resource: { buffer },
      }));
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries,
      });
      steps.push({ pipeline, group, grid });
    }
    const hiddenBytes = rows * 768 * 2;
    const hidden = buffer(hiddenBytes),
      attended = buffer(hiddenBytes);
    const context = buffer(hiddenBytes),
      projected = buffer(hiddenBytes);
    const qkv = buffer(hiddenBytes * 3),
      intermediate = buffer(hiddenBytes * 4);
    const ids = buffer(rows * 4, usage.STORAGE | usage.COPY_DST);
    const positions = buffer(rows * 16, usage.STORAGE | usage.COPY_DST);
    const output = buffer(
      batch * tokens * 768 * 4,
      usage.STORAGE | usage.COPY_SRC,
    );
    const projectionShapes = {
      qkv: dimensions(768, 2304),
      attention: dimensions(768, 768),
      up: dimensions(768, 3072),
      down: dimensions(3072, 768),
    };
    dispatch(embedding, [weights.embedding, ids, hidden], 3, rows);
    for (let layer = 0; layer < 12; layer++) {
      const weight = (name) => weights[layer + "/" + name];
      function project(input, name, result, columns) {
        dispatch(
          name === "up" ? denseGelu : dense,
          [
            input,
            weight(name),
            weight(name + "_bias"),
            result,
            projectionShapes[name],
          ],
          columns / 32,
          Math.ceil(rows / 32),
        );
      }
      function normalize(input, residual, name, result) {
        dispatch(
          norm,
          [
            input,
            residual,
            weight(name + "_scale"),
            weight(name + "_bias"),
            result,
          ],
          rows,
        );
      }
      project(hidden, "qkv", qkv, 2304);
      dispatch(
        attention,
        [qkv, weight("rk"), weight("rq"), weights.buckets, positions, context],
        12,
        rows,
      );
      project(context, "attention", projected, 768);
      normalize(projected, hidden, "post_att", attended);
      project(attended, "up", intermediate, 3072);
      project(intermediate, "down", projected, 768);
      normalize(projected, attended, "post_ff", hidden);
    }
    dispatch(cast, [hidden, output, positions], 3, rows);
    return { batch, tokens, rows, ids, positions, output, steps, allocations };
  }
  let cached;
  return function encode(ids, mask, [batch, tokens]) {
    if (
      tokens > 512 ||
      batch * tokens > device.limits.maxComputeWorkgroupsPerDimension
    ) {
      throw RangeError(
        "Batch exceeds the Vulkan encoder position table or dispatch limit",
      );
    }
    const packed = [],
      positions = [];
    for (let i = 0; i < batch; i++) {
      const first = packed.length;
      for (let j = 0; j < tokens; j++) {
        const index = i * tokens + j;
        if (mask[index]) {
          packed.push(ids[index]);
          positions.push(first, 0, j, index);
        }
      }
      for (let row = first; row < packed.length; row++)
        positions[4 * row + 1] = packed.length - first;
    }
    if (
      cached?.batch !== batch ||
      cached.tokens !== tokens ||
      cached.rows !== packed.length
    ) {
      cached?.allocations.forEach((buffer) => buffer.destroy());
      cached = prepare(batch, tokens, packed.length);
    }
    device.queue.writeBuffer(cached.ids, 0, new Uint32Array(packed));
    device.queue.writeBuffer(cached.positions, 0, new Uint32Array(positions));
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (const { pipeline, group, grid } of cached.steps) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(...grid);
    }
    pass.end();
    device.queue.submit([encoder.finish()]);
    return ort.Tensor.fromGpuBuffer(cached.output, {
      dataType: "float32",
      dims: [batch, tokens, 768],
    });
  };
}
