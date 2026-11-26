// One workgroup computes one (row, label, start, width) logit.
struct Shape { words: u32, labels: u32, features4: u32, widths: u32 }
@group(0) @binding(0) var<storage, read> starts: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> ends: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> logits: array<f32>;
@group(0) @binding(5) var<uniform> shape: Shape;
var<workgroup> partial: array<f32,64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let start = group.x / shape.widths;
    let end = start + group.x % shape.widths;
    let query = group.z * shape.labels + group.y;
    let out = query * shape.words * shape.widths + group.x;
    if (end >= shape.words) {
        if (lane == 0u) { logits[out] = 0.0; }
        return;
    }
    let row = group.z * shape.words;
    var sum = 0.0;
    for (var i = lane; i < shape.features4; i += 64u) {
        let features = max(starts[(row+start)*shape.features4+i] + ends[(row+end)*shape.features4+i], vec4<f32>(0.0));
        sum += dot(features, queries[query*shape.features4+i]);
    }
    partial[lane] = sum;
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        workgroupBarrier();
        if (lane < stride) { partial[lane] += partial[lane+stride]; }
    }
    if (lane == 0u) { logits[out] = partial[0] + bias[query]; }
}
