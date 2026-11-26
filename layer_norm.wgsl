enable f16;

enable subgroups;
override vectors: u32 = 192u;
const lanes = 64u;
@group(0) @binding(0) var<storage, read> projected: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> residual: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> scale: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> output: array<vec4<f16>>;
var<workgroup> partial: array<vec2f, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32,
        @builtin(subgroup_invocation_id) sublane: u32, @builtin(subgroup_size) width: u32) {
    let row = group.x * vectors;
    var values: array<vec4f, 4>;
    var sums = vec2f(0);
    for (var j = 0u; j < vectors / lanes; j++) {
        let index = row + lane + j * 64u;
        let value = vec4f(projected[index] + residual[index]);
        values[j] = value;
        sums += vec2f(dot(value, vec4f(1)), dot(value, value));
    }
    sums = subgroupAdd(sums);
    if (sublane == 0u) { partial[lane / width] = sums; }
    workgroupBarrier();
    sums = vec2f(0);
    for (var j = 0u; j < 64u / width; j++) { sums += partial[j]; }
    let mean = sums.x / f32(vectors * 4u);
    let inv_std = inverseSqrt(max(sums.y / f32(vectors * 4u) - mean * mean, 0.0) + 1e-7);
    for (var j = 0u; j < vectors / lanes; j++) {
        let col = lane + j * 64u;
        output[row + col] = vec4<f16>((values[j] - mean) * inv_std * vec4f(scale[col]) + vec4f(bias[col]));
    }
}
