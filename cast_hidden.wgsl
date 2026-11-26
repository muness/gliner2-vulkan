enable f16;
override vectors: u32 = 192u;
@group(0) @binding(0) var<storage,read> hidden: array<vec4<f16>>;
@group(0) @binding(1) var<storage,read_write> output: array<vec4f>;

@group(0) @binding(2) var<storage,read> positions: array<vec4u>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let index = group.y * vectors + group.x * 64u + lane;
    output[positions[group.y].w * vectors + group.x * 64u + lane] = vec4f(hidden[index]);
}
