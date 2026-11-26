enable f16;
override vectors: u32 = 192u;
@group(0) @binding(0) var<storage,read> embedding: array<vec4<f16>>;
@group(0) @binding(1) var<storage,read> ids: array<u32>;
@group(0) @binding(2) var<storage,read_write> hidden: array<vec4<f16>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let row = group.y;
    let column = group.x * 64u + lane;
    hidden[row * vectors + column] = embedding[ids[row] * vectors + column];
}
