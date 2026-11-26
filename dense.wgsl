enable f16;

// The model widths are multiples of 32. Only the final tile of token rows can be partial.
struct Shape { rows: u32, inner: u32, cols: u32, seq: u32 }
@group(0) @binding(0) var<storage, read> a: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> b: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4<f16>>;
@group(0) @binding(4) var<uniform> u: Shape;
override gelu: bool = false;

fn activate(value: vec4<f16>) -> vec4<f16> {
    if (!gelu) { return value; }
    let x = vec4f(value);
    let z = abs(x) * inverseSqrt(2.0);
    let t = 1.0 / (1.0 + 0.3275911 * z);
    // Abramowitz and Stegun 7.1.26 for erf, evaluated in FP32.
    let poly = ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t;
    return vec4<f16>(0.5 * x * (1.0 + sign(x) * (1.0 - poly * exp(-z*z))));
}
var<workgroup> a_tile: array<vec4<f16>, 128>;
var<workgroup> b_tile: array<vec4<f16>, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3u,
        @builtin(local_invocation_index) lane: u32) {
    let row_base = group.y*32u;
    let col_base = group.x*8u;
    let x = lane % 8u;
    let y = lane / 8u;
    let row = row_base + y;
    let col = col_base + x;
    var top = vec4<f16>(0);
    var bottom = vec4<f16>(0);
    for (var k = 0u; k < u.inner; k += 16u) {
        let ai = k / 4u + lane % 4u;
        let bi = k + lane / 8u;
        let input_row = min(row_base + lane / 4u, u.rows - 1u);
        a_tile[lane] = a[input_row * (u.inner / 4u) + ai];
        b_tile[lane] = b[bi * (u.cols / 4u) + col];
        workgroupBarrier();
        for (var j = 0u; j < 4u; j++) {
            let at = a_tile[y*4u+j];
            let ab = a_tile[(y+16u)*4u+j];
            let b0 = b_tile[32u*j+x];
            let b1 = b_tile[32u*j+8u+x];
            let b2 = b_tile[32u*j+16u+x];
            let b3 = b_tile[32u*j+24u+x];
            top += at.x*b0; top += at.y*b1; top += at.z*b2; top += at.w*b3;
            bottom += ab.x*b0; bottom += ab.y*b1; bottom += ab.z*b2; bottom += ab.w*b3;
        }
        workgroupBarrier();
    }
    let base = row*(u.cols/4u) + col;
    if(row < u.rows) { output[base] = activate(top + bias[col]); }
    if(row+16u < u.rows) { output[base+16u*(u.cols/4u)] = activate(bottom + bias[col]); }
}
