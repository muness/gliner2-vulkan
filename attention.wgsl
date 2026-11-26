enable f16;
enable subgroups;
override heads: u32 = 12u;

// One workgroup scores one query in one head. Sixteen lanes share the 64 features.
@group(0) @binding(0) var<storage, read> qkv: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> relative_keys: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> relative_queries: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> buckets: array<i32>;
// Each row supplies its sequence start, active length, original position and padded index.
@group(0) @binding(4) var<storage, read> positions: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> output: array<vec4<f16>>;
var<workgroup> scores: array<f32, 512>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32,
        @builtin(subgroup_invocation_id) sublane: u32, @builtin(subgroup_size) width: u32) {
    let head = group.x;
    let row = group.y;
    let position = positions[row];
    let length = position.y;
    let feature = sublane % 16u;
    let query = vec4f(qkv[(row * (3u * heads) + head) * 16u + feature]);
    for (var block = 0u; block < length; block += 4u) {
        let j = block + lane / 16u;
        let other = position.x + min(j, length - 1u);
        let key = vec4f(qkv[(other * (3u * heads) + heads + head) * 16u + feature]);
        let distance = buckets[position.z * 512u + positions[other].z];
        let relative = (head * 512u + u32(clamp(256 + distance, 0, 511))) * 16u + feature;
        var score = dot(query, key) + dot(query, vec4f(relative_keys[relative]))
                                    + dot(key, vec4f(relative_queries[relative]));
        score += subgroupShuffleXor(score, 1u);
        score += subgroupShuffleXor(score, 2u);
        score += subgroupShuffleXor(score, 4u);
        score += subgroupShuffleXor(score, 8u);
        if (feature == 0u && j < length) { scores[j] = score * inverseSqrt(192.0); }
    }
    workgroupBarrier();
    var peak = -65504.0;
    for (var j = sublane; j < length; j += width) { peak = max(peak, scores[j]); }
    peak = subgroupMax(peak);
    var total = 0.0;
    for (var j = sublane; j < length; j += width) { total += exp(scores[j] - peak); }
    total = subgroupAdd(total);
    workgroupBarrier();
    for (var j = lane; j < length; j += 64u) { scores[j] = exp(scores[j] - peak) / total; }
    workgroupBarrier();
    if (lane < 16u) {
        var context = vec4f(0);
        for (var j = 0u; j < length; j++) {
            let value = ((position.x + j) * (3u * heads) + 2u * heads + head) * 16u + lane;
            context += scores[j] * vec4f(qkv[value]);
        }
        output[(row * heads + head) * 16u + lane] = vec4<f16>(context);
    }
}
