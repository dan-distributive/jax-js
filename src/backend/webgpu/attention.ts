// Fused scaled-dot-product attention.
//
// For prefill, a workgroup owns a tile of query rows for one or more heads
// that share the same keys and values. Each thread keeps a running maximum,
// normalizer, and output vector while keys and values stream through the tile.

import { calculateGrid, headerWgsl, type ShaderInfo } from "./codegen";
import { DType } from "../../alu";
import { UnsupportedRoutineError } from "../../backend";
import { type AttentionParams, Routine } from "../../routine";

function wgslF32(value: number): string {
  const bits = new Uint32Array(new Float32Array([value]).buffer)[0] ?? 0;
  return `bitcast<f32>(${bits >>> 0}u)`;
}

export function createAttentionShader(
  device: GPUDevice,
  routine: Routine,
): ShaderInfo[] {
  const params = routine.params as AttentionParams;
  const dtype = routine.type.inputDtypes[0];
  if (dtype !== DType.Float32) {
    throw new UnsupportedRoutineError(routine.name, "webgpu");
  }
  const [B, L, N, H] = routine.type.inputShapes[0]!;
  const S = routine.type.inputShapes[1]![1]!;
  const Kv = routine.type.inputShapes[1]![2]!;
  if (H < 1 || Kv < 1 || N % Kv !== 0) {
    throw new UnsupportedRoutineError(routine.name, "webgpu");
  }

  // With the top-left causal mask, a single query can only see key zero.
  if (L === 1 && !params.causal && S >= 256) {
    const split = createSplitAttentionShaders(
      device,
      B,
      S,
      N,
      Kv,
      H,
      params.scale,
    );
    if (split) return split;
  }

  const tiled = createTiledAttentionShader(device, B, L, S, N, Kv, H, params);
  if (tiled) return tiled;

  const storage = device.limits.maxComputeWorkgroupStorageSize;
  let blockKeys = Math.floor(storage / (2 * H * 4));
  blockKeys = Math.max(1, Math.min(32, blockKeys));
  if (2 * blockKeys * H * 4 > storage) {
    throw new UnsupportedRoutineError(routine.name, "webgpu");
  }

  const group = N / Kv;
  // For wide GQA, assign adjacent query heads to the same workgroup so
  // their query rows can share one staging tile for keys and values.
  let headsPerBlock = 1;
  if (H > 64) {
    headsPerBlock = Math.min(group, 4);
    while (group % headsPerBlock !== 0) headsPerBlock--;
  }
  const queryRows = Math.min(
    H > 64 ? 16 : 64,
    Math.floor(device.limits.maxComputeWorkgroupSizeX / headsPerBlock),
    Math.floor(device.limits.maxComputeInvocationsPerWorkgroup / headsPerBlock),
    L,
  );
  const threads = queryRows * headsPerBlock;
  const queryBlocks = Math.ceil(L / queryRows);
  const headBlocks = N / headsPerBlock;
  const workgroups = B * headBlocks * queryBlocks;
  const [gridX, gridY] = calculateGrid(workgroups);
  const tiles = Math.ceil(S / blockKeys);
  const causal = params.causal ? "true" : "false";

  const code = `
${headerWgsl}

@group(0) @binding(0) var<storage, read> query: array<f32>;
@group(0) @binding(1) var<storage, read> key: array<f32>;
@group(0) @binding(2) var<storage, read> value: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;

var<workgroup> ks: array<f32, ${blockKeys * H}>;
var<workgroup> vs: array<f32, ${blockKeys * H}>;

@compute @workgroup_size(${threads})
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let wg_index = i32(wg.y) * ${gridX} + i32(wg.x);
  let in_range = wg_index < ${workgroups};
  let blocks = ${queryBlocks};
  let b = wg_index / (${headBlocks} * blocks);
  let rem = wg_index % (${headBlocks} * blocks);
  let head_origin = (rem / blocks) * ${headsPerBlock};
  let n = head_origin + i32(lid.x) % ${headsPerBlock};
  let q_origin = (rem % blocks) * ${queryRows};
  let q = q_origin + i32(lid.x) / ${headsPerBlock};
  let q_last = min(q_origin + ${queryRows} - 1, ${L} - 1);
  let row_on = in_range && q < ${L};
  let kv = head_origin / ${group};
  let scale = ${wgslF32(params.scale)};

  var qv: array<f32, ${H}>;
  var acc: array<f32, ${H}>;
  var m: f32 = -inf();
  var ell: f32 = 0.0;
  if (row_on) {
    let q_base = ((b * ${L} + q) * ${N} + n) * ${H};
    for (var h: i32 = 0; h < ${H}; h++) {
      qv[h] = query[q_base + h];
      acc[h] = 0.0;
    }
  }

  for (var tile: i32 = 0; tile < ${tiles}; tile++) {
    let tile_start = tile * ${blockKeys};
    // Every lane in the workgroup shares q_last, so leaving the loop here
    // stays in uniform control flow with the barriers below.
    if (${causal} && tile_start > q_last) {
      break;
    }
    let tile_count = min(${blockKeys}, ${S} - tile_start);
    let elems = tile_count * ${H};
    if (in_range) {
      for (var e: i32 = i32(lid.x); e < elems; e = e + ${threads}) {
        let j = e / ${H};
        let h = e % ${H};
        let src = ((b * ${S} + (tile_start + j)) * ${Kv} + kv) * ${H} + h;
        ks[e] = key[src];
        vs[e] = value[src];
      }
    }
    workgroupBarrier();

    if (row_on) {
      for (var j: i32 = 0; j < tile_count; j++) {
        let key_index = tile_start + j;
        if (${causal} && key_index > q) {
          continue;
        }
        let k_base = j * ${H};
        var dot_qk: f32 = 0.0;
        var h: i32 = 0;
        for (; h + 4 <= ${H}; h = h + 4) {
          let q4 = vec4<f32>(qv[h], qv[h + 1], qv[h + 2], qv[h + 3]);
          let k4 = vec4<f32>(ks[k_base + h], ks[k_base + h + 1], ks[k_base + h + 2], ks[k_base + h + 3]);
          dot_qk += dot(q4, k4);
        }
        for (; h < ${H}; h = h + 1) {
          dot_qk += qv[h] * ks[k_base + h];
        }
        let score = dot_qk * scale;
        let m2 = max(m, score);
        let alpha = exp(m - m2);
        let p = exp(score - m2);
        var hh: i32 = 0;
        for (; hh + 4 <= ${H}; hh = hh + 4) {
          let a4 = vec4<f32>(acc[hh], acc[hh + 1], acc[hh + 2], acc[hh + 3]);
          let v4 = vec4<f32>(vs[k_base + hh], vs[k_base + hh + 1], vs[k_base + hh + 2], vs[k_base + hh + 3]);
          let updated = a4 * alpha + v4 * p;
          acc[hh] = updated.x;
          acc[hh + 1] = updated.y;
          acc[hh + 2] = updated.z;
          acc[hh + 3] = updated.w;
        }
        for (; hh < ${H}; hh = hh + 1) {
          acc[hh] = acc[hh] * alpha + p * vs[k_base + hh];
        }
        ell = ell * alpha + p;
        m = m2;
      }
    }
    workgroupBarrier();
  }

  if (row_on) {
    let q_base = ((b * ${L} + q) * ${N} + n) * ${H};
    let inv = 1.0 / ell;
    for (var h: i32 = 0; h < ${H}; h++) {
      result[q_base + h] = select(acc[h] * inv, nan(), ell == 0.0);
    }
  }
}
`;

  return [
    {
      code,
      numInputs: 3,
      numOutputs: 1,
      hasUniform: false,
      passes: [{ grid: [gridX, gridY] }],
    },
  ];
}

// Each workgroup reduces a contiguous chunk of keys. A second dispatch
// combines its unnormalized value sums using the global softmax maximum.
function createSplitAttentionShaders(
  device: GPUDevice,
  batches: number,
  keys: number,
  heads: number,
  kvHeads: number,
  dim: number,
  scale: number,
): ShaderInfo[] | undefined {
  const chunkSize = 64;
  const chunks = Math.ceil(keys / chunkSize);
  const rows = batches * heads;
  const stride = dim + 2;
  const scratchBytes = rows * chunks * stride * 4;
  if (
    scratchBytes > device.limits.maxStorageBufferBindingSize ||
    scratchBytes > device.limits.maxBufferSize
  )
    return;
  const [partialX, partialY] = calculateGrid(rows * chunks);
  const [mergeX, mergeY] = calculateGrid(rows);
  const bindings = `
${headerWgsl}
@group(0) @binding(0) var<storage, read> query: array<f32>;
@group(0) @binding(1) var<storage, read> key: array<f32>;
@group(0) @binding(2) var<storage, read> value: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;
@group(0) @binding(4) var<storage, read_write> partials: array<f32>;
`;

  const partial = `
${bindings}
var<workgroup> weights: array<f32, ${chunkSize}>;

@compute @workgroup_size(${chunkSize})
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let block = wg.y * ${partialX}u + wg.x;
  if (block >= ${rows * chunks}u) { return; }
  let row = block / ${chunks}u;
  let b = row / ${heads}u;
  let kv = (row % ${heads}u) / ${heads / kvHeads}u;
  let start = (block % ${chunks}u) * ${chunkSize}u;
  let count = min(${chunkSize}u, ${keys}u - start);
  if (lane < count) {
    let base = ((b * ${keys}u + start + lane) * ${kvHeads}u + kv) * ${dim}u;
    var score = 0.0;
    for (var h = 0u; h < ${dim}u; h++) {
      score += query[row * ${dim}u + h] * key[base + h];
    }
    weights[lane] = score * ${wgslF32(scale)};
  }
  workgroupBarrier();

  let scratch_base = block * ${stride}u;
  if (lane == 0u) {
    var maximum = -inf();
    for (var j = 0u; j < count; j++) {
      maximum = max(maximum, weights[j]);
    }
    var normalizer = 0.0;
    for (var j = 0u; j < count; j++) {
      let score = weights[j];
      let weight = select(exp(score - maximum), 0.0, score == -inf() && maximum == -inf());
      weights[j] = weight;
      normalizer += weight;
    }
    partials[scratch_base] = maximum;
    partials[scratch_base + 1u] = normalizer;
  }
  workgroupBarrier();

  for (var h = lane; h < ${dim}u; h += ${chunkSize}u) {
    var sum = 0.0;
    for (var j = 0u; j < count; j++) {
      let base = ((b * ${keys}u + start + j) * ${kvHeads}u + kv) * ${dim}u;
      sum += weights[j] * value[base + h];
    }
    partials[scratch_base + 2u + h] = sum;
  }
}
`;

  const merge = `
${bindings}
var<workgroup> maximum: f32;

@compute @workgroup_size(${chunkSize})
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let row = wg.y * ${mergeX}u + wg.x;
  if (row >= ${rows}u) { return; }
  let base = row * ${chunks * stride}u;
  if (lane == 0u) {
    var m = -inf();
    for (var chunk = 0u; chunk < ${chunks}u; chunk++) {
      m = max(m, partials[base + chunk * ${stride}u]);
    }
    maximum = m;
  }
  workgroupBarrier();

  for (var h = lane; h < ${dim}u; h += ${chunkSize}u) {
    var sum = 0.0;
    var normalizer = 0.0;
    for (var chunk = 0u; chunk < ${chunks}u; chunk++) {
      let offset = base + chunk * ${stride}u;
      let factor = exp(partials[offset] - maximum);
      normalizer += factor * partials[offset + 1u];
      sum += factor * partials[offset + 2u + h];
    }
    result[row * ${dim}u + h] = sum / normalizer;
  }
}
`;

  const common = {
    numInputs: 3,
    numOutputs: 1,
    hasUniform: false,
    scratchBytes,
  };
  return [
    { ...common, code: partial, passes: [{ grid: [partialX, partialY] }] },
    { ...common, code: merge, passes: [{ grid: [mergeX, mergeY] }] },
  ];
}

// Cooperative prefill: a workgroup owns `rows` query rows and walks key tiles
// of `keys`. Threads compute a block of the score tile, one lane per row does
// the blockwise online softmax, then each thread accumulates a few rows of one
// vec4 slice of the output. The output is rescaled once per key tile instead
// of once per key, and no thread holds a full head vector in registers.
//
// Tile sizes come from A/B runs at the Qwen3-0.6B shape (16 query heads,
// 8 KV heads, d=128, L=224..512) on a Quadro T1000: 16-key tiles beat 8 and
// 32, 32 query rows beat 16 and tie 64, and sharing K/V tiles between the two
// query heads of a GQA group was slower. Lengths are compiled in: moving them
// to a uniform saved ~50 ms of pipeline compilation per new length but added
// ~0.4 ms to every warm call.
const TILE = { threads: 128, rows: 32, keys: 16 };

function createTiledAttentionShader(
  device: GPUDevice,
  B: number,
  L: number,
  S: number,
  N: number,
  Kv: number,
  H: number,
  params: AttentionParams,
): ShaderInfo[] | undefined {
  const { threads, rows, keys } = TILE;
  const group = N / Kv;
  const H4 = H / 4;
  if (H % 4 !== 0 || threads % H4 !== 0 || H < 96 || H > 128) return;
  if (L < 2) return;
  // Pad shared rows by one vec4 so lanes reading different rows of the same
  // column land in different banks.
  const stride4 = H4 + 1;
  const sStride = keys + 1;
  const storageBytes =
    (rows * stride4 + keys * stride4) * 16 + (rows * sStride + 2 * rows) * 4;
  if (
    storageBytes > device.limits.maxComputeWorkgroupStorageSize ||
    threads > device.limits.maxComputeInvocationsPerWorkgroup ||
    threads > device.limits.maxComputeWorkgroupSizeX
  )
    return;

  const perThread = (rows * keys) / threads;
  const keysPerThread = Math.min(4, perThread);
  const rowsPerThread = perThread / keysPerThread;
  const keyLanes = keys / keysPerThread;
  const outRows = (rows * H4) / threads;
  if (!Number.isInteger(rowsPerThread) || !Number.isInteger(outRows)) return;

  const queryBlocks = Math.ceil(L / rows);
  const workgroups = B * N * queryBlocks;
  const [gridX, gridY] = calculateGrid(workgroups);
  const causal = params.causal;
  const minValue = "-3.4028234663852886e+38";

  const unroll = (n: number, f: (i: number) => string) =>
    Array.from({ length: n }, (_, i) => f(i)).join("\n");

  const code = `
${headerWgsl}

@group(0) @binding(0) var<storage, read> query: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> key: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> value: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> result: array<vec4<f32>>;

var<workgroup> qs: array<vec4<f32>, ${rows * stride4}>;
var<workgroup> kvs: array<vec4<f32>, ${keys * stride4}>;
var<workgroup> ss: array<f32, ${rows * sStride}>;
var<workgroup> alpha: array<f32, ${rows}>;
var<workgroup> denom: array<f32, ${rows}>;

@compute @workgroup_size(${threads})
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) t: u32,
) {
  let wg_index = wg.y * ${gridX}u + wg.x;
  if (wg_index >= ${workgroups}u) { return; }
  // Heavier causal query blocks go first.
  let qb = ${queryBlocks - 1}u - wg_index % ${queryBlocks}u;
  let bn = wg_index / ${queryBlocks}u;
  let n = bn % ${N}u;
  let b = bn / ${N}u;
  let kv = n / ${group}u;
  let q0 = qb * ${rows}u;
  let q_last = min(q0 + ${rows - 1}u, ${L - 1}u);
  let scale = ${wgslF32(params.scale)};

  for (var e = t; e < ${rows * H4}u; e += ${threads}u) {
    let r = e / ${H4}u;
    let h = e % ${H4}u;
    var v = vec4<f32>(0.0);
    if (q0 + r < ${L}u) {
      v = query[((b * ${L}u + q0 + r) * ${N}u + n) * ${H4}u + h] * scale;
    }
    qs[r * ${stride4}u + h] = v;
  }

  // Score block owned by this thread.
  let s_key = t % ${keyLanes}u;
  let s_row = (t / ${keyLanes}u) * ${rowsPerThread}u;
  // Output slice owned by this thread.
  let o_h = t % ${H4}u;
  let o_row = (t / ${H4}u) * ${outRows}u;
${unroll(outRows, (i) => `  var o${i} = vec4<f32>(0.0);`)}
  var m = ${minValue};
  var l = 0.0;

  let end = ${causal ? `min(q_last + 1u, ${S}u)` : `${S}u`};
  for (var k0 = 0u; k0 < end; k0 += ${keys}u) {
    let count = min(${keys}u, ${S}u - k0);
    workgroupBarrier();
    for (var e = t; e < ${keys * H4}u; e += ${threads}u) {
      let j = e / ${H4}u;
      let h = e % ${H4}u;
      var v = vec4<f32>(0.0);
      if (j < count) {
        v = key[((b * ${S}u + k0 + j) * ${Kv}u + kv) * ${H4}u + h];
      }
      kvs[j * ${stride4}u + h] = v;
    }
    workgroupBarrier();

${unroll(rowsPerThread * keysPerThread, (i) => `    var acc${i} = 0.0;`)}
    for (var h = 0u; h < ${H4}u; h++) {
${unroll(rowsPerThread, (r) => `      let qv${r} = qs[(s_row + ${r}u) * ${stride4}u + h];`)}
${unroll(keysPerThread, (c) => `      let kv${c} = kvs[(s_key + ${c * keyLanes}u) * ${stride4}u + h];`)}
${unroll(rowsPerThread * keysPerThread, (i) => `      acc${i} += dot(qv${Math.floor(i / keysPerThread)}, kv${i % keysPerThread});`)}
    }
${unroll(rowsPerThread * keysPerThread, (i) => {
  const r = Math.floor(i / keysPerThread);
  const c = i % keysPerThread;
  const keyExpr = `s_key + ${c * keyLanes}u`;
  const conds = [`${keyExpr} < count`];
  if (causal) conds.push(`k0 + ${keyExpr} <= q0 + s_row + ${r}u`);
  return `    ss[(s_row + ${r}u) * ${sStride}u + ${keyExpr}] = select(${minValue}, acc${i}, ${conds.join(" && ")});`;
})}
    workgroupBarrier();

    // Values reuse the key tile while one lane per row runs the softmax.
    for (var e = t; e < ${keys * H4}u; e += ${threads}u) {
      let j = e / ${H4}u;
      let h = e % ${H4}u;
      var v = vec4<f32>(0.0);
      if (j < count) {
        v = value[((b * ${S}u + k0 + j) * ${Kv}u + kv) * ${H4}u + h];
      }
      kvs[j * ${stride4}u + h] = v;
    }
    if (t < ${rows}u) {
      let base = t * ${sStride}u;
      var tile_max = ${minValue};
      for (var j = 0u; j < ${keys}u; j++) {
        tile_max = max(tile_max, ss[base + j]);
      }
      let m2 = max(m, tile_max);
      let a = exp(m - m2);
      var sum = 0.0;
      for (var j = 0u; j < ${keys}u; j++) {
        let p = exp(ss[base + j] - m2);
        ss[base + j] = p;
        sum += p;
      }
      l = l * a + sum;
      m = m2;
      alpha[t] = a;
    }
    workgroupBarrier();

${unroll(outRows, (i) => `    o${i} *= alpha[o_row + ${i}u];`)}
    for (var j = 0u; j < ${keys}u; j++) {
      let v = kvs[j * ${stride4}u + o_h];
${unroll(outRows, (i) => `      o${i} += v * ss[(o_row + ${i}u) * ${sStride}u + j];`)}
    }
  }

  if (t < ${rows}u) {
    denom[t] = l;
  }
  workgroupBarrier();
${unroll(
  outRows,
  (i) => `  if (q0 + o_row + ${i}u < ${L}u) {
    result[((b * ${L}u + q0 + o_row + ${i}u) * ${N}u + n) * ${H4}u + o_h] = o${i} / denom[o_row + ${i}u];
  }`,
)}
}
`;

  return [
    {
      code,
      numInputs: 3,
      numOutputs: 1,
      hasUniform: false,
      passes: [{ grid: [gridX, gridY] }],
    },
  ];
}
