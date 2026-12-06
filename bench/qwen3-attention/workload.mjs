// Qwen3-0.6B attention workload: B=1, causal f32, 16 query heads, 8 KV heads,
// head dim 128, L = 224..512 step 32. Runs in the browser page.
//
// Implementations are "<kind>@<lib>" where kind is score | flash | fused and
// lib is a directory under ./libs (each a separate jax-js build, so kernel
// variants can be A/B tested in one session against identical inputs).

const heads = 16;
const kvHeads = 8;
const dim = 128;
const allSizes = [224, 256, 288, 320, 352, 384, 416, 448, 480, 512];

function normalish(length, seed) {
  const out = new Float32Array(length);
  let state = seed;
  for (let i = 0; i < length; i += 2) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const r = Math.sqrt(-2 * Math.log((state + 1) / 4294967297));
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const angle = (2 * Math.PI * state) / 4294967296;
    out[i] = r * Math.cos(angle);
    out[i + 1] = r * Math.sin(angle);
  }
  return out;
}

// Dan's frozen-layer expression: repeat K/V per group, explicit matmul,
// additive causal mask, softmax, matmul.
function scoreMatrix(lib, q, k, v, mask, length) {
  const np = lib.numpy;
  const repeat = (arr) =>
    np
      .broadcastTo(np.expandDims(arr, 1), [kvHeads, 2, length, dim])
      .reshape([heads, length, dim]);
  q = q.transpose([1, 0, 2]);
  k = repeat(k.transpose([1, 0, 2])).transpose([0, 2, 1]);
  v = repeat(v.transpose([1, 0, 2]));
  const scores = np
    .matmul(q, k)
    .mul(1 / Math.sqrt(dim))
    .add(mask);
  return np.matmul(lib.nn.softmax(scores, -1), v).transpose([1, 0, 2]);
}

const libs = new Map();
async function loadLib(name) {
  if (libs.has(name)) return libs.get(name);
  const lib = await import(/* @vite-ignore */ `/libs/${name}/index.js`);
  const devices = await lib.init("webgpu");
  if (!devices.includes("webgpu"))
    throw new Error("WebGPU backend unavailable");
  lib.defaultDevice("webgpu");
  libs.set(name, lib);
  return lib;
}

function makeCase(spec, lib) {
  const [kind] = spec.split("@");
  if (kind === "noop") {
    const f = lib.jit((q) => q.add(1));
    return { lib, call: (a) => f(a[0].ref), mask: false };
  }
  if (kind === "score") {
    const f = lib.jit((q, k, v, mask) =>
      scoreMatrix(lib, q, k, v, mask, q.shape[0]),
    );
    return {
      lib,
      call: (a, mask) => f(...a.map((x) => x.ref), mask.ref),
      mask: true,
    };
  }
  const implementation = kind === "flash" ? "flash" : "fused";
  const f = lib.jit((q, k, v) =>
    lib.nn.dotProductAttention(q, k, v, { implementation, isCausal: true }),
  );
  return { lib, call: (a) => f(...a.map((x) => x.ref)), mask: false };
}

function inputs(lib, raw, length) {
  return raw.map((data, i) =>
    lib.numpy.array(data).reshape([length, i === 0 ? heads : kvHeads, dim]),
  );
}

function maskFor(lib, length) {
  const maskData = new Float32Array(length * length);
  for (let i = 0; i < length; i++)
    maskData.fill(-1e9, i * length + i + 1, (i + 1) * length);
  return lib.numpy.array(maskData).reshape([length, length]);
}

function stats(s) {
  s = [...s].sort((a, b) => a - b);
  const at = (p) => s[Math.round(p * (s.length - 1))];
  return { median: at(0.5), p10: at(0.1), p90: at(0.9) };
}

async function adapterInfo() {
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: "high-performance",
  });
  if (!adapter || adapter.info.isFallbackAdapter)
    throw new Error("no hardware adapter");
  return {
    vendor: adapter.info.vendor,
    arch: adapter.info.architecture,
    description: adapter.info.description,
  };
}

// Warm throughput. The first spec is the reference for max abs error.
export async function warm({
  specs,
  sizes = allSizes,
  samples = 31,
  warmups = 3,
  reps = 1,
}) {
  const info = await adapterInfo();
  console.log(JSON.stringify(info));
  const cases = [];
  for (const spec of specs)
    cases.push(makeCase(spec, await loadLib(spec.split("@")[1])));
  const rows = [];
  for (const length of sizes) {
    const raw = [
      normalish(length * heads * dim, 19),
      normalish(length * kvHeads * dim, 31),
      normalish(length * kvHeads * dim, 47),
    ];
    const bound = cases.map((c) => {
      const a = inputs(c.lib, raw, length);
      const m = c.mask ? maskFor(c.lib, length) : null;
      return { a, m, run: () => c.call(a, m) };
    });
    const owned = bound.flatMap((b) => [...b.a, ...(b.m ? [b.m] : [])]);
    await Promise.all(owned.map((x) => x.blockUntilReady()));
    const outputs = [];
    for (const b of bound) {
      const y = b.run();
      outputs.push(await y.data());
    }
    const errs = outputs.map((out) => {
      let err = 0;
      for (let i = 0; i < out.length; i++)
        err = Math.max(err, Math.abs(out[i] - outputs[0][i]));
      return err;
    });
    const times = bound.map(() => []);
    for (let round = -warmups; round < samples; round++) {
      for (let j = 0; j < bound.length; j++) {
        const i = (((round + j) % bound.length) + bound.length) % bound.length;
        // reps > 1 queues several calls and synchronizes once, which
        // amortizes the fixed submit/readback latency (throughput mode).
        const start = performance.now();
        const ys = [];
        for (let r = 0; r < reps; r++) ys.push(bound[i].run());
        await Promise.all(ys.map((y) => y.blockUntilReady()));
        const elapsed = (performance.now() - start) / reps;
        for (const y of ys) y.dispose();
        if (round >= 0) times[i].push(elapsed);
      }
    }
    const row = { length, errs, warm: times.map(stats) };
    console.log(JSON.stringify(row));
    rows.push(row);
    for (const x of owned) x.dispose();
  }
  return { info, specs, reps, rows };
}

// First use: a single implementation in a fresh browser. The first bucket
// includes shader compilation and pipeline creation for that library; later
// buckets show the cost of a new sequence length in a warm session.
export async function cold({ spec, sizes = allSizes }) {
  const info = await adapterInfo();
  const c = makeCase(spec, await loadLib(spec.split("@")[1]));
  const rows = [];
  for (const length of sizes) {
    const raw = [
      normalish(length * heads * dim, 19),
      normalish(length * kvHeads * dim, 31),
      normalish(length * kvHeads * dim, 47),
    ];
    const a = inputs(c.lib, raw, length);
    const m = c.mask ? maskFor(c.lib, length) : null;
    await Promise.all(
      [...a, ...(m ? [m] : [])].map((x) => x.blockUntilReady()),
    );
    const t = [];
    for (let i = 0; i < 2; i++) {
      const start = performance.now();
      const y = c.call(a, m);
      await y.blockUntilReady();
      t.push(performance.now() - start);
      y.dispose();
    }
    rows.push({ length, first: t[0], second: t[1] });
    for (const x of [...a, ...(m ? [m] : [])]) x.dispose();
  }
  return { info, spec, rows };
}
