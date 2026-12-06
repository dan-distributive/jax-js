import {
  blockUntilReady,
  defaultDevice,
  init,
  jit,
  nn,
  numpy as np,
  random,
} from "@jax-js/jax";
import { test } from "vitest";

const devices = await init("webgpu");

const cases = [
  { name: "prefill L=128 h=8 d=64", L: 128, S: 128, N: 8, Kv: 8, H: 64 },
  { name: "prefill L=256 h=8 d=64", L: 256, S: 256, N: 8, Kv: 8, H: 64 },
  { name: "prefill L=384 h=8 d=64", L: 384, S: 384, N: 8, Kv: 8, H: 64 },
  { name: "prefill L=512 h=8 d=64", L: 512, S: 512, N: 8, Kv: 8, H: 64 },
  { name: "prefill L=1024 h=8 d=64", L: 1024, S: 1024, N: 8, Kv: 8, H: 64 },
  {
    name: "prefill L=512 gqa n=4 kv=1 d=256",
    L: 512,
    S: 512,
    N: 4,
    Kv: 1,
    H: 256,
  },
  {
    name: "prefill L=1024 gqa n=4 kv=1 d=256",
    L: 1024,
    S: 1024,
    N: 4,
    Kv: 1,
    H: 256,
  },
  // Qwen3-0.6B frozen-layer prefill buckets: 16 query heads, 8 KV heads.
  ...[224, 256, 288, 320, 352, 384, 416, 448, 480, 512].map((L) => ({
    name: `qwen3 L=${L} gqa n=16 kv=8 d=128`,
    L,
    S: L,
    N: 16,
    Kv: 8,
    H: 128,
  })),
  { name: "prefill L=512 h=8 d=128", L: 512, S: 512, N: 8, Kv: 8, H: 128 },
  { name: "decode L=1 S=1024 h=8 d=64", L: 1, S: 1024, N: 8, Kv: 8, H: 64 },
  { name: "decode L=1 S=2048 h=8 d=64", L: 1, S: 2048, N: 8, Kv: 8, H: 64 },
  {
    name: "full-cache decode S=1024",
    L: 1,
    S: 1024,
    N: 8,
    Kv: 8,
    H: 64,
    isCausal: false,
  },
  {
    name: "full-cache decode S=2048",
    L: 1,
    S: 2048,
    N: 8,
    Kv: 8,
    H: 64,
    isCausal: false,
  },
  {
    name: "batched GQA decode S=1025",
    B: 2,
    L: 1,
    S: 1025,
    N: 8,
    Kv: 2,
    H: 63,
    isCausal: false,
  },
] as const;

const implementations = ["score-matrix", "fused", "auto"] as const;
const compiled = {
  causal: compile(true),
  full: compile(false),
};

function compile(isCausal: boolean) {
  return implementations.map((implementation) =>
    jit((q: np.Array, k: np.Array, v: np.Array) =>
      nn.dotProductAttention(q, k, v, { isCausal, implementation }),
    ),
  );
}

function percentile(samples: number[], p: number) {
  return samples[Math.round(p * (samples.length - 1))]!;
}

test.skipIf(!devices.includes("webgpu"))(
  "webgpu attention implementations agree and report synchronized timings",
  async () => {
    defaultDevice("webgpu");

    const exactGqa = jit((q: np.Array, k: np.Array, v: np.Array) =>
      nn.dotProductAttention(q, k, v, { implementation: "fused" }),
    );
    const gqa = await exactGqa(
      np.zeros([1, 1, 4, 1]),
      np.zeros([1, 1, 2, 1]),
      np.array([[[[10], [20]]]]),
    ).jsAsync();
    if (JSON.stringify(gqa) !== JSON.stringify([[[[10], [10], [20], [20]]]])) {
      throw new Error(`gqa mismatch ${JSON.stringify(gqa)}`);
    }

    const rows: string[] = [];
    for (const spec of cases) {
      const { L, S, N, Kv, H } = spec;
      const B = "B" in spec ? spec.B : 1;
      const fns =
        "isCausal" in spec && !spec.isCausal ? compiled.full : compiled.causal;
      const q = random.normal(random.key(0), [B, L, N, H]);
      const k = random.normal(random.key(1), [B, S, Kv, H]);
      const v = random.normal(random.key(2), [B, S, Kv, H]);
      await blockUntilReady([q, k, v]);

      try {
        const reference = fns[0](q.ref, k.ref, v.ref);
        try {
          for (const [i, fn] of fns.entries()) {
            if (i === 0) continue;
            const got = fn(q.ref, k.ref, v.ref);
            const err = (await np
              .abs(got.sub(reference.ref))
              .max()
              .jsAsync()) as number;
            if (!(err <= 1e-3)) {
              throw new Error(
                `${spec.name} ${implementations[i]} max abs err ${err}`,
              );
            }
          }
        } finally {
          reference.dispose();
        }

        const samples: number[][] = fns.map(() => []);
        // Rotate the order each round to distribute warm-up and clock drift.
        for (let round = -3; round < 21; round++) {
          for (let offset = 0; offset < fns.length; offset++) {
            const i = (round + offset + fns.length) % fns.length;
            const start = performance.now();
            const y = fns[i](q.ref, k.ref, v.ref);
            await y.blockUntilReady();
            const elapsed = performance.now() - start;
            y.dispose();
            if (round >= 0) samples[i].push(elapsed);
          }
        }
        const flops = 4 * B * L * S * N * H;
        const timings = samples.map((values, i) => {
          values.sort((a, b) => a - b);
          const median = percentile(values, 0.5);
          const low = percentile(values, 0.1);
          const high = percentile(values, 0.9);
          return (
            `${implementations[i]} ${median.toFixed(2)} ms [${low.toFixed(2)}, ${high.toFixed(2)}] ` +
            `(${(flops / median / 1e6).toFixed(1)} GFLOP/s)`
          );
        });
        rows.push(`${spec.name.padEnd(36)} ${timings.join("  ")}`);
      } finally {
        q.dispose();
        k.dispose();
        v.dispose();
      }
    }

    console.log(
      "\nWebGPU attention, f32, JIT. Median [p10, p90]. Full-rectangle FLOP counts.\n" +
        rows.join("\n"),
    );
  },
  180_000,
);
