# Qwen3-0.6B attention benchmark (WebGPU)

Three-way comparison for the frozen-layer attention shape of Qwen3-0.6B: batch 1, causal f32, 16
query heads, 8 KV heads, head dim 128, L = 224..512 in steps of 32.

- `score@<lib>`: Dan Desjardins' frozen-layer expression (repeat K/V, matmul, additive mask,
  softmax, matmul), run on that library build.
- `flash@<lib>`: `nn.dotProductAttention(..., { implementation: "flash" })` from Eric Zhang's FA2
  branch (commit `2602c966`).
- `fused@<lib>`: `nn.dotProductAttention(..., { implementation: "fused" })`.

Each `<lib>` is a directory under `libs/` holding a built `dist/`, so several builds (kernel
variants, FA2) load side by side in one page against identical inputs.

```sh
pnpm build && mkdir -p libs && cp -r ../../dist libs/local
# FA2: check out dan-distributive/jax-js at 2602c966, build, then
cp -r /path/to/fa2/dist libs/fa2

# Latency: one synchronized call per sample (3 warmup rounds, 31 samples,
# rotating order).
./run.sh results/lat.json warm '{"specs":["score@local","flash@fa2","fused@local"]}'
# Throughput: 10 queued calls per sample, all synchronized, time / 10.
./run.sh results/tp.json warm '{"specs":["flash@fa2","fused@local"],"reps":10}'
# First use in a fresh browser; disable the NVIDIA driver's shader disk cache
# or later sessions reuse earlier compilations.
__GL_SHADER_DISK_CACHE=0 ./run.sh results/cold.json cold '{"spec":"fused@local"}'
node table.mjs results/lat.json
```

Notes:

- Latency on the Quadro T1000 has a ~3 ms synchronization floor, so use throughput mode to compare
  kernels.
- Keep throughput sessions to two libraries. With three or more jax-js instances (separate GPU
  devices) in one page, the score path returned wrong results at L >= 480 in throughput mode. This
  was not reproduced with two.
- Chrome needs Vulkan WebGPU (`CHROME` overrides the executable path).
