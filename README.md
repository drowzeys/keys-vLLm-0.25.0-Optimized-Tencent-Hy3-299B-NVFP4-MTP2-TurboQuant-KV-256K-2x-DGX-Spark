# Tencent Hy3 299B (NVFP4) on 2× DGX Spark — vLLM 0.25 nightly, MTP UNLOCKED on stock upstream

Serving recipe and measured benchmarks for
**[0xSero/Hy3-299B-NVFP4](https://huggingface.co/0xSero/Hy3-299B-NVFP4)**
(compressed-tensors `nvfp4-pack-quantized`, 158 GB — Tencent Hy3, 295B MoE / 21B active)
on **2× NVIDIA DGX Spark (GB10, sm_121a, 128 GB unified each)** at tensor-parallel 2, running the
**completely stock `vllm/vllm-openai:nightly-aarch64` image** (vLLM 0.25 line) — no custom image build.

**The headline: MTP speculative decoding finally works on the upstream stack.** Every prior attempt
(nvcr 26.06, eugr playbook image) produced either corrupt output ("343343…") or an engine hang within
the first requests. The fix is one flag nobody had connected to it:

```
--kv-cache-dtype-skip-layers 80
```

TurboQuant KV quantization corrupts the **MTP draft layer's** cache (layer 80). The draft head then
emits invalid token ids — a hung request dumps `scheduled_spec_decode_tokens=[-1, -1]` — and the
engine dies with `RPC call to sample_tokens timed out`. Exempting the single draft layer from
turboquant (its KV stays bf16; the 80 main layers stay k8v4-quantized) makes MTP coherent and
stable **for short/medium-form serving** with negligible KV-pool cost.

> **⚠️ KNOWN LIMIT (found in production hours after publishing):** the fix holds for
> short/medium requests (all 4×512-token stability runs + a 20-item eval passed), but a
> **long agent-coding session (24.6K-token context, 2,634 tokens into the generation) re-triggered
> the `[-1, -1]` draft corruption** and killed the engine the same way. There is a second,
> context/generation-depth-dependent trigger somewhere in the turboquant×MTP interaction that
> `skip-layers 80` does not cover. **For agent/long-form workloads run `SPEC=none`** (the
> launcher's stability config); MTP k=2 remains fine for
> chat-length traffic. Numbers in this README are unaffected (measured configs as stated).

### Root cause isolated: it's the TurboQuant KV append, not the scheduler

Discriminating A/B on the same checkpoint and draft (eugr/spark-vllm playbook-lineage image),
isolating the two suspects:

| KV dtype | MTP k=2 | C1 tok/s | Acceptance | Output |
|---|---|---|---|---|
| turboquant_k8v4 | off | 23.0 | n/a | coherent (standing config) |
| fp8 | **on** | 13–15 (@160K ctx) | healthy | **fully coherent** |
| turboquant_k8v4 | **on** | **30.4–33.6** | healthy (1.96 mean len / 48%) | **corrupt** |

Same MRV2 scheduler in all three rows — only the KV dtype flips coherence. The corruption lives in
the **turboquant KV cache append/read path when a spec-decode draft layer is in the loop**, at the
kernel level (acceptance telemetry stays healthy while the emitted tokens go invalid, so the damage
is in the cached values, not the proposal logic). The 30+ tok/s prize is real and reachable if the
turboquant append for draft layers gets fixed upstream; until then the ladder is:
turboquant no-MTP (23, stable) > fp8+MTP (~14, coherent) > turboquant+MTP (30+, corrupt).

**Stability config verified in production (2026-07-08):** after the long-form crash, the standing
serve was relaunched as `SPEC=none` + turboquant_k8v4 + `skip-layers 80`, 256K ctx, seqs 4 —
330,816-token KV pool, coherence and structured `hy_v3` tool calls re-verified. That is the
launcher's default profile.

![Build evolution](charts/build-evolution.png)

## Measured (2× GB10, TP=2, temp 0, warm engine)

| Metric | This build (0.25 nightly, MTP k=2, eager) | Prev standing (nvcr 26.06, graphs, **no MTP**) |
|---|---|---|
| C1 decode, essay prompts (512 tok ×3) | 19.1 / 19.4 / 19.6 tok/s | 22.2 / 22.3 / 22.4 |
| C1 decode, technical prompts (512 tok ×4) | **22.0 – 23.6 tok/s** | — |
| C2 / C4 aggregate | 31.1 (15.6/req) / 44.3 (11.1/req) | 32.3 / 45.7 |
| TTFT 6K-tok prefill | **4.0 s** | 5.6 s |
| TTFT 18–24K-tok prefill | **14.2 s @ 24K** | 15.7 s @ 18K |
| Prefix cache (repeated system prompt) | 45% TTFT cut | 52% |
| KV pool @ 256K max ctx, GMU 0.85 | 295,872 tokens | 300,544 |
| MTP acceptance | 32% (prose) – 47% (technical), mean len 1.63–1.95 | n/a |
| Quick eval (20-item math/code/logic) | **19/20 = 0.95** ¹ | — |
| Tool calls (`hy_v3` parser, stock) | ✓ structured `tool_calls` | ✓ (needed parser mods pre-0.25) |

¹ Sole miss: 3-digit mental multiplication (847×293 → off by 82 on the final carry). All code,
logic, and word-problem items pass. The same greedy request on the no-MTP nvcr build lands the
multiplication — small logit perturbations from the quantized stack flip near-tie digit tokens;
nothing resembling corruption.

**Read of the A/B**: single-stream throughput is at parity on technical content and ~10-13% behind on
prose (acceptance-dependent), while prefill/TTFT is consistently **faster**, and — the actual win —
the whole thing runs on the **unmodified upstream nightly** with MTP live, instead of an nvcr image
with three hand-patched files and no working spec decode.

![Concurrency](charts/concurrency.png)
![MTP acceptance](charts/mtp-acceptance.png)
![Stability](charts/stability.png)

## Step-by-step

### 0. Requirements

- 2× DGX Spark (GB10) with a fast link between them (we use a 200G RoCE fabric; NCCL over the
  `enp1s0f1np1` interface, IB GID 3 — adjust `IF`/`HCA` in the launcher to your fabric)
- Docker with NVIDIA runtime on both nodes
- `vllm/vllm-openai:nightly-aarch64` pulled on both (tested: image `a23d8ade4ae3`, 2026-07-08,
  vLLM `0.23.1rc1.dev925+g2afa3f7e9` post-0.25rc1 master)
- The checkpoint in the HF cache on **both** nodes (158 GB):
  `hf download 0xSero/Hy3-299B-NVFP4`

### 1. Launch

```bash
# on the worker node (rank 1) FIRST:
bash scripts/hy3-025-serve.sh 1
# then on the head node (rank 0, serves OpenAI API on :8000):
bash scripts/hy3-025-serve.sh 0
```

Load takes ~13 min (44 s weight streaming + marlin repack + warmup). Knobs (env):
`SPEC=mtp|none|ngram`, `SPEC_TOKENS=2`, `SKIP_LAYERS=80`, `SEQS=4`, `MAXLEN=262144`,
`KVD=turboquant_k8v4`, `EAGER=1`, `MRV2=1`, `MOE=` (kernel backend override).

### 2. What the launcher patches inside the container (and why)

All fixes are applied in-container at launch — the image itself stays stock:

1. **The layering trick** (still required on 0.25): `gc.collect()` + `torch.cuda.empty_cache()`
   appended per-layer to `process_weights_after_loading` in
   `compressed_tensors_moe_w4a4_nvfp4.py`. The 0.25 refactor moved the function — the new anchor is
   `self.moe_kernel.fused_experts.process_weights_after_loading(layer)`. Without it, the marlin
   repack's allocator-cached transients exhaust 128 GB unified memory.
2. **`HYV3SharedHead` quant fix** ([vllm#47792](https://github.com/vllm-project/vllm/pull/47792)
   family, still open): the draft head's `ParallelLMHead` must get `quant_config=None` —
   the checkpoint keeps it BF16 but modelopt's ignore-list prefix doesn't match the draft path.
3. **`eh_proj` quant fix**: the 0xSero checkpoint's draft-layer `eh_proj` **is quantized**
   (`weight_global_scale` keys); upstream's plain `nn.Linear` can't load it → swapped to
   `ReplicatedLinear(quant_config=...)`. (Rank 1 dies with
   `KeyError: 'model.layers.80.eh_proj.weight_global_scale'` without this.)

Dropped relative to the 0.24/nvcr era (fixed upstream): hy_v3 parser overlays
([#47192](https://github.com/vllm-project/vllm/pull/47192)), fp32 expert-bias sed
([#47797](https://github.com/vllm-project/vllm/pull/47797)) — the launcher verifies both at startup.

### 3. Flags that matter

| Flag | Why |
|---|---|
| `--kv-cache-dtype turboquant_k8v4` | sub-8-bit KV that runs on sm_121a; 256K ctx fits at GMU 0.85 |
| `--kv-cache-dtype-skip-layers 80` | **the MTP unlock** — see above |
| `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'` | MTP k=2 |
| `VLLM_USE_V2_MODEL_RUNNER=1` | MRV2 — required for the 0.25 spec-decode stack + the turboquant shape fix ([#47609](https://github.com/vllm-project/vllm/pull/47609)) |
| `--enforce-eager` | **mandatory**: marlin MoE + CUDA graphs livelocks sm_121a (node needs a power cycle) |
| `--gpu-memory-utilization 0.85` | house rule for 128 GB unified GB10 — higher values OOM-livelock the node |
| `--block-size 64`, `--max-num-batched-tokens 8192` | as measured |

### 4. MoE backend matrix (sm_121a, this checkpoint) — don't burn time re-testing

| `moe_backend` | Result |
|---|---|
| `auto` → **MARLIN** | ✅ the working one (weight-only FP4 via marlin; eager mandatory) |
| `flashinfer_b12x` | ❌ loads weights, then the CuteDSL conversion exhausts 121 GB usable/node ~8 min in — even with the layering trick |
| `flashinfer_cutlass` | ❌ instant clean reject: `does not support quantization scheme QuantKey(u8, scale(f8e4m3fn, static, …))` |

Consequence: CUDA graphs stay off until upstream gives this checkpoint a non-marlin backend —
that (or a kernel-level turboquant draft-layer fix) is the path past ~23 tok/s single-stream.

### 5. Operational guardrails (unified-memory Sparks)

- The launcher refuses to start with <95 GB `MemAvailable` (GB10 reclaims killed-container memory
  *slowly* — launching into a stale reclaim is how you kernel-OOM both nodes).
- Run a watchdog that `docker kill`s the serve at <4 GB `MemAvailable` — a kernel OOM on these
  boxes can livelock the node past SSH into a physical power cycle.

## Bench / eval reproduction

`bench/hy3-025-fullbench.py` (C1/C2/C4, TTFT, prefix cache, tool calls, MTP acceptance from
`/metrics`) and `bench/hy3-025-quickeval.py` (the 20-item quick eval). Raw output in
`bench/results.txt`.

## Credits

- **[vLLM](https://github.com/vllm-project/vllm)** — the 0.25 line upstreamed nearly everything this
  build needed (MRV2 spec stack, turboquant fixes, hy_v3 parsers, expert-bias fix)
- **Tencent** — Hy3 295B-A21B
- **[0xSero](https://huggingface.co/0xSero)** — the Hy3-299B-NVFP4 compressed-tensors quant
- **[joeynyc](https://github.com/joeynyc/Hy3-295B-NVFP4-2x-DGX-Spark)** — the 2× Spark graphs+turboquant lineage this A/Bs against
- Prior builds in this series:
  [0.24 A4Q/MTP lane](https://github.com/drowzeys/vLLm-0.24-optimized-Tencent-Hy3-295B-A21B-NVFP4-A4Q-MTP2-4bit-KV-256K-ctx-2x-DGX-Spark)

## Checkpoint lab notes (2026-07-09): the r0b0tlab saga, a draft-expert transplant, and where graphs actually work

Three findings from evaluating **r0b0tlab/Hy3-295B-NVFP4** (modelopt MIXED_PRECISION,
experts-only NVFP4 — attention and the MTP draft layer kept BF16) as an alternative checkpoint:

1. **The v1.1 export ships a gutted draft layer.** `model.layers.80` has **zero routed
   experts** — 17 of 593 modules present; every `mlp.experts.*` tensor is missing, so the
   loader default-initializes 192 experts of noise behind a real router. Symptom: MTP
   acceptance 16.8% (vs 47% on 0xSero), i.e. the draft is net-negative. Census one
   `model.safetensors.index.json` grep before downloading 186 GB.
2. **A dequant transplant repairs it** (`scripts/transplant_draft_experts.py`): dequantize the
   0xSero checkpoint's 576 layer-80 expert modules from compressed-tensors NVFP4
   (`W = e2m1(nibble) × fp8(weight_scale) ÷ weight_global_scale`, group 16, interleaved
   nibbles) to BF16 — which is exactly what r0b0tlab's quant-exclude list declares for layer
   80 — and splice them in via a derived snapshot (symlinks + one 7.25 GB shard + rewritten
   index). Result: **acceptance 16.8% → 38.6%, C1 technical +35% (12.7 → 17.1 tok/s),
   coherent.** MTP k=2 works on the repaired checkpoint (nightly image + flashinfer_cutlass
   MoE + turboquant KV + `--kv-cache-dtype-skip-layers 80`, eager, 80K ctx).
3. **CUDA graphs on GB10 are an image-build property, not a config problem.** FULL and
   PIECEWISE replay both wedge on the stock `nightly-aarch64` image (any MoE backend, spec on
   or off, breakable-graphs on or off) — the same vLLM generation built GB10-native
   (`eugr/spark-vllm` playbook lineage) replays FULL graphs through sustained gauntlets
   without a hiccup. Bonus: `flashinfer_cutlass` accepts modelopt-format checkpoints (it
   rejects compressed-tensors nvfp4-pack) and skips the marlin repack balloon — +28% KV pool.

Caveats that still bind: graph capture needs ~3.5 GB headroom (GMU 0.82, not 0.85 — 0.85 is
a SIGKILL mid-capture), and the eugr build predates `--kv-cache-dtype-skip-layers`, so
turboquant+MTP is unprotected there — on that image pair MTP with fp8 KV or graphs with
SPEC=none, pick per checkpoint size.

### Checkpoint compatibility addendum (2026-07-09): LibertAI + MTP does NOT run on this stack

Tested exhaustively: **LibertAIDAI/Hy3-NVFP4 with MTP dies at warmup** (`Triton Error [CUDA]:
illegal memory access`) on the stock nightly AND the eugr GB10-native build, across marlin and
flashinfer_cutlass backends, fp8 and turboquant KV, eager and CUDA graphs, with and without the
`hy_v3_mtp.py` overlay — checkpoint sha256-verified, repo unchanged upstream. LibertAI + MTP works
only on the aeon/A4Q lineage — recipe and fresh numbers (20.4 tok/s C1, 56% accept, 256K):
see `Keys-Hy3-NVFP4-W4A4-A4Q-MTP2-Dual-DGX-Spark`. MTP-less LibertAI on this stack is fine
(fp8 KV, ~11.5 tok/s). This repo's 0xSero recipe is unaffected.
