#!/usr/bin/env bash
# Hy3 (0xSero/Hy3-299B-NVFP4) on UPSTREAM vLLM 0.25 nightly-aarch64 — the MTP-unlocked config.
# Port of hy3-0xsero-serve.sh (nvcr 26.06) per ~/vllm025-assessment.md:
#   DROP: expert_bias fp32 sed (#47797 in nightly), parser overlays (#47192 in rc1), eh_proj ctor patch (native).
#   KEEP: layering trick (repack balloon), HYV3SharedHead quant fix (#47792 family, still open upstream).
#   NEW:  VLLM_USE_V2_MODEL_RUNNER=1 (MRV2 -> turboquant fix #47609 + MRV2 spec stack), SPEC=mtp default.
# TP=2: .1 = rank0 (API :8000), .2 = rank1 headless. Launch rank1 FIRST.
# Usage: hy3-025-serve.sh <rank 0|1>
#   Knobs: MODEL(0xsero|r0b0tlab) SPEC(mtp|none|ngram) SPEC_TOKENS(2) SEQS(4) MAXLEN(262144) KVD(turboquant_k8v4) EAGER(1) IMG MRV2(1)
#   r0b0tlab = modelopt MIXED_PRECISION experts-only NVFP4 (attn + layer 80 BF16, 186G ckpt -> ~93G/node;
#              draft layer unquantized so SharedHead/eh_proj fixes are no-ops there; loads via modelopt path)
set -uo pipefail
RANK="${1:?usage: hy3-025-serve.sh <rank 0|1>}"
MASTER=10.100.10.1; PORT=29552; IF=enp1s0f1np1; HCA=rocep1s0f1
IMG="${IMG:-vllm/vllm-openai:nightly-aarch64}"
SPEC="${SPEC:-mtp}"; SPEC_TOKENS="${SPEC_TOKENS:-2}"
SEQS="${SEQS:-4}"; MAXLEN="${MAXLEN:-262144}"; KVD="${KVD:-turboquant_k8v4}"
EAGER="${EAGER:-1}"   # marlin MoE + CUDA graphs = sm_121a livelock; flip to 0 only after backend check
MRV2="${MRV2:-1}"
# turboquant corrupts the MTP draft layer's KV -> draft emits -1 token ids -> engine hang
# (seen 2026-07-08, scheduled_spec_decode_tokens=[-1,-1]). Exempt draft layer 80 from turboquant.
SKIP_LAYERS="${SKIP_LAYERS:-80}"
SELF=$(ip -4 addr show $IF 2>/dev/null|awk '/inet /{print $2}'|cut -d/ -f1); SELF=${SELF:-$MASTER}
HEADLESS=""; [ "$RANK" != "0" ] && HEADLESS="--headless"
EAGERFLAG=""; [ "$EAGER" = "1" ] && EAGERFLAG="--enforce-eager"
# CC_MODE=PIECEWISE with EAGER=0: dodge the sm_121a FULL-decode-graph wedge (nightly default
# FULL_AND_PIECEWISE wedges on the first sustained request; smoke passes, decode hangs).
CC_MODE="${CC_MODE:-}"; [ "$EAGER" != "1" ] && [ -n "$CC_MODE" ] && EAGERFLAG="-cc.cudagraph_mode=$CC_MODE"
# BREAKABLE=0: opt out of the nightly's auto-enabled breakable-cudagraph machinery
# (absent in the 0.24/nvcr stacks where FULL graphs work on sm_121a; prime wedge suspect).
BREAKABLE="${BREAKABLE:-}"
MODEL="${MODEL:-0xsero}"
case "$MODEL" in
  0xsero)   HUBREPO="models--0xSero--Hy3-299B-NVFP4";   NEED_G=95;;
  r0b0tlab) HUBREPO="models--r0b0tlab--Hy3-295B-NVFP4"; NEED_G=105;;  # 186G ckpt, ~93G/node shard
  r0b0tlab-fix) HUBREPO="models--r0b0tlab--Hy3-295B-NVFP4-draftfix"; NEED_G=105;;  # + 7.25G BF16 draft-expert transplant (0xSero dequant)
  libertai) HUBREPO="models--LibertAIDAI--Hy3-NVFP4"; NEED_G=95;;  # 169G modelopt weight-only, complete draft, :opensource tags
  *) echo "unknown MODEL=$MODEL (0xsero|r0b0tlab)"; exit 1;;
esac
SNAP=$(ls -d "$HOME/.cache/huggingface/hub/$HUBREPO/snapshots"/*/ | head -1)
[ -z "$SNAP" ] && { echo "ABORT: no snapshot for $HUBREPO in HF cache"; exit 1; }
CSNAP="/root/${SNAP#$HOME/}"
# r0b0tlab chat template emits <think:opensource> tags; stock nightly hy_v3 parsers only know <think>
# (0xSero's old token names dodge this). Mount the patched parsers (NOT the a4q-era hy_v3_mtp overlay —
# the in-container SharedHead/eh_proj patchers own that file).
PARSERMOUNT=""
if [ "$MODEL" = "r0b0tlab" ] || [ "$MODEL" = "r0b0tlab-fix" ] || [ "$MODEL" = "libertai" ]; then
  VPKG=/usr/local/lib/python3.12/dist-packages/vllm
  PARSERMOUNT="-v $HOME/hy3-overlays/hy_v3_tool_parser.py:$VPKG/tool_parsers/hy_v3_tool_parser.py:ro -v $HOME/hy3-overlays/hy_v3_reasoning_parser.py:$VPKG/reasoning/hy_v3_reasoning_parser.py:ro"
fi
SKIPARG=""; [ -n "$SKIP_LAYERS" ] && SKIPARG="--kv-cache-dtype-skip-layers $SKIP_LAYERS"
MOE="${MOE:-}"   # e.g. flashinfer_b12x (SM12x CuteDSL fused MoE), flashinfer_cutlass; empty = auto (picks marlin)
KERNELARG=""; [ -n "$MOE" ] && KERNELARG="--kernel-config '{\"moe_backend\":\"$MOE\"}'"
SPECARG=""
[ "$SPEC" = "mtp" ] && SPECARG="--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$SPEC_TOKENS}'"
[ "$SPEC" = "ngram" ] && SPECARG="--speculative-config '{\"method\":\"ngram\",\"num_speculative_tokens\":$SPEC_TOKENS,\"prompt_lookup_max\":4,\"prompt_lookup_min\":2}'"

bash "$HOME/gpu-clear.sh" >/dev/null 2>&1 || true
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
docker rm -f hy3_025 hy3_0xsero hy3_a4q hy3_nightly >/dev/null 2>&1 || true

# GB10 reclaim guard: shard + overhead (per-model NEED_G set above)
NEED_KB=$((NEED_G*1024*1024))
for i in $(seq 1 90); do
  avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  [ "$avail" -ge "$NEED_KB" ] && break
  sleep 2
done
[ "$avail" -lt "$NEED_KB" ] && { echo "ABORT: only $((avail/1048576))G avail — reclaim incomplete"; exit 1; }

docker run --gpus all -d --privileged --network host --ipc host --shm-size 10g \
  --memory 112g --memory-swap 112g --ulimit memlock=-1 --ulimit nofile=1048576 \
  --device /dev/infiniband:/dev/infiniband \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" $PARSERMOUNT \
  --name hy3_025 \
  -e VLLM_HOST_IP=$SELF -e NCCL_SOCKET_IFNAME=$IF -e GLOO_SOCKET_IFNAME=$IF -e TP_SOCKET_IFNAME=$IF \
  -e NCCL_IB_HCA=$HCA -e NCCL_IB_DISABLE=0 -e NCCL_IB_GID_INDEX=3 -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_DEBUG=WARN \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e VLLM_SKIP_INIT_MEMORY_CHECK=1 -e HF_HUB_OFFLINE=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ${MRV2:+-e VLLM_USE_V2_MODEL_RUNNER=1} \
  ${BREAKABLE:+-e VLLM_USE_BREAKABLE_CUDAGRAPH=$BREAKABLE} \
  --entrypoint bash "$IMG" \
  -lc '
    SITE=$(python3 -c "import vllm,os; print(os.path.dirname(vllm.__file__))")
    # layering trick: per-layer gc+empty_cache after each MoE repack (GB10 unified mem)
    python3 - <<LTEOF
tail = "\n        # layering trick: free per-layer repack scratch (GB10 unified mem)\n        import gc\n        gc.collect()\n        torch.cuda.empty_cache()"
targets = [
    # compressed-tensors path (0xSero ckpt): nightly modular-kernel layout, then pre-0.25 fallback
    ("$SITE/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w4a4_nvfp4.py",
     ["        self.moe_kernel.fused_experts.process_weights_after_loading(layer)",
      "            routing_tables=layer._expert_routing_tables(),\n        )"]),
    # modelopt path (r0b0tlab MIXED_PRECISION ckpt): end of ModelOptNvFp4FusedMoE repack
    ("$SITE/model_executor/layers/quantization/modelopt.py",
     ["        self._setup_kernel(\n            layer, w13, w2, w13_scale, w2_scale, w13_input_scale, w2_input_scale\n        )"]),
]
for p, anchors in targets:
    try:
        src = open(p).read()
    except FileNotFoundError:
        print("LAYERING TRICK: file not found — " + p.rsplit("/", 1)[-1])
        continue
    if "layering trick" in src:
        print("LAYERING TRICK: already present in " + p.rsplit("/", 1)[-1])
        continue
    for a in anchors:
        if a in src:
            src = src.replace(a, a + tail, 1)
            open(p, "w").write(src)
            print("LAYERING TRICK: applied in " + p.rsplit("/", 1)[-1] + " at: " + a.strip()[:50])
            break
    else:
        print("LAYERING TRICK: ANCHOR NOT FOUND in " + p.rsplit("/", 1)[-1] + " — repack balloon unmitigated")
LTEOF
    # HYV3SharedHead quant fix (#47792 family): ParallelLMHead must not receive quant_config
    python3 - <<SHEOF
p = "$SITE/model_executor/models/hy_v3_mtp.py"
src = open(p).read()
i = src.find("class HYV3SharedHead")
j = src.find("\nclass ", i + 1)
blk = src[i:j]
if "quant_config=quant_config" in blk:
    src = src[:i] + blk.replace("quant_config=quant_config", "quant_config=None") + src[j:]
    open(p, "w").write(src)
    print("SHARED_HEAD FIX: applied")
else:
    print("SHARED_HEAD FIX: pattern absent (fixed upstream or layout changed)")
SHEOF
    # eh_proj quant fix (#47792): 0xSero ckpt has QUANTIZED eh_proj (weight_global_scale keys);
    # upstream plain nn.Linear cannot load them -> ReplicatedLinear(quant_config=...)
    python3 - <<EHEOF
p = "$SITE/model_executor/models/hy_v3_mtp.py"
src = open(p).read()
if "ReplicatedLinear" not in src:
    src = src.replace("from vllm.model_executor.layers.layernorm import RMSNorm",
        "from vllm.model_executor.layers.layernorm import RMSNorm\nfrom vllm.model_executor.layers.linear import ReplicatedLinear", 1)
    old = "self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)"
    if old in src:
        src = src.replace(old, "self.eh_proj = ReplicatedLinear(config.hidden_size * 2, config.hidden_size, bias=False, quant_config=quant_config, prefix=f\"{prefix}.eh_proj\")", 1)
        src = src.replace("""        hidden_states = self.eh_proj(
            torch.cat([inputs_embeds, previous_hidden_states], dim=-1)
        )""", """        hidden_states, _ = self.eh_proj(
            torch.cat([inputs_embeds, previous_hidden_states], dim=-1)
        )""", 1)
        open(p, "w").write(src)
        print("EH_PROJ FIX: applied")
    else:
        print("EH_PROJ FIX: ctor pattern absent — layout changed")
else:
    print("EH_PROJ FIX: already present")
EHEOF
    # verify expert_bias fp32 (#47797) really is in this nightly
    grep -q "dtype=torch.float32" $SITE/model_executor/models/hy_v3.py && echo "EXPERT_BIAS FP32: upstream OK" || echo "EXPERT_BIAS FP32: MISSING — needs sed carry"
    exec vllm serve '"$CSNAP"' \
      --served-model-name hy3-nvfp4 hy3-025 --host 0.0.0.0 --port 8000 \
      --trust-remote-code --tensor-parallel-size 2 --pipeline-parallel-size 1 \
      --kv-cache-dtype '"$KVD"' --block-size 64 '"$SKIPARG"' \
      --max-model-len '"$MAXLEN"' --max-num-seqs '"$SEQS"' --max-num-batched-tokens 8192 \
      --gpu-memory-utilization 0.85 '"$EAGERFLAG"' '"$SPECARG"' '"$KERNELARG"' \
      --enable-prefix-caching --enable-auto-tool-choice \
      --tool-call-parser hy_v3 --reasoning-parser hy_v3 \
      --distributed-executor-backend mp \
      --nnodes 2 --node-rank '"$RANK"' --master-addr '"$MASTER"' --master-port '"$PORT"' '"$HEADLESS"'
  '
echo "launched hy3_025 rank=$RANK model=$MODEL img=$IMG kv=$KVD eager=$EAGER mrv2=$MRV2 spec=$SPEC/$SPEC_TOKENS seqs=$SEQS maxlen=$MAXLEN rc=$?"
