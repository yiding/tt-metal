#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
#
# Run Qwen3.8-Flash-Next under vLLM (vllm-tt-plugin) on one or two p150 cards (M3 task V5).
#
#   qwen38_vllm_serve.sh [--tp 1|2] serve [vllm serve arguments ...]
#   qwen38_vllm_serve.sh [--tp 1|2] offline SCRIPT [script arguments ...]
#   qwen38_vllm_serve.sh [--tp 1|2] env [vllm serve arguments ...]
#
# serve    `vllm serve $QWEN38_CHECKPOINT` with the arguments this port needs (below), then yours (for example
#          --port 8241 --served-model-name q38fn).
#
# The TP2 launch (two p150 cards), with MTP 4 speculative decoding:
#     /data/tools/tt-hw -n vllm models/demos/blackhole/qwen38_flash_next/tools/qwen38_vllm_serve.sh --tp 2 serve \
#         --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}' --served-model-name q38fn --port 8241
# TP1 (one card) is the same with --tp 1; the speculative config is optional there.
# offline  `python SCRIPT ...` in the same environment. The script builds `vllm.LLM(...)` itself; the keyword
#          arguments this port needs are exported as JSON in QWEN38_VLLM_LLM_KWARGS:
#              llm = LLM(os.environ["QWEN38_CHECKPOINT"], **json.loads(os.environ["QWEN38_VLLM_LLM_KWARGS"]))
#          (guard the script's body with `if __name__ == "__main__":`: the EngineCore is spawned).
# env      print the environment and the serve command line, run nothing.
#
# Hardware runs go through the card lock, which exports its own mesh descriptor; this script sets the descriptor and
# TT_VISIBLE_DEVICES for the TP itself, so run it inside the lock:
#     /data/tools/tt-hw -n vllm models/demos/blackhole/qwen38_flash_next/tools/qwen38_vllm_serve.sh --tp 2 serve
#
# What it sets (variables marked * keep a value already in the environment):
#   the vLLM venv (QWEN38_VLLM_VENV*, default /data/venvs/vllm-q38fn-cuda, the CUDA-torch venv: the vision tower runs
#   on the GPU when there is one; QWEN38_VLLM_VENV=/data/venvs/vllm-q38fn is the CPU-torch venv: its
#   activate-q38fn.sh), with this checkout first
#   on PYTHONPATH and as the working directory (kernel sources resolve from it); EXTRA_MODELS_DIR = this model's
#   vllm_bundle; VLLM_WORKER_MULTIPROC_METHOD=spawn (a forked EngineCore hangs in the chain build);
#   QWEN38_TTNN_CHECKOUT* = TT_METAL_HOME* (default /data/tt-metal: the shared ttnn build); QWEN38_TP;
#   TT_VISIBLE_DEVICES (TP2 0,1; TP1 0) and TT_MESH_GRAPH_DESC_PATH (TP2 the 1x2 400G line descriptor in this
#   directory; TP1 unset); the chat server launcher's process settings: TT_METAL_TRACE_ALLOC_TRACKING=1,
#   TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES* (the build's offloaded expert layers + 2, tools/qwen38_pinned_cache.sh:
#   TP2 --max-model-len 32704 24 GiB, 262080 31 GiB, 262080 x --max-num-seqs 2 35 GiB, +1 layer with MTP; TP1 68 GiB;
#   + host_gib with the TT host-swap KV connector; at most half the host RAM), TT_METAL_CACHE* ($QWEN38_CACHE_ROOT/jit-cache),
#   OMP_NUM_THREADS* (4), PYTHONNOUSERSITE=1, TT_METAL_INSPECTOR_RPC* (0: the idle GDDR powerdown below refuses to run
#   with the inspector RPC server on; set 1 to keep the server for tt-triage, and stage 2 then stays off with a
#   warning). The adapter's own switches (QWEN38_STREAM_MIN_ROWS, QWEN38_CACHE_ROOT,
#   QWEN38_VLLM_* ...) pass through from the environment unchanged.
#
# Images (VS5): the host vision tower runs in the EngineCore: QWEN38_VLLM_VISION_DEVICE auto (default: CUDA when torch
# sees a GPU, else the CPU) | cuda | cpu | off; QWEN38_VLLM_VISION_THREADS (CPU tower threads during a call, 24);
# QWEN38_VLLM_VISION_CACHE_MB (the feature LRU, 256). Default caps: 1792^2 pixels per image (larger ones are resized
# to fit) and 4 images per prompt; vLLM's own --mm-processor-kwargs '{"max_pixels": N}' and
# --limit-mm-per-prompt '{"image": N}' override them.
#
# vLLM arguments: --max-model-len 32704 (QWEN38_VLLM_MAX_MODEL_LEN*: the 32768 build's context limit; 32768 would
# select the 65536 build; 262080 the 262144 build),
# --max-num-seqs 1 (yours may raise it: 2 or more turns the interleaved prefill on, below),
# --no-enable-prefix-caching (QWEN38_VLLM_PREFIX_CACHING=1: --enable-prefix-caching
# --max-num-batched-tokens 32704), --block-size 2048 (the paged QSA pools' page; not with
# QWEN38_QSA_PAGED=0), --reasoning-parser qwen3 (serve only) and
# --additional-config '{"tt": {"num_command_queues": 2, "l1_small_size": 24576, "trace_region_size": 0,
# "sample_on_device_mode": "all", "worker_l1_size": 1394752}}' (worker_l1_size: QWEN38_KERNEL_CONFIG_EXTRA_KIB*, below).
# Two command queues are required: the adapter refuses any other count.
#
# Idle power (PW2, PW3): after QWEN38_IDLE_CLOCK_S* seconds (default 30) with no model call the cards go to the long-idle
# AI clock and their GDDR PHY powers down (QWEN38_IDLE_GDDR*, default 1; 0 keeps the clock idle only;
# QWEN38_IDLE_CLOCK_S=0 turns both off); the next request wakes them first (about 4 ms). While the server sits idle
# nothing else may touch the cards' memory: no second UMD process, tt-smi, tt-triage or memory-reading tool against the
# held cards (the card lock enforces this for scripted runs; a person running one by hand is outside it).
#
# MTP speculative decoding (M3 tasks V7, V9) is vLLM's own argument, passed through like any other:
#     serve --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}'
# (offline: speculative_config={"method": "mtp", "num_speculative_tokens": 4} in the script's LLM(...)). Depth 4 only.
# This script never adds it: MTP is off unless you pass it. It is the documented TP2 launch (above); at TP1 it is
# optional. With MTP on, greedy and sampled requests (temperature > 0, top_k 1-32, no penalty, no logprobs) speculate
# with device sampling. With --max-num-seqs 1, a request with logprobs, a penalty or top_k unset / above 32 runs
# unspeculated on vLLM's host sampler (one-row steps, MTP off for that request). With --max-num-seqs 2-4 (MTP lanes),
# logprobs and host-sampled requests speculate too: vLLM's accept walk decides that step from the verify rows' logits
# (raw logprobs of those rows, as vLLM computes them for spec decode), and structured outputs are served the same way
# (docs/VLLM.md, "Structured outputs"); bad_words, allowed_token_ids and min_tokens are refused. Logits on an MTP launch
# differ from an MTP-off launch's by about a BF16 ulp, because the MTP layer's experts move backbone layers 30-31 to
# the CPU at TP2 (same placement, QWEN38_RESIDENT_EXPERT_LAYERS=30 on the MTP-off launch: bitwise equal). Prompt
# logprobs are refused on every launch.

# The second model (Q3a): QWEN38_CHECKPOINT=/data/models/Qwen4-35B-A3B selects it (QWEN38_MODEL follows the checkpoint's
# config.json). QWEN38_EXPERT_DTYPE* picks its experts (bf4, the default, or bf8). Defaults: --max-model-len 262080 (bf8
# at --max-num-seqs 2 or more: 131008), the checkpoint's tokenizer-compat tokenizer (reasoning_effort xhigh / high / low;
# chat_template_kwargs {"enable_thinking": false} for off), --tool-call-parser qwen3_coder --enable-auto-tool-choice, the
# expert cache off (QWEN38_EXPERT_CACHE=0: every expert layer is resident). MTP is the same speculative config as above.
# The paged pool's TP2 cap is the model's own (tools/qwen38_vllm.py paged_pool_cap_tp2): one dtype context per
# sequence for --max-num-seqs 1-4.

set -euo pipefail

TOOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="$(dirname "$TOOLS_DIR")"
REPO_ROOT="$(cd "$MODEL_DIR/../../../.." && pwd)"

tp=2
if [[ "${1:-}" == "--tp" ]]; then
    tp="${2:-}"
    shift 2 || true
fi
if [[ "$tp" != 1 && "$tp" != 2 ]]; then
    echo "qwen38_vllm_serve.sh: --tp must be 1 or 2, got '$tp'" >&2
    exit 2
fi
mode="${1:-}"
[[ $# -gt 0 ]] && shift
case "$mode" in
    serve | env) ;; # env: the serve arguments you would pass are read the same way
    offline)
        if [[ $# -lt 1 ]]; then
            echo "qwen38_vllm_serve.sh: offline needs a script" >&2
            exit 2
        fi
        ;;
    *)
        echo "usage: qwen38_vllm_serve.sh [--tp 1|2] {serve [vllm serve args] | offline SCRIPT [args] | env [vllm serve args]}" >&2
        exit 2
        ;;
esac

venv="${QWEN38_VLLM_VENV:-/data/venvs/vllm-q38fn-cuda}"
if [[ ! -f "$venv/activate-q38fn.sh" ]]; then
    echo "qwen38_vllm_serve.sh: no $venv/activate-q38fn.sh (set QWEN38_VLLM_VENV)" >&2
    exit 2
fi
export Q38_WS="$REPO_ROOT"
set +u
# shellcheck disable=SC1091
source "$venv/activate-q38fn.sh"
set -u

export QWEN38_TP="$tp"
if [[ "$tp" == 2 ]]; then
    export TT_VISIBLE_DEVICES=0,1
    export TT_MESH_GRAPH_DESC_PATH="$TOOLS_DIR/p150_x2_400g_1x2_line_mesh_graph_descriptor.textproto"
else
    export TT_VISIBLE_DEVICES=0
    unset TT_MESH_GRAPH_DESC_PATH # the 1x1 mesh: the two-card descriptor cannot embed into one chip
fi
export TT_METAL_TRACE_ALLOC_TRACKING=1
export TT_METAL_CACHE="${TT_METAL_CACHE:-${QWEN38_CACHE_ROOT:-/data/models/qwen38-cache}/jit-cache}"
export QWEN38_TTNN_CHECKOUT="${QWEN38_TTNN_CHECKOUT:-$TT_METAL_HOME}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TT_METAL_INSPECTOR_RPC="${TT_METAL_INSPECTOR_RPC:-0}" # stage 2 of the idle controller refuses with it on
export PYTHONNOUSERSITE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export EXTRA_MODELS_DIR="$MODEL_DIR/vllm_bundle"

# Q3a: the model follows the checkpoint (QWEN38_MODEL, the manifest whose architecture and model type its config.json
# declares; a QWEN38_MODEL already set must name the same model, or the adapter refuses at start).
# Without a config.json nothing is decided here (the adapter refuses a checkpoint that is not a local directory).
checkpoint_model=
if [[ -f "$QWEN38_CHECKPOINT/config.json" ]]; then
    checkpoint_model=$(PYTHONPATH="$REPO_ROOT" python -c '
import json, sys
from models.demos.blackhole.qwen38_flash_next.manifests import manifest_for_document
print(manifest_for_document(json.load(open(sys.argv[1] + "/config.json"))).key)' "$QWEN38_CHECKPOINT") || {
        echo "qwen38_vllm_serve.sh: $QWEN38_CHECKPOINT is no checkpoint this port serves" >&2
        exit 2
    }
fi
QWEN38_MODEL="${QWEN38_MODEL:-$checkpoint_model}"
[[ -n "$QWEN38_MODEL" ]] && export QWEN38_MODEL
second_model=0
[[ "$QWEN38_MODEL" == qwen4-35b-a3b ]] && second_model=1

# SU2: vLLM's get_tokenizer parses the tokenizer directory's config.json (config_format hf) before it loads the tokenizer;
# the compatibility tokenizer's directory has none, so the parse fails, vLLM's with_retry sleeps 2 s and retries, and the
# error is dropped: 2 s in the API server and 2 s in EngineCore (after the chain open) per launch. The view is a
# directory of symlinks to the tokenizer's files plus a config.json whose model_type transformers knows but maps to no
# tokenizer class (qwen3_5_moe_text), so AutoTokenizer still takes the tokenizer_config.json class (TokenizersBackend,
# vLLM's CachedTokenizersBackend, as without a config), and a transformers_version >= 5 that skips the Mistral regex
# check a config.json otherwise triggers. Same class, attributes, encode, decode and chat template
# (validation/su2: tokcheck.py, tokattrs.py). A directory with its own config.json, a missing one, or a view that
# cannot be written (no change, the 2 s stay) is used as is. QWEN38_TOKENIZER_VIEW=0 turns the view off.
COMPAT_TOKENIZER_CONFIG='{"model_type": "qwen3_5_moe_text", "transformers_version": "5.16.1"}'
compat_tokenizer_view() {
    local src="$1" root key view tmp f
    if [[ "${QWEN38_TOKENIZER_VIEW:-1}" == 0 || ! -d "$src" || -e "$src/config.json" ]]; then
        printf '%s' "$src"
        return
    fi
    src="$(realpath "$src")"
    root="${QWEN38_CACHE_ROOT:-/data/models/qwen38-cache}/tokenizer-views"
    key="$({ printf '%s\n%s\n' "$src" "$COMPAT_TOKENIZER_CONFIG"; ls -1A "$src"; } | sha256sum | cut -c1-16)"
    view="$root/$(basename "$(dirname "$src")")-$key"
    if [[ ! -e "$view/config.json" ]]; then
        if ! mkdir -p "$root" 2>/dev/null || ! tmp="$(mktemp -d "$root/.view.XXXXXX" 2>/dev/null)"; then
            printf '%s' "$src"
            return
        fi
        for f in "$src"/* "$src"/.[!.]*; do
            [[ -e "$f" ]] && ln -s "$f" "$tmp/$(basename "$f")"
        done
        printf '%s\n' "$COMPAT_TOKENIZER_CONFIG" >"$tmp/config.json"
        chmod 755 "$tmp"
        # atomic: a concurrent launch that renamed its view first wins, this one's copy goes
        mv -T "$tmp" "$view" 2>/dev/null || rm -rf "$tmp"
    fi
    if [[ -e "$view/config.json" ]]; then printf '%s' "$view"; else printf '%s' "$src"; fi
}

MAX_MODEL_LEN=32704
((second_model)) && MAX_MODEL_LEN=262080 # Q2b's accepted default: the 262144 build at either expert dtype
MAX_MODEL_LEN="${QWEN38_VLLM_MAX_MODEL_LEN:-$MAX_MODEL_LEN}" # the 2x262k launch: 262080 (step budgets follow it)
user_max_model_len=0
[[ -n "${QWEN38_VLLM_MAX_MODEL_LEN:-}" ]] && user_max_model_len=1
# The serve arguments this script reads (the last one given wins, as in vLLM's parser): --max-num-seqs decides the
# interleaved prefill's default; --max-model-len is the launch length the step budgets follow.
max_num_seqs=1
if [[ "$mode" != offline ]]; then
    user_args=("$@")
    for ((i = 0; i < ${#user_args[@]}; i++)); do
        case "${user_args[i]}" in
            --max-num-seqs) max_num_seqs="${user_args[i + 1]:-1}" ;;
            --max-num-seqs=*) max_num_seqs="${user_args[i]#*=}" ;;
            --max-model-len) MAX_MODEL_LEN="${user_args[i + 1]:-$MAX_MODEL_LEN}" user_max_model_len=1 ;;
            --max-model-len=*) MAX_MODEL_LEN="${user_args[i]#*=}" user_max_model_len=1 ;;
            --kv-transfer-config) kv_transfer="${user_args[i + 1]:-}" ;;
            --kv-transfer-config=*) kv_transfer="${user_args[i]#*=}" ;;
            --speculative-config) speculative="${user_args[i + 1]:-}" ;;
            --speculative-config=*) speculative="${user_args[i]#*=}" ;;
        esac
    done
fi
# The second model (Q3a): the expert dtype (QWEN38_EXPERT_DTYPE*, bf4 default, or bf8) and its accepted defaults: bf4
# the 262144 build at 1-4 sequences (Q6: the MTP lanes at --max-num-seqs 3-4 too); bf8 the 262144 build at one sequence, the 131072 build (131008) at two or more.
# Every expert layer is resident at TP2, so nothing streams: no expert cache (validated for the first model only), no
# drafter head copy (D39, likewise), and no pinned-cache default beyond the host-swap connector's entries.
second_args=()
if ((second_model)); then
    export QWEN38_EXPERT_DTYPE="${QWEN38_EXPERT_DTYPE:-bf4}"
    if [[ "$QWEN38_EXPERT_DTYPE" == bf8 && "$max_num_seqs" =~ ^[0-9]+$ && "$max_num_seqs" -ge 2 ]] &&
        ((!user_max_model_len)); then
        MAX_MODEL_LEN=131008
    fi
    export QWEN38_EXPERT_CACHE="${QWEN38_EXPERT_CACHE:-0}"
    # vLLM resolves the checkpoint's bare architecture before the platform's TT prefix, and upstream has no class for
    # this one: the plugin's TT_MODEL_CLASS_OVERRIDES registers both spellings on the adapter class (the bundle alone
    # registers only the TT one)
    second_class="Qwen4MoeForConditionalGeneration=models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm:Qwen38ForCausalLM"
    case ",${TT_MODEL_CLASS_OVERRIDES:-}," in
        *",Qwen4MoeForConditionalGeneration="* | *",TTQwen4MoeForConditionalGeneration="*) ;;
        *) export TT_MODEL_CLASS_OVERRIDES="${TT_MODEL_CLASS_OVERRIDES:+$TT_MODEL_CLASS_OVERRIDES,}$second_class" ;;
    esac
    # the checkpoint's compatibility tokenizer (its chat template: reasoning_effort xhigh / high / low, and
    # enable_thinking false for off) and its tool calls (<tool_call><function=...>: vLLM's qwen3_coder parser), through
    # a config view (compat_tokenizer_view)
    compat_tokenizer="$(compat_tokenizer_view "$QWEN38_CHECKPOINT/tokenizer-compat")"
    second_args=(--tokenizer "$compat_tokenizer" --tool-call-parser qwen3_coder
        --enable-auto-tool-choice)
fi
# The pinned cache (M4 W39): the streamed prefill re-uploads every offloaded MoE layer per prompt from pinned BF4
# cache pages, so the default covers the build's offloaded layers (by --max-model-len x --max-num-seqs and MTP,
# tools/qwen38_pinned_cache.sh). The TT host-swap KV connector (M4 W19) keeps its host entries pinned beside them: the
# pinned cache grows by its host_gib (kv_connector_extra_config, default 32 GiB, the same per-block bytes at TP1 and
# TP2). An explicit TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES wins.
host_gib=0
if [[ "${kv_transfer:-}" == *TTHostSwapConnector* ]]; then
    host_gib=32
    if [[ "$kv_transfer" =~ \"host_gib\"[[:space:]]*:[[:space:]]*([0-9]+) ]]; then
        host_gib="${BASH_REMATCH[1]}"
    fi
fi
pinned_mtp=0
[[ "${speculative:-}" == *mtp* ]] && pinned_mtp=1
pinned_seqs=1
[[ "$max_num_seqs" =~ ^[1-9][0-9]*$ ]] && pinned_seqs="$max_num_seqs"
# shellcheck source=qwen38_pinned_cache.sh
source "$TOOLS_DIR/qwen38_pinned_cache.sh"
# M5 decode expert cache: on by default on the validated launches (TP2, --max-model-len <= 32768, 1-2 seqs), with the
# per-seqs resident layers and the repo warm set; QWEN38_EXPERT_CACHE=0 is the launch without it, exactly. Elsewhere off
# with one info line; an explicit QWEN38_EXPERT_CACHE there falls back to off with one warning
# (QWEN38_EXPERT_CACHE_FALLBACK carries the reason into the chain's startup summary). docs/VLLM.md.
((second_model)) || qwen38_expert_cache_gate "$tp" "$MAX_MODEL_LEN" "$pinned_seqs"
# D39: the MTP drafter's sampled-draft bf4 LM head, on by default on the same validated launches;
# QWEN38_MTP_DRAFT_LM_HEAD_DTYPE=bf8 turns it off.
((second_model)) || qwen38_draft_lm_head_gate "$tp" "$MAX_MODEL_LEN" "$pinned_seqs" "$pinned_mtp"
if [[ -z "${TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES:-}" ]]; then
    if ((!second_model)); then
        TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=$(qwen38_pinned_cache_bytes "$tp" "$MAX_MODEL_LEN" "$pinned_seqs" "$pinned_mtp" "$host_gib")
    elif ((host_gib > 0)); then
        TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=$((host_gib << 30))
    fi
fi
[[ -n "${TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES:-}" ]] && export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES
# Kernel-config ring (GL1): QWEN38_KERNEL_CONFIG_EXTRA_KIB* (default 64) KiB more per-core L1 for the trace allocator's
# ring of runtime args and kernel binaries, as worker_l1_size = the Blackhole default (1,460,288) minus that; 0 passes
# no worker_l1_size (the tt-metal default ring). config.mesh_open_l1_params is the same rule for the eager tools.
kc_extra="${QWEN38_KERNEL_CONFIG_EXTRA_KIB:-64}"
if [[ ! "$kc_extra" =~ ^[0-9]{1,3}$ ]] || ((10#$kc_extra > 512)); then
    echo "QWEN38_KERNEL_CONFIG_EXTRA_KIB must be an integer 0-512, got '$kc_extra'" >&2
    exit 2
fi
kc_extra=$((10#$kc_extra))
export QWEN38_KERNEL_CONFIG_EXTRA_KIB="$kc_extra"
l1_kwargs=""
((kc_extra > 0)) && l1_kwargs=", \"worker_l1_size\": $((1460288 - kc_extra * 1024))"
TT_CONFIG='{"tt": {"num_command_queues": 2, "l1_small_size": 24576, "trace_region_size": 0, "sample_on_device_mode": "all"'"$l1_kwargs"'}}'
# The paged QSA pools (QWEN38_QSA_PAGED, default on) take vLLM's block ids as pool blocks: vLLM's default block size
# (16) is below the pool's minimum page (128), so the launch sets the pool's page size (QWEN38_QSA_PAGE_SIZE*, 2048).
# The flat caches (QWEN38_QSA_PAGED=0) keep vLLM's default.
block_kwargs=""
block_args=()
if [[ "${QWEN38_QSA_PAGED:-1}" != 0 ]]; then
    block_size="${QWEN38_QSA_PAGE_SIZE:-2048}"
    block_kwargs=", \"block_size\": $block_size"
    block_args=(--block-size "$block_size")
fi
# Prefix caching (M4 W17b): QWEN38_VLLM_PREFIX_CACHING=1 declares the GDN state to vLLM (MambaSpec, mode align) and
# turns vLLM's prefix caching on, with a step budget of one context (a prompt prefills in one call; chunks only when
# several prompts share a step).  It needs the paged pools.
prefix_kwargs="\"enable_prefix_caching\": false"
prefix_args=(--no-enable-prefix-caching)
if [[ "${QWEN38_VLLM_PREFIX_CACHING:-0}" == 1 ]]; then
    if [[ "${QWEN38_QSA_PAGED:-1}" == 0 ]]; then
        echo "qwen38_vllm_serve.sh: QWEN38_VLLM_PREFIX_CACHING=1 needs the paged pools (QWEN38_QSA_PAGED=1)" >&2
        exit 2
    fi
    prefix_kwargs="\"enable_prefix_caching\": true, \"max_num_batched_tokens\": $MAX_MODEL_LEN"
    prefix_args=(--enable-prefix-caching --max-num-batched-tokens "$MAX_MODEL_LEN")
fi
# Interleaved prefill (M4 W18): on by default for a serve launch with --max-num-seqs 2 or more, off at 1 (whole prompts,
# no chunked prefill); QWEN38_VLLM_INTERLEAVE=0 / 1 overrides, and the decision is exported for the adapter. It splits a
# long prompt into chunks of QWEN38_VLLM_INTERLEAVE_TOKENS* (vLLM's --long-prefill-token-threshold, default 8192) while
# other requests run, and runs QWEN38_VLLM_INTERLEAVE_DECODE_STEPS* (default 1) decode steps of the running requests
# after every chunk. A lone prompt still prefills whole (vLLM caps a chunk only while other requests are running or
# waiting). Chunked prefill on, with a step budget of one context.
interleave="${QWEN38_VLLM_INTERLEAVE:-}"
if [[ -z "$interleave" ]]; then
    interleave=0
    if [[ "$mode" != offline && "$max_num_seqs" =~ ^[0-9]+$ && "$max_num_seqs" -ge 2 ]]; then
        interleave=1
    fi
fi
if [[ "$interleave" != 0 && "$interleave" != 1 ]]; then
    echo "qwen38_vllm_serve.sh: QWEN38_VLLM_INTERLEAVE must be 0 or 1, got '$interleave'" >&2
    exit 2
fi
export QWEN38_VLLM_INTERLEAVE="$interleave"
interleave_kwargs=""
interleave_args=()
if [[ "$interleave" == 1 ]]; then
    chunk_tokens="${QWEN38_VLLM_INTERLEAVE_TOKENS:-8192}"
    decode_steps="${QWEN38_VLLM_INTERLEAVE_DECODE_STEPS:-1}"
    TT_CONFIG="${TT_CONFIG%\}\}}, \"decode_interleave_prefill_steps\": 1, \"decode_interleave_decode_steps\": $decode_steps}}"
    interleave_kwargs=", \"enable_chunked_prefill\": true, \"long_prefill_token_threshold\": $chunk_tokens"
    interleave_args=(--enable-chunked-prefill --long-prefill-token-threshold "$chunk_tokens")
    if [[ "${QWEN38_VLLM_PREFIX_CACHING:-0}" != 1 ]]; then
        interleave_kwargs+=", \"max_num_batched_tokens\": $MAX_MODEL_LEN"
        interleave_args+=(--max-num-batched-tokens "$MAX_MODEL_LEN")
    fi
fi
tokenizer_kwargs=""
((second_model)) && tokenizer_kwargs=", \"tokenizer\": \"$compat_tokenizer\""
export QWEN38_VLLM_LLM_KWARGS="{\"max_model_len\": $MAX_MODEL_LEN, \"max_num_seqs\": 1, $prefix_kwargs$block_kwargs$interleave_kwargs$tokenizer_kwargs, \"additional_config\": $TT_CONFIG}"
serve=(vllm serve "$QWEN38_CHECKPOINT" --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 1 "${prefix_args[@]}"
    "${block_args[@]}" "${interleave_args[@]}" --reasoning-parser qwen3 "${second_args[@]}" --additional-config "$TT_CONFIG")

cd "$REPO_ROOT"
case "$mode" in
    env)
        env | grep -E '^(QWEN38_|TT_|VLLM_|EXTRA_MODELS_DIR=|OMP_NUM_THREADS=|PYTHONPATH=|PYTHONNOUSERSITE=|VIRTUAL_ENV=)' | sort
        printf 'serve:'
        printf ' %q' "${serve[@]}"
        printf '\n'
        ;;
    serve) exec "${serve[@]}" "$@" ;;
    offline) exec python "$@" ;;
esac
