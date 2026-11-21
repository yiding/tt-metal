#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
#
# Run Qwen3.8-Flash-Next under vLLM (vllm-tt-plugin) on one or two p150 cards (M3 task V5).
#
#   qwen38_vllm_serve.sh [--tp 1|2] [--mtp 0|4] serve [vllm serve arguments ...]
#   qwen38_vllm_serve.sh [--tp 1|2] [--mtp 0|4] offline SCRIPT [script arguments ...]
#   qwen38_vllm_serve.sh [--tp 1|2] [--mtp 0|4] env
#
# serve    `vllm serve $QWEN38_CHECKPOINT` with the arguments this port needs (below), then yours (for example
#          --port 8241 --served-model-name q38fn).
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
#   the vLLM venv (QWEN38_VLLM_VENV*, default /data/venvs/vllm-q38fn: its activate-q38fn.sh), with this checkout first
#   on PYTHONPATH and as the working directory (kernel sources resolve from it); EXTRA_MODELS_DIR = this model's
#   vllm_bundle; VLLM_WORKER_MULTIPROC_METHOD=spawn (a forked EngineCore hangs in the chain build);
#   QWEN38_TTNN_CHECKOUT* = TT_METAL_HOME* (default /data/tt-metal: the shared ttnn build); QWEN38_TP;
#   TT_VISIBLE_DEVICES (TP2 0,1; TP1 0) and TT_MESH_GRAPH_DESC_PATH (TP2 the 1x2 400G line descriptor in this
#   directory; TP1 unset); the chat server launcher's process settings: TT_METAL_TRACE_ALLOC_TRACKING=1,
#   TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES* (TP2 24 GiB, TP1 64 GiB), TT_METAL_CACHE* ($QWEN38_CACHE_ROOT/jit-cache),
#   OMP_NUM_THREADS* (4), PYTHONNOUSERSITE=1. The adapter's own switches (QWEN38_STREAM_MIN_ROWS, QWEN38_CACHE_ROOT,
#   QWEN38_VLLM_* ...) pass through from the environment unchanged.
#
# vLLM arguments: --max-model-len 32704 (the 32768 build's context limit; 32768 would select the 65536 build),
# --max-num-seqs 1, --no-enable-prefix-caching, --reasoning-parser qwen3 (serve only) and
# --additional-config '{"tt": {"num_command_queues": 2, "l1_small_size": 24576, "trace_region_size": 0,
# "sample_on_device_mode": "all"}}'. Two command queues are required: the adapter refuses any other count.
#
# --mtp 4 (M3 task V7; default 0): MTP speculative decoding at depth 4 (qwen38_vllm_mtp.Qwen38MTPForCausalLM, greedy
# rows; sampled rows take vLLM's host sampler on the 1-row path, the MTP chain has no device sampler). It sets
# TT_MODEL_CLASS_OVERRIDES to the MTP class and adds --speculative-config '{"method": "custom_class", "model":
# "vllm_tt_plugin.model_owned_drafter", "num_speculative_tokens": 4}', --no-async-scheduling and --hf-overrides
# '{"architectures": ["TTQwen4ExpForConditionalGeneration"]}' (vLLM core's Qwen4Exp config refuses a custom_class
# proposer under the checkpoint's own architecture name); offline: the same three in QWEN38_VLLM_LLM_KWARGS.

set -euo pipefail

TOOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="$(dirname "$TOOLS_DIR")"
REPO_ROOT="$(cd "$MODEL_DIR/../../../.." && pwd)"

tp=2
mtp=0
while [[ "${1:-}" == "--tp" || "${1:-}" == "--mtp" ]]; do
    if [[ "$1" == "--tp" ]]; then tp="${2:-}"; else mtp="${2:-}"; fi
    shift 2 || true
done
if [[ "$mtp" != 0 && "$mtp" != 4 ]]; then
    echo "qwen38_vllm_serve.sh: --mtp must be 0 or 4 (the chain's traces are captured for depth 4), got '$mtp'" >&2
    exit 2
fi
if [[ "$tp" != 1 && "$tp" != 2 ]]; then
    echo "qwen38_vllm_serve.sh: --tp must be 1 or 2, got '$tp'" >&2
    exit 2
fi
mode="${1:-}"
[[ $# -gt 0 ]] && shift
case "$mode" in
    serve | env) ;;
    offline)
        if [[ $# -lt 1 ]]; then
            echo "qwen38_vllm_serve.sh: offline needs a script" >&2
            exit 2
        fi
        ;;
    *)
        echo "usage: qwen38_vllm_serve.sh [--tp 1|2] [--mtp 0|4] {serve [vllm serve args] | offline SCRIPT [args] | env}" >&2
        exit 2
        ;;
esac

venv="${QWEN38_VLLM_VENV:-/data/venvs/vllm-q38fn}"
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
    pinned=$((24 << 30))
else
    export TT_VISIBLE_DEVICES=0
    unset TT_MESH_GRAPH_DESC_PATH # the 1x1 mesh: the two-card descriptor cannot embed into one chip
    pinned=$((64 << 30))
fi
export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES="${TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES:-$pinned}"
export TT_METAL_TRACE_ALLOC_TRACKING=1
export TT_METAL_CACHE="${TT_METAL_CACHE:-${QWEN38_CACHE_ROOT:-/data/models/qwen38-cache}/jit-cache}"
export QWEN38_TTNN_CHECKOUT="${QWEN38_TTNN_CHECKOUT:-$TT_METAL_HOME}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONNOUSERSITE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export EXTRA_MODELS_DIR="$MODEL_DIR/vllm_bundle"

MAX_MODEL_LEN=32704
TT_CONFIG='{"tt": {"num_command_queues": 2, "l1_small_size": 24576, "trace_region_size": 0, "sample_on_device_mode": "all"}}'
SPEC_CONFIG='{"method": "custom_class", "model": "vllm_tt_plugin.model_owned_drafter", "num_speculative_tokens": 4}'
HF_OVERRIDES='{"architectures": ["TTQwen4ExpForConditionalGeneration"]}'
spec_kwargs=""
spec_args=()
if [[ "$mtp" == 4 ]]; then
    export TT_MODEL_CLASS_OVERRIDES="Qwen4ExpForConditionalGeneration=models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm_mtp:Qwen38MTPForCausalLM"
    spec_kwargs=", \"speculative_config\": $SPEC_CONFIG, \"hf_overrides\": $HF_OVERRIDES, \"async_scheduling\": false"
    spec_args=(--speculative-config "$SPEC_CONFIG" --hf-overrides "$HF_OVERRIDES" --no-async-scheduling)
fi
export QWEN38_VLLM_LLM_KWARGS="{\"max_model_len\": $MAX_MODEL_LEN, \"max_num_seqs\": 1, \"enable_prefix_caching\": false, \"additional_config\": $TT_CONFIG$spec_kwargs}"
serve=(vllm serve "$QWEN38_CHECKPOINT" --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 1 --no-enable-prefix-caching
    --reasoning-parser qwen3 --additional-config "$TT_CONFIG" ${spec_args[@]+"${spec_args[@]}"})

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
