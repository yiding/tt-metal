#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Serve nc95 (NemoChonk-Nano-95B-A7B, two p150 cards, TP2) under vLLM + vllm-tt-plugin (N35).
#
#   nc95_vllm_serve.sh serve [vllm serve arguments ...]
#   nc95_vllm_serve.sh offline SCRIPT [script arguments ...]
#   nc95_vllm_serve.sh env [vllm serve arguments ...]
#
# Run it inside the card lock, from anywhere (it cds to this workspace's root: kernel sources resolve from the CWD):
#     /data/tools/tt-hw -n nc95-vllm models/demos/blackhole/nc95/tools/nc95_vllm_serve.sh serve --port 8251 \
#         --served-model-name nc95
#
# serve    `vllm serve VIEW` (VIEW: the checkpoint's files + a generated HF config.json, see below) with this port's
#          arguments, then yours. Listens on 127.0.0.1 unless you pass --host.
# offline  `python SCRIPT ...` in the same environment; the LLM(...) keyword arguments are in NC95_VLLM_LLM_KWARGS and
#          the model path in NC95_VLLM_MODEL:  llm = LLM(os.environ["NC95_VLLM_MODEL"], **json.loads(...KWARGS))
#          (guard the script with `if __name__ == "__main__":`: the EngineCore is spawned).
# env      print the environment and the serve command line; run nothing.
#
# What it sets (* keeps a value already in the environment):
#   NC95_CHECKPOINT* (/data/models/NemoChonk-Nano-95B-A7B-Preview); the vLLM venv NC95_VLLM_VENV*
#   (/data/venvs/vllm-q38fn: activate-q38fn.sh, this workspace first on PYTHONPATH); the plugin source
#   NC95_VLLM_PLUGIN_SRC* (/data/q38fn-ws/plugin-nc95/src: the nemochonk config registration + mtp mapping, ahead of
#   the venv's editable plugin) on PYTHONPATH; EXTRA_MODELS_DIR (this model's vllm_bundle) and TT_MODEL_CLASS_OVERRIDES
#   (NemoChonkForCausalLM); VLLM_WORKER_MULTIPROC_METHOD=spawn; QWEN38_TP=2; TT_VISIBLE_DEVICES=0,1;
#   TT_MESH_GRAPH_DESC_PATH* (the 400G descriptor tt-hw exports); OMP_NUM_THREADS* (4); PYTHONNOUSERSITE=1;
#   NC95_SPEC_DEPTH* (2: the speculative depth K; the plan refuses any other K).
# The model path is a view of the checkpoint (NC95_VLLM_VIEW_ROOT*, /data/models/nc95-cache/vllm-view): its files as
#   symlinks without params.json (vLLM's tokenizer loader would parse it and fail) plus a generated HF config.json and
#   generation_config.json: the model card's recommended sampling, temperature 1.0 / top_p 1.0 / min_p 0.005, which
#   vLLM applies to a request's unset fields (--generation-config auto; the server log's "Default vLLM sampling
#   parameters have been overridden" line). NC95_VLLM_TEMPERATURE / NC95_VLLM_TOP_P / NC95_VLLM_MIN_P write other
#   defaults into that file (a separate view per setting).
# vLLM arguments: --config-format hf --tokenizer VIEW --tokenizer-mode mistral (tekken v15; reasoning_effort
#   low / high / max reaches the chat template; other values are a 400), --max-model-len (NC95_VLLM_MAX_MODEL_LEN*: with the pool the pool less
#   every stream's reserve, capped at 262080; without it 262080 at --max-num-seqs 1, 131008 at 2), --max-num-seqs 4
#   with the pool (the default; yours may set 1-4: packed lanes on one shared pool, MTP), 1 without it (NC95_KV_PAGED=0;
#   yours may set 2) or with NC95_VLLM_MTP=0 (one stream only), --no-enable-prefix-caching (N34 reuses prefixes in the model),
#   --speculative-config '{"method": "mtp", "num_speculative_tokens": K}' (NC95_VLLM_MTP=0: none, --max-num-seqs 1
#   only), --generation-config auto (unless you pass one), --reasoning-parser mistral, --tool-call-parser mistral --enable-auto-tool-choice (NC95_VLLM_PARSERS=0: none), --host 127.0.0.1, and
#   --additional-config '{"tt": {"l1_small_size": 24576, "trace_region_size": 64 MiB, "sample_on_device_mode": "all",
#   "worker_l1_size": 1394752}}' (worker_l1_size: NC95_KERNEL_CONFIG_EXTRA_KIB*, default 64; 0 leaves it out).
#
# NC95_VLLM_MISTRAL_COMPAT* (1: default, approved by the user 2026-12-20; 0: off): chat completions with vLLM 0.31.0
#   and mistral_common >= 1.13 fail without it (400 "get_lark_from_jinja() missing ... 'force_tool_names'"); 1 puts
#   tools/vllm_compat (a sitecustomize defaulting force_tool_names to False, refusing any other vLLM or signature: exit
#   87) first on the server's PYTHONPATH and checks it before the launch (a refusal stops the launch, exit 2).
#   /v1/completions does not need it. The launch line says whether it is on.
#
# NC95_VLLM_PARSER_CACHE* (1: default, approved by the user 2026-12-26; 0: vLLM's own function, the way back): vLLM 0.31.0
#   compiles the tokenizer's ~1000 special tokens into a table for each of the three parsers of a chat, about 0.15 s before
#   the scheduler sees it. 1 keeps the table (tools/vllm_compat/nc95_parser_table.py), the same replies. If vLLM's files
#   aren't the ones it was written for, vLLM's function stays and the launch line and the log say so. Part of the shim
#   above: with NC95_VLLM_MISTRAL_COMPAT=0 it is off.
#
# NC95_VLLM_PREFIX_CACHE* (1: default; 0; strict) prefix reuse in the model (N34's tt/prefix_cache.PrefixCache, N35
#   stage 5): 1 continues a lane's own conversation or restores a saved point (on the lane, or spilled to the host
#   store: NC95_VLLM_PREFIX_BUDGET_GB*, default 32), statistical vs a cold prefill off the 8192 grid; strict reuses
#   grid points only (every prefill bitwise to cold); 0 prefills every prompt cold. The server log's prefill line
#   names the start ("prefix {mode, start, drafter}").
#
# NC95_GDP_STEP_RUST* (1: default, the user's decision of 2026-12-26; 0: the C++ kernels, the way back) runs the GDP
#   step's kernel in safe Rust (tt/fused/gdp_step/rust.py): about 2 ms per decode step faster, as accurate against
#   float64, not bit-identical. tt-metal compiles it with its Rust toolchain, TT_METAL_RUST_TOOLCHAIN* (default: the
#   fixed copy below, one folder per commit of the library that nobody changes afterwards), whose python/ goes last on
#   PYTHONPATH. A toolchain that isn't there stops the launch here (exit 2), not the open. With 0 here, in
#   NC95_ROUTE_RUST, NC95_DSA_SELECT_RUST, NC95_XIDX_RUST, the three of the norms, NC95_GDP_PREFILL_RUST,
#   NC95_PAGE_ROWS_RUST, NC95_SAMPLER_RUST, NC95_SMALL_RUST and NC95_MOE_GROUPED_RUST neither variable is touched.
#
# NC95_ROUTE_RUST* (1: default; 0: the C++ kernels, the way back) runs the router tail's kernels (the ten best experts
#   of each row and their weights) in safe Rust, with the same toolchain (tt/fused/moe_route/rust.py): 0.4 ms per decode
#   step faster at 1 stream, 1.2 to 1.4 at 4. The same experts, the weights not bit-identical, closer to float64.
#
# NC95_DSA_SELECT_RUST* (1: default, the user's decision of 2026-12-26; 0: the ops, the way back) runs the DSA's selection
#   of all lanes in one program in safe Rust (tt/fused/dsa_select/rust.py), with the same toolchain, 87c4877 or later:
#   about 1.1 ms per decode step faster at 4 streams, 0.7 at 3, 0.3 at 2, nothing measurable at 1. Rows of equal score are
#   ordered by their place, which the ops don't do, so replies aren't token for token those of the ops; as close to the
#   reference. Without the paged KV pool (NC95_KV_PAGED=0) the ops run whatever it says.
#
# NC95_XIDX_RUST* (1: default, the user's decision of 2026-12-26; 0: the C++ kernels, the way back) runs the kernels of the
#   MoE layers' experts in safe Rust, with the same toolchain, 5840ad8 or later (tt/fused/experts_idx/rust.py). Bit for
#   bit the same results. Per decode step 0.2 ms faster at 1 stream, 0.3 at 4, the same at 3, 0.1 ms slower at 2.
#   NC95_XIDX_RUST_ORDER* (1: default; 0: the way back, the C++ kernels' order) puts its parts on cores in an order of their own,
#   so that the reads of weights meet on fewer links: 0.1 ms per decode step faster at 1 stream, 0.3 at 2, 0.4 at 3 and 4, the
#   same results. Without NC95_XIDX_RUST=1 it does nothing.
#
# NC95_LN_RUST*, NC95_RESID_RUST*, NC95_RESID_ROWS_RUST* (1: default, the user's decision of 2026-12-27; 0: the C++ kernels,
#   the way back) run the DSA index's LayerNorm, the residual program of a decode step and that of a prompt's chunk in safe
#   Rust (tt/fused/resid/rust.py), with the same toolchain. Bit for bit the same results. All three: 0.8 ms per decode step
#   faster at 1 stream, 1.0 at 4; a prompt of 1000 tokens 12 ms, one of 8000 17 ms. NC95_RESID_RUST=1 needs a toolchain
#   with r.segments: d7dbc3e or later, 87c4877 has none.
#
# NC95_GDP_PREFILL_RUST* (1: default; 0: the C++ kernels, the way back) runs our two programs around ttnn's gated delta rule
#   in a prompt's GDP layers in safe Rust (tt/fused/gdp_prefill/rust.py), with the same toolchain: a prompt of 8000 tokens
#   36 ms faster, one of 1000 5 ms, nothing in a decode step. As accurate against float64 and the reference, not
#   bit-identical, so replies aren't token for token those of the C++ kernels. As many programs as
#   those have.
#
# NC95_MOE_GROUPED_RUST* (dispatch,gemm,combine: default; 0: the C++ kernels, the way back; or another list of these steps in
#   this order; 1: all) runs the sorting of a prompt's rows by expert (dispatch), the experts' product (gemm) and the sum of
#   each row's ten experts (combine) in safe Rust (tt/fused/moe_grouped/rust.py), with the same toolchain. gemm needs one with
#   matmul_column; dispatch,combine is the way back for it alone. Bit for bit the same results, nothing in a decode step.
#   dispatch and combine: a prompt of 1000 tokens 10 ms faster, one of 8000 19 ms, one of 32000 81 ms. One program serves all
#   sizes.
#
# NC95_PAGE_ROWS_RUST* (1: default; 0: the C++ kernel, the way back) turns the rows that a prompt's DSA selected into rows of
#   the paged KV pool in safe Rust (tt/fused/page_rows/rust.py), with the same toolchain, f57164a or later: a prompt of 1000
#   tokens 5 ms faster, one of 8000 37 ms, one of 32000 149 ms. Bit for bit the same results; one program for all sizes.
#
# NC95_SAMPLER_RUST* (argmax,ctl,sample,unshard,mask: default; 0: the C++ kernels, the way back; 1: all parts; or another list of
#   the parts argmax, ctl, sample, unshard and mask, see tt/fused/sampler_rust.py) runs the sampler's kernels in safe Rust,
#   with the same toolchain, adbb631 or later. Bit for bit the same results. argmax,ctl,sample,unshard: only
#   the mask of a grammar in C++.
#
# NC95_SMALL_RUST* (attend,kv,chunk_rows,pick,commit,prefix,layout: default; 0: the C++ kernels, the way back; 1: all parts; or another list of the parts
#   attend, kv, slots, chunk_rows, tile_rows, keep_front, pick, commit, prefix and layout,
#   see tt/fused/small_rust.py) runs the small kernels that only move rows, tiles and experts in safe Rust, with the same
#   toolchain, 7c41e62 or later for launches that don't cost the host more. The same bytes. slots, tile_rows and keep_front
#   are in C++ by default: a launch of theirs takes a few us longer in Rust.
#
# NC95_PREFILL_JOIN*, NC95_PREFILL_SKIP_CACHED* (1: default here with the paged pool, 2 streams or more and a plugin that
#   can do it; 0: the way back, one prompt per step and every chunk from the start; the model's own default is 0).
#   JOIN: waiting prompts that have at most NC95_PREFILL_JOIN_TOKENS (2048) tokens left to compute in total are prefilled
#   together and share the upload of the streamed experts: the same tokens, the last of them starts sooner, running
#   replies pause once and longer instead of several times. SKIP_CACHED: a long prompt's chunks start at its cached prefix.
#   Both need the plugin of q38fn/prefill-join-plugin. With an older one under NC95_VLLM_PLUGIN_SRC the default is 0; a 1
#   given by hand is kept and changes no schedule. The launch line says which it is.
#
# TT_METAL_SHARE_KERNEL_CACHE* (1: default; 0: the way back, each checkout compiles its own) takes the kernels in
#   tt-metal's cache that another checkout compiled from the same sources, so the first start from a new folder doesn't
#   compile them all again. A ttnn build from before the switch ignores it.
#
# Sampling: greedy and temperature >= 0.05 with top_p 1 and no top_k sample on the device with MTP, each request at its
# own min_p (the model declares device_min_p; the plugin admits min_p with MTP on). v1 limitation: penalties and
# logprobs (vLLM's host sampler) and top_p < 1 / top_k (the model's host fallback) decode one token per step without
# MTP, and at --max-num-seqs 2-4 such a request turns the other requests' steps into ordinary decodes too.

set -euo pipefail

TOOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="$(dirname "$TOOLS_DIR")"
REPO_ROOT="$(cd "$MODEL_DIR/../../../.." && pwd)"

mode="${1:-}"
[[ $# -gt 0 ]] && shift
case "$mode" in
    serve | env) ;;
    offline)
        if [[ $# -lt 1 ]]; then
            echo "nc95_vllm_serve.sh: offline needs a script" >&2
            exit 2
        fi
        ;;
    *)
        echo "usage: nc95_vllm_serve.sh {serve [vllm serve args] | offline SCRIPT [args] | env [vllm serve args]}" >&2
        exit 2
        ;;
esac

venv="${NC95_VLLM_VENV:-/data/venvs/vllm-q38fn}"
if [[ ! -f "$venv/activate-q38fn.sh" ]]; then
    echo "nc95_vllm_serve.sh: no $venv/activate-q38fn.sh (set NC95_VLLM_VENV)" >&2
    exit 2
fi
plugin_src="${NC95_VLLM_PLUGIN_SRC:-/data/q38fn-ws/plugin-nc95/src}"
if [[ -n "$plugin_src" ]]; then
    if [[ ! -d "$plugin_src/vllm_tt_plugin" ]]; then
        echo "nc95_vllm_serve.sh: no vllm_tt_plugin under NC95_VLLM_PLUGIN_SRC=$plugin_src" >&2
        exit 2
    fi
    export PYTHONPATH="$plugin_src${PYTHONPATH:+:$PYTHONPATH}" # (the activation puts this workspace first)
fi
export Q38_WS="$REPO_ROOT"
set +u
# shellcheck disable=SC1091
source "$venv/activate-q38fn.sh"
set -u

export NC95_CHECKPOINT="${NC95_CHECKPOINT:-/data/models/NemoChonk-Nano-95B-A7B-Preview}"
export QWEN38_TP=2
export TT_VISIBLE_DEVICES=0,1
export TT_MESH_GRAPH_DESC_PATH="${TT_MESH_GRAPH_DESC_PATH:-/data/config/p150_x2_400g_mesh_graph_descriptor.textproto}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONNOUSERSITE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export EXTRA_MODELS_DIR="$MODEL_DIR/vllm_bundle"
nc95_class="NemoChonkForCausalLM=models.demos.blackhole.nc95.tools.nc95_vllm:NC95ForCausalLM"
case ",${TT_MODEL_CLASS_OVERRIDES:-}," in
    *",NemoChonkForCausalLM="* | *",TTNemoChonkForCausalLM="*) ;;
    *) export TT_MODEL_CLASS_OVERRIDES="${TT_MODEL_CLASS_OVERRIDES:+$TT_MODEL_CLASS_OVERRIDES,}$nc95_class" ;;
esac
export NC95_SPEC_DEPTH="${NC95_SPEC_DEPTH:-2}"
if [[ ! "$NC95_SPEC_DEPTH" =~ ^[1-7]$ ]]; then
    echo "nc95_vllm_serve.sh: NC95_SPEC_DEPTH must be 1-7, got '$NC95_SPEC_DEPTH'" >&2
    exit 2
fi

# The kernels in Rust and their toolchain (see NC95_GDP_STEP_RUST, NC95_ROUTE_RUST, NC95_DSA_SELECT_RUST, NC95_XIDX_RUST,
# the three of the norms, NC95_LN_RUST, NC95_RESID_RUST and NC95_RESID_ROWS_RUST, NC95_GDP_PREFILL_RUST, NC95_PAGE_ROWS_RUST,
# NC95_SAMPLER_RUST, NC95_SMALL_RUST and NC95_MOE_GROUPED_RUST above)
export NC95_GDP_STEP_RUST="${NC95_GDP_STEP_RUST:-1}" NC95_ROUTE_RUST="${NC95_ROUTE_RUST:-1}"
export NC95_DSA_SELECT_RUST="${NC95_DSA_SELECT_RUST:-1}" NC95_XIDX_RUST="${NC95_XIDX_RUST:-1}"
export NC95_LN_RUST="${NC95_LN_RUST:-1}" NC95_RESID_RUST="${NC95_RESID_RUST:-1}" NC95_RESID_ROWS_RUST="${NC95_RESID_ROWS_RUST:-1}"
export NC95_GDP_PREFILL_RUST="${NC95_GDP_PREFILL_RUST:-1}" NC95_PAGE_ROWS_RUST="${NC95_PAGE_ROWS_RUST:-1}"
for name in NC95_GDP_STEP_RUST NC95_ROUTE_RUST NC95_DSA_SELECT_RUST NC95_XIDX_RUST NC95_LN_RUST NC95_RESID_RUST NC95_RESID_ROWS_RUST NC95_GDP_PREFILL_RUST NC95_PAGE_ROWS_RUST; do
    if [[ "${!name}" != 0 && "${!name}" != 1 ]]; then
        echo "nc95_vllm_serve.sh: $name must be 0 or 1, got '${!name}'" >&2
        exit 2
    fi
done
export NC95_SAMPLER_RUST="${NC95_SAMPLER_RUST:-argmax,ctl,sample,unshard,mask}"
case "$NC95_SAMPLER_RUST" in
    0) sampler_note="sampler in C++ (NC95_SAMPLER_RUST=0)" ;;
    1) ;;
    *) [[ "$NC95_SAMPLER_RUST" =~ ^(argmax|ctl|sample|unshard|mask)(,(argmax|ctl|sample|unshard|mask))*$ ]] || { echo "nc95_vllm_serve.sh: NC95_SAMPLER_RUST must be 0, 1 or a list of argmax,ctl,sample,unshard,mask, got '$NC95_SAMPLER_RUST'" >&2; exit 2; } ;;
esac
export NC95_SMALL_RUST="${NC95_SMALL_RUST:-attend,kv,chunk_rows,pick,commit,prefix,layout}"
case "$NC95_SMALL_RUST" in
    0) small_note="small kernels in C++ (NC95_SMALL_RUST=0)" ;;
    1) ;;
    *) [[ "$NC95_SMALL_RUST" =~ ^(attend|kv|slots|chunk_rows|tile_rows|keep_front|pick|commit|prefix|layout)(,(attend|kv|slots|chunk_rows|tile_rows|keep_front|pick|commit|prefix|layout))*$ ]] || { echo "nc95_vllm_serve.sh: NC95_SMALL_RUST must be 0, 1 or a list of attend,kv,slots,chunk_rows,tile_rows,keep_front,pick,commit,prefix,layout, got '$NC95_SMALL_RUST'" >&2; exit 2; } ;;
esac
export NC95_MOE_GROUPED_RUST="${NC95_MOE_GROUPED_RUST:-dispatch,gemm,combine}"
case "$NC95_MOE_GROUPED_RUST" in
    0) moe_note="MoE of prompts in C++ (NC95_MOE_GROUPED_RUST=0)" ;;
    1 | dispatch | gemm | combine | dispatch,gemm | dispatch,combine | gemm,combine | dispatch,gemm,combine) ;;
    *) echo "nc95_vllm_serve.sh: NC95_MOE_GROUPED_RUST must be 0, 1 or a list of dispatch,gemm,combine in this order, got '$NC95_MOE_GROUPED_RUST'" >&2; exit 2 ;;
esac
if [[ "$NC95_GDP_STEP_RUST" == 1 || "$NC95_ROUTE_RUST" == 1 || "$NC95_DSA_SELECT_RUST" == 1 || "$NC95_XIDX_RUST" == 1 ||
    "$NC95_LN_RUST" == 1 || "$NC95_RESID_RUST" == 1 || "$NC95_RESID_ROWS_RUST" == 1 || "$NC95_GDP_PREFILL_RUST" == 1 ||
    "$NC95_PAGE_ROWS_RUST" == 1 || "$NC95_SAMPLER_RUST" != 0 || "$NC95_SMALL_RUST" != 0 || "$NC95_MOE_GROUPED_RUST" != 0 ]]; then
    export TT_METAL_RUST_TOOLCHAIN="${TT_METAL_RUST_TOOLCHAIN:-/data/tools/tt-rust-toolchain-7c41e62}"
    if [[ ! -x "$TT_METAL_RUST_TOOLCHAIN/bin/tt-rust-kernel" || ! -f "$TT_METAL_RUST_TOOLCHAIN/python/ttnn_rust.py" ]]; then
        echo "nc95_vllm_serve.sh: no Rust toolchain in TT_METAL_RUST_TOOLCHAIN=$TT_METAL_RUST_TOOLCHAIN (bin/tt-rust-kernel," \
            "python/ttnn_rust.py). Set it, or NC95_GDP_STEP_RUST=0, NC95_ROUTE_RUST=0, NC95_DSA_SELECT_RUST=0, NC95_XIDX_RUST=0," \
            "NC95_LN_RUST=0, NC95_RESID_RUST=0, NC95_RESID_ROWS_RUST=0, NC95_GDP_PREFILL_RUST=0, NC95_PAGE_ROWS_RUST=0, NC95_SAMPLER_RUST=0, NC95_SMALL_RUST=0 and NC95_MOE_GROUPED_RUST=0 for the C++ kernels" >&2
        exit 2
    fi
    if [[ "$NC95_MOE_GROUPED_RUST" == 1 || "$NC95_MOE_GROUPED_RUST" == *gemm* ]] && ! grep -qs "pub fn matmul_column<" "$TT_METAL_RUST_TOOLCHAIN/rust/safe/compute.rs"; then
        echo "nc95_vllm_serve.sh: NC95_MOE_GROUPED_RUST=$NC95_MOE_GROUPED_RUST needs a Rust toolchain with matmul_column, TT_METAL_RUST_TOOLCHAIN=$TT_METAL_RUST_TOOLCHAIN has none (dispatch,combine: the product in C++)" >&2
        exit 2
    fi
    if [[ "$NC95_XIDX_RUST" == 1 ]] && ! grep -qs "pub fn announced(" "$TT_METAL_RUST_TOOLCHAIN/rust/safe/links.rs"; then
        echo "nc95_vllm_serve.sh: NC95_XIDX_RUST=1 needs a Rust toolchain with announced, TT_METAL_RUST_TOOLCHAIN=$TT_METAL_RUST_TOOLCHAIN has none (NC95_XIDX_RUST=0: the C++ kernels)" >&2
        exit 2
    fi
    if [[ "$NC95_PAGE_ROWS_RUST" == 1 ]] && ! grep -rqs "pub fn table(" "$TT_METAL_RUST_TOOLCHAIN/rust/safe"; then
        echo "nc95_vllm_serve.sh: NC95_PAGE_ROWS_RUST=1 needs a Rust toolchain with tables in L1, TT_METAL_RUST_TOOLCHAIN=$TT_METAL_RUST_TOOLCHAIN has none (NC95_PAGE_ROWS_RUST=0: the C++ kernel)" >&2
        exit 2
    fi
    if [[ "$NC95_SAMPLER_RUST" != 0 ]] && ! grep -qs "pub fn change_half_rows<" "$TT_METAL_RUST_TOOLCHAIN/rust/safe/tiles.rs"; then
        echo "nc95_vllm_serve.sh: NC95_SAMPLER_RUST=$NC95_SAMPLER_RUST needs a Rust toolchain with change_half_rows, TT_METAL_RUST_TOOLCHAIN=$TT_METAL_RUST_TOOLCHAIN has none (NC95_SAMPLER_RUST=0: the C++ kernels)" >&2
        exit 2
    fi
    if [[ "$NC95_SMALL_RUST" != 0 ]] && ! grep -qs "^def kept(" "$TT_METAL_RUST_TOOLCHAIN/python/ttnn_rust.py"; then
        echo "nc95_vllm_serve.sh: NC95_SMALL_RUST=$NC95_SMALL_RUST needs a Rust toolchain with kept programs, TT_METAL_RUST_TOOLCHAIN=$TT_METAL_RUST_TOOLCHAIN has none (NC95_SMALL_RUST=0: the C++ kernels)" >&2
        exit 2
    fi
    if [[ "$NC95_RESID_RUST" == 1 ]] && ! grep -qs "pub fn segments<" "$TT_METAL_RUST_TOOLCHAIN/rust/safe/data_movement.rs"; then
        echo "nc95_vllm_serve.sh: NC95_RESID_RUST=1 needs a Rust toolchain with r.segments, TT_METAL_RUST_TOOLCHAIN=$TT_METAL_RUST_TOOLCHAIN has none (NC95_RESID_RUST=0: the C++ kernel)" >&2
        exit 2
    fi
    export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$TT_METAL_RUST_TOOLCHAIN/python"
fi
if [[ "$NC95_GDP_STEP_RUST" == 1 ]]; then gdp_note="GDP step in Rust (toolchain $TT_METAL_RUST_TOOLCHAIN)"; else gdp_note="GDP step in C++ (NC95_GDP_STEP_RUST=0)"; fi
if [[ "$NC95_GDP_PREFILL_RUST" == 1 ]]; then gdp_note+="; GDP of prompts in Rust (toolchain $TT_METAL_RUST_TOOLCHAIN)"; else gdp_note+="; GDP of prompts in C++ (NC95_GDP_PREFILL_RUST=0)"; fi
if [[ "$NC95_MOE_GROUPED_RUST" != 0 ]]; then moe_note="MoE of prompts in Rust: $NC95_MOE_GROUPED_RUST (toolchain $TT_METAL_RUST_TOOLCHAIN)"; fi
if [[ "$NC95_PAGE_ROWS_RUST" == 1 ]]; then page_note="page rows in Rust (toolchain $TT_METAL_RUST_TOOLCHAIN)"; else page_note="page rows in C++ (NC95_PAGE_ROWS_RUST=0)"; fi
if [[ "$NC95_SAMPLER_RUST" == 1 ]]; then sampler_note="sampler in Rust: all parts (toolchain $TT_METAL_RUST_TOOLCHAIN)"
elif [[ "$NC95_SAMPLER_RUST" != 0 ]]; then sampler_note="sampler in Rust: $NC95_SAMPLER_RUST (toolchain $TT_METAL_RUST_TOOLCHAIN)"; fi
if [[ "$NC95_SMALL_RUST" == 1 ]]; then small_note="small kernels in Rust: all parts (toolchain $TT_METAL_RUST_TOOLCHAIN)"
elif [[ "$NC95_SMALL_RUST" != 0 ]]; then small_note="small kernels in Rust: $NC95_SMALL_RUST (toolchain $TT_METAL_RUST_TOOLCHAIN)"; fi
if [[ "$NC95_ROUTE_RUST" == 1 ]]; then route_note="router tail in Rust (toolchain $TT_METAL_RUST_TOOLCHAIN)"; else route_note="router tail in C++ (NC95_ROUTE_RUST=0)"; fi
export NC95_XIDX_RUST_ORDER="${NC95_XIDX_RUST_ORDER:-1}"
case "$NC95_XIDX_RUST_ORDER" in
    1) order_note="with their own core order" ;;
    0) order_note="with the C++ kernels' core order (NC95_XIDX_RUST_ORDER=0)" ;;
    *) echo "nc95_vllm_serve.sh: NC95_XIDX_RUST_ORDER must be 0 or 1, got '$NC95_XIDX_RUST_ORDER'" >&2; exit 2 ;;
esac
if [[ "$NC95_XIDX_RUST" == 1 ]]; then xidx_note="experts in Rust (toolchain $TT_METAL_RUST_TOOLCHAIN) $order_note"; else xidx_note="experts in C++ (NC95_XIDX_RUST=0)"; fi
norms_rust="" norms_cpp=""
for name in NC95_LN_RUST:LayerNorm NC95_RESID_RUST:residual-step NC95_RESID_ROWS_RUST:residual-prompt; do
    switch="${name%%:*}"
    if [[ "${!switch}" == 1 ]]; then norms_rust+=" ${name#*:}"; else norms_cpp+=" ${name#*:} ($switch=0)"; fi
done
norms_note=""
[[ -n "$norms_rust" ]] && norms_note+="; norms in Rust:$norms_rust (toolchain $TT_METAL_RUST_TOOLCHAIN)"
[[ -n "$norms_cpp" ]] && norms_note+="; norms in C++:$norms_cpp"

export TT_METAL_SHARE_KERNEL_CACHE="${TT_METAL_SHARE_KERNEL_CACHE:-1}"
if [[ "$TT_METAL_SHARE_KERNEL_CACHE" != 0 && "$TT_METAL_SHARE_KERNEL_CACHE" != 1 ]]; then
    echo "nc95_vllm_serve.sh: TT_METAL_SHARE_KERNEL_CACHE must be 0 or 1, got '$TT_METAL_SHARE_KERNEL_CACHE'" >&2
    exit 2
fi
if [[ "$TT_METAL_SHARE_KERNEL_CACHE" == 1 ]]; then share_note="compiled kernels shared between checkouts, if the ttnn build can (TT_METAL_SHARE_KERNEL_CACHE=1)"
else share_note="compiled kernels per checkout (TT_METAL_SHARE_KERNEL_CACHE=0)"; fi

# The target set-up is the default (N38; the user made it the server's default 2026-12-25): the shared paged KV pool
# on (NC95_KV_PAGED* 1) with NC95_KV_POOL_TOKENS* 524288 rows, --max-num-seqs 4 (packed lanes on that pool; 1 with
# NC95_VLLM_MTP=0, where more than one stream is refused as before; offline: 1, as its LLM kwargs), the expert cache NC95_EXPERT_CACHE* on (K128 slots x 14 cached MoE layers, the
# model's default; its CPU MoE on NC95_EXPERT_CACHE_CPU_THREADS* 24 workers), resident decode traces in a 192 MB region
# and chunked prefill (both follow from the pool below), and the pool-minus-reserve --max-model-len. Every value above
# is overridable as before (an explicit value wins). The way back to the earlier set-up (one stream, all experts
# resident, per-lane KV caches): NC95_KV_PAGED=0. With the pool off the launcher's defaults are that set-up's: one
# stream, NC95_EXPERT_CACHE unset (off), no pool size; NC95_EXPERT_CACHE=on still turns the cache on by itself.
# The model's own defaults (tt/, tools/nc95_vllm*.py) stay off: tests, benches and references open without the launcher.
export NC95_KV_PAGED="${NC95_KV_PAGED:-1}"
if [[ "$NC95_KV_PAGED" != 0 && "$NC95_KV_PAGED" != 1 ]]; then
    echo "nc95_vllm_serve.sh: NC95_KV_PAGED must be 0 or 1, got '$NC95_KV_PAGED'" >&2
    exit 2
fi
max_num_seqs=1
if [[ "$NC95_KV_PAGED" == 1 ]]; then
    export NC95_KV_POOL_TOKENS="${NC95_KV_POOL_TOKENS:-524288}"
    export NC95_EXPERT_CACHE="${NC95_EXPERT_CACHE:-on}"
    [[ "$mode" != offline && "${NC95_VLLM_MTP:-1}" != 0 ]] && max_num_seqs=4
fi
case "$(printf '%s' "${NC95_EXPERT_CACHE:-}" | tr '[:upper:]' '[:lower:]')" in
    "" | 0 | off | none) ;;
    *) export NC95_EXPERT_CACHE_CPU_THREADS="${NC95_EXPERT_CACHE_CPU_THREADS:-24}" ;;
esac
user_max_model_len=""
user_host=0
user_spec=0
user_gen=0
if [[ "$mode" != offline ]]; then
    user_args=("$@")
    for ((i = 0; i < ${#user_args[@]}; i++)); do
        case "${user_args[i]}" in
            --max-num-seqs) max_num_seqs="${user_args[i + 1]:-}" ;;
            --max-num-seqs=*) max_num_seqs="${user_args[i]#*=}" ;;
            --max-model-len) user_max_model_len="${user_args[i + 1]:-}" ;;
            --max-model-len=*) user_max_model_len="${user_args[i]#*=}" ;;
            --host | --host=*) user_host=1 ;;
            --speculative-config | --speculative-config=*) user_spec=1 ;;
            --generation-config | --generation-config=*) user_gen=1 ;;
        esac
    done
fi
if [[ ! "$max_num_seqs" =~ ^[1-4]$ ]]; then
    echo "nc95_vllm_serve.sh: --max-num-seqs must be 1 to 4, got '$max_num_seqs'" >&2
    exit 2
fi
# N54 S3b: 3-4 streams are packed lanes on the shared paged pool (4 flat 131k caches do not fit)
if ((max_num_seqs > 2)) && [[ "${NC95_KV_PAGED:-0}" != 1 ]]; then
    echo "nc95_vllm_serve.sh: --max-num-seqs $max_num_seqs needs the shared paged KV pool (NC95_KV_PAGED=1)" >&2
    exit 2
fi
if ((user_spec)); then
    echo "nc95_vllm_serve.sh: the launcher sets --speculative-config (K = NC95_SPEC_DEPTH; NC95_VLLM_MTP=0 for none)" >&2
    exit 2
fi
# Short prompts together and skipped chunks (NC95_PREFILL_JOIN, NC95_PREFILL_SKIP_CACHED above)
prefill_default=0
prefill_why=""
if [[ "$NC95_KV_PAGED" != 1 ]]; then prefill_why=": needs the paged pool"
elif ((max_num_seqs < 2)); then prefill_why=": one stream"
elif [[ ! -f "$plugin_src/vllm_tt_plugin/prefill_join.py" || ! -f "$plugin_src/vllm_tt_plugin/prefill_hint.py" ]]; then
    prefill_why=": the plugin can't, it needs q38fn/prefill-join-plugin"
else prefill_default=1; fi
export NC95_PREFILL_JOIN="${NC95_PREFILL_JOIN:-$prefill_default}"
export NC95_PREFILL_SKIP_CACHED="${NC95_PREFILL_SKIP_CACHED:-$prefill_default}"
for name in NC95_PREFILL_JOIN NC95_PREFILL_SKIP_CACHED; do
    if [[ "${!name}" != 0 && "${!name}" != 1 ]]; then
        echo "nc95_vllm_serve.sh: $name must be 0 or 1, got '${!name}'" >&2
        exit 2
    fi
done
prefill_note="short prompts together $NC95_PREFILL_JOIN, cached chunks skipped $NC95_PREFILL_SKIP_CACHED$prefill_why"
default_len=262080
# N54 S2: with the paged KV pool (NC95_KV_PAGED=1) the lanes share one pool sized from --max-model-len, so either
# stream may reach the B=1 length; without it two lanes hold 131k each, as before
[[ "$max_num_seqs" == 2 && "${NC95_KV_PAGED:-0}" != 1 ]] && default_len=131008
pool_note="KV caches per lane"
[[ "${NC95_KV_PAGED:-0}" == 1 ]] && pool_note="paged KV pool (NC95_KV_PAGED=1; at max_num_seqs 2-4 one pool shared by the streams, vLLM's account = pool - 2558 rows per stream)"
# N54 S2 item 3: NC95_KV_POOL_TOKENS fixes the shared pool's rows (2048-row blocks); the default --max-model-len is then
# the pool less every stream's reserve and the plugin's additions (tools/nc95_vllm_core.default_max_model_len, vLLM
# block assumed 2048), capped at one stream's 262080
if [[ "${NC95_KV_PAGED:-0}" == 1 && "$max_num_seqs" != 1 && -n "${NC95_KV_POOL_TOKENS:-}" ]]; then
    if [[ ! "$NC95_KV_POOL_TOKENS" =~ ^[0-9]+$ ]] || ((NC95_KV_POOL_TOKENS < 2048)); then
        echo "nc95_vllm_serve.sh: NC95_KV_POOL_TOKENS must be a row count >= 2048, got '$NC95_KV_POOL_TOKENS'" >&2
        exit 2
    fi
    k_=${NC95_SPEC_DEPTH:-2}
    pad_=$((3 * k_ - 1 > 511 ? 3 * k_ - 1 : 511))  # core.stream_reserve: max(PAD_ROWS, 3k - 1)
    pool_blocks_=$(((NC95_KV_POOL_TOKENS + 2047) / 2048))
    pool_len_=$((pool_blocks_ * 2048 - max_num_seqs * (2047 + pad_) - (max_num_seqs + 1) * 2048 - k_ - 1))
    default_len=$((pool_len_ < 262080 ? pool_len_ : 262080))
    pool_note="paged KV pool of $((pool_blocks_ * 2048)) rows (NC95_KV_POOL_TOKENS) shared by $max_num_seqs streams, vLLM's account = pool - 2558 rows per stream"
fi
MAX_MODEL_LEN="${user_max_model_len:-${NC95_VLLM_MAX_MODEL_LEN:-$default_len}}"
mtp="${NC95_VLLM_MTP:-1}"
if [[ "$mtp" != 0 && "$mtp" != 1 ]]; then
    echo "nc95_vllm_serve.sh: NC95_VLLM_MTP must be 0 or 1, got '$mtp'" >&2
    exit 2
fi
if [[ "$mtp" == 0 && "$max_num_seqs" != 1 ]]; then
    echo "nc95_vllm_serve.sh: --max-num-seqs $max_num_seqs runs the MTP lanes (NC95_VLLM_MTP=1)" >&2
    exit 2
fi
SPEC_CONFIG="{\"method\": \"mtp\", \"num_speculative_tokens\": $NC95_SPEC_DEPTH}"

cd "$REPO_ROOT"
view_root="${NC95_VLLM_VIEW_ROOT:-/data/models/nc95-cache/vllm-view}"
VIEW="$(python -m models.demos.blackhole.nc95.tools.nc95_vllm_core view "$NC95_CHECKPOINT" "$view_root")"
DEFAULTS="$(python -m models.demos.blackhole.nc95.tools.nc95_vllm_core defaults)"
export NC95_VLLM_PREFIX_CACHE="${NC95_VLLM_PREFIX_CACHE:-1}"
case "$NC95_VLLM_PREFIX_CACHE" in
    0|1|strict) ;;
    *) echo "nc95_vllm_serve.sh: NC95_VLLM_PREFIX_CACHE must be 0, 1 or strict" >&2; exit 2 ;;
esac
export NC95_VLLM_MISTRAL_COMPAT="${NC95_VLLM_MISTRAL_COMPAT:-1}"
compat_note="mistral_common grammar compat shim off (NC95_VLLM_MISTRAL_COMPAT=0: chat completions fail with vLLM 0.31.0 + mistral_common >= 1.13)"
if [[ "$NC95_VLLM_MISTRAL_COMPAT" == 1 ]]; then
    export PYTHONPATH="$TOOLS_DIR/vllm_compat:$PYTHONPATH"
    # the sitecustomize installs it in this check too (exit 87 if it does not apply)
    compat_note="$(python -c 'import nc95_mistral_compat as c; print(c.describe())')" || {
        echo "nc95_vllm_serve.sh: the mistral compat shim refused this environment (NC95_VLLM_MISTRAL_COMPAT=1)" >&2
        exit 2
    }
elif [[ "$NC95_VLLM_MISTRAL_COMPAT" != 0 ]]; then
    echo "nc95_vllm_serve.sh: NC95_VLLM_MISTRAL_COMPAT must be 0 or 1" >&2
    exit 2
fi
table_default="$NC95_VLLM_MISTRAL_COMPAT"  # NC95_VLLM_PARSER_CACHE above
export NC95_VLLM_PARSER_CACHE="${NC95_VLLM_PARSER_CACHE:-$table_default}"
if [[ "$NC95_VLLM_PARSER_CACHE" != 0 && "$NC95_VLLM_PARSER_CACHE" != 1 ]]; then
    echo "nc95_vllm_serve.sh: NC95_VLLM_PARSER_CACHE must be 0 or 1, got '$NC95_VLLM_PARSER_CACHE'" >&2
    exit 2
fi
if [[ "$NC95_VLLM_MISTRAL_COMPAT" == 0 ]]; then table_note="parser table 0 (NC95_VLLM_MISTRAL_COMPAT=0: the shim is not loaded)"
else table_note="$(python -c 'import nc95_parser_table as t; print(t.describe())')" || table_note="parser table unknown (its check failed)"; fi
export NC95_VLLM_MODEL="$VIEW"

# Kernel-config ring (N41, q38fn GL1): NC95_KERNEL_CONFIG_EXTRA_KIB* (default 64, 0-512) KiB more per-core L1 for the
# ring of runtime args and kernel binaries, as worker_l1_size = the Blackhole default (1,460,288) minus that; 0 passes
# no worker_l1_size (the tt-metal default ring). tt/runtime.mesh_open_l1_params is the same rule for the eager tools.
kc_extra="${NC95_KERNEL_CONFIG_EXTRA_KIB:-64}"
if [[ ! "$kc_extra" =~ ^[0-9]{1,3}$ ]] || ((10#$kc_extra > 512)); then
    echo "nc95_vllm_serve.sh: NC95_KERNEL_CONFIG_EXTRA_KIB must be an integer 0-512, got '$kc_extra'" >&2
    exit 2
fi
kc_extra=$((10#$kc_extra))
export NC95_KERNEL_CONFIG_EXTRA_KIB="$kc_extra"
l1_kwargs=""
l1_note="worker_l1_size default (kernel-config ring +0 KiB)"
if ((kc_extra > 0)); then
    l1_kwargs=", \"worker_l1_size\": $((1460288 - kc_extra * 1024))"
    l1_note="worker_l1_size $((1460288 - kc_extra * 1024)) (kernel-config ring +$kc_extra KiB)"
fi
# trace region (MB per card): NC95_TRACE_MB, else 192 with resident decode traces (NC95_TRACE_RESIDENT=1, N52; the
# paged pool NC95_KV_PAGED=1 turns them on below, so it gets 192 too: N38, coordinator 12-25), else 64 (tt/runtime.TRACE_MB)
trace_mb="${NC95_TRACE_MB:-}"
if [[ -z "$trace_mb" ]]; then
    if [[ "${NC95_TRACE_RESIDENT:-0}" == 1 || "${NC95_KV_PAGED:-0}" == 1 ]]; then trace_mb=192; else trace_mb=64; fi
fi
if [[ ! "$trace_mb" =~ ^[0-9]{1,4}$ ]]; then
    echo "nc95_vllm_serve.sh: NC95_TRACE_MB must be an integer (MB), got '$trace_mb'" >&2
    exit 2
fi
TT_CONFIG='{"tt": {"l1_small_size": 24576, "trace_region_size": '"$((10#$trace_mb * 1048576))"', "sample_on_device_mode": "all"'"$l1_kwargs"'}}'
# N38 (T2, 12-25; q38fn qwen38_vllm_serve.sh's num_command_queues + pinned cache): with the expert cache on
# (NC95_EXPERT_CACHE), tt.num_command_queues 2 (the cuts' reads and the streamed uploads run on cq 1) and, with
# streaming, TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES* = stream.pinned_cache_bytes(cached layers) (the host images stay
# pinned; an explicit value wins). The model refuses a streaming open without either (tools/nc95_vllm_core.cache_launch
# is the rule; tt/stream.require_stream_launch the check). Cache off: nothing here changes the launch.
read -r cache_cqs cache_pinned < <(python -m models.demos.blackhole.nc95.tools.nc95_vllm_core cache-launch) || {
    echo "nc95_vllm_serve.sh: the expert cache settings did not parse (NC95_EXPERT_CACHE*)" >&2
    exit 2
}
cache_note=""
if [[ "$cache_cqs" == 2 ]]; then
    TT_CONFIG="${TT_CONFIG%\}\}}, \"num_command_queues\": 2}}"
    [[ "$cache_pinned" != - ]] && export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES="$cache_pinned"
    cache_note="; expert cache: 2 command queues, pinned cache ${TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES:-tt-metal default} bytes, CPU MoE ${NC95_EXPERT_CACHE_CPU_THREADS:-model default} threads"
fi
# Host memory preflight (N38, coordinator 12-25): the streamed layers' pinned images, their files in the page cache (the
# CPU MoE's misses read them), the prefix store's budget and the rest of the process, against MemAvailable
# (tools/nc95_vllm_core.host_memory has the numbers and their source). env mode prints it; serve and offline stop if short.
read -r mem_ok mem_line < <(python -m models.demos.blackhole.nc95.tools.nc95_vllm_core host-memory) || {
    echo "nc95_vllm_serve.sh: the host memory preflight failed" >&2
    exit 2
}
if [[ "$mem_ok" != ok && "$mode" != env ]]; then
    echo "nc95_vllm_serve.sh: not enough free host memory for this launch: $mem_line. Free memory, or lower the need:" \
        "NC95_VLLM_PREFIX_BUDGET_GB (prefix store, GiB), NC95_EXPERT_CACHE_LAYERS (fewer streamed layers) or" \
        "NC95_KV_PAGED=0 (the earlier set-up: no expert cache)" >&2
    exit 2
fi
spec_args=()
spec_kwargs=""
if [[ "$mtp" == 1 ]]; then
    spec_args=(--speculative-config "$SPEC_CONFIG")
    spec_kwargs=", \"speculative_config\": $SPEC_CONFIG"
fi
host_args=(--host 127.0.0.1)
((user_host)) && host_args=()
gen_args=(--generation-config auto)
((user_gen)) && gen_args=()
# NC95_VLLM_PARSERS* (1: default; 0: test launches only): 0 drops --reasoning-parser / --tool-call-parser /
#   --enable-auto-tool-choice. With vLLM 0.31.0 either mistral parser attaches a lark grammar (structured_outputs) to
#   every chat request (tools/n35_chat_grammar_check.py); N53 applies it on the device, with MTP. A plugin older than
#   q38fn/nc95-n53-plugin answers those chats with a 400 on MTP launches. 0 serves chat with no reasoning split (the
#   thinking is in content), no tool calls and no automatic grammar.
parsers="${NC95_VLLM_PARSERS:-1}"
case "$parsers" in
    1) parser_args=(--reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice)
       parser_note="parsers: reasoning + tools (mistral; the automatic chat grammar needs plugin q38fn/nc95-n53-plugin on MTP: N53)" ;;
    0) parser_args=()
       parser_note="parsers OFF (NC95_VLLM_PARSERS=0, test launch: thinking in content, no tool calls)" ;;
    *) echo "nc95_vllm_serve.sh: NC95_VLLM_PARSERS must be 0 or 1, got '$parsers'" >&2; exit 2 ;;
esac
# N54 S3a (user 2026-12-25): with the paged pool (NC95_KV_PAGED=1) vLLM chunks prompts, one prompt under way (the
# class declares supports_chunked_prefill + prefill_reads_whole_sequence, tools/nc95_vllm_core.capabilities): chunks
# of 8192 tokens (the prefill pass) while other requests run, one decode step of the running requests after every
# chunk, a step budget of one context. Chunked prefill needs resident decode traces (N52, NC95_TRACE_RESIDENT=1),
# turned on here with the pool; the model refuses the launch without them.
chunk_args=()
chunk_kwargs=""
chunk_note="whole prompts (no chunked prefill)"
if [[ "${NC95_KV_PAGED:-0}" == 1 ]]; then
    export NC95_TRACE_RESIDENT=1
    TT_CONFIG="${TT_CONFIG%\}\}}, \"decode_interleave_prefill_steps\": 1, \"decode_interleave_decode_steps\": 1}}"
    chunk_args=(--enable-chunked-prefill --long-prefill-token-threshold 8192 --max-num-batched-tokens "$MAX_MODEL_LEN")
    chunk_kwargs=", \"enable_chunked_prefill\": true, \"long_prefill_token_threshold\": 8192, \"max_num_batched_tokens\": $MAX_MODEL_LEN"
    chunk_note="chunked prefill (8192-token chunks while other requests run, 1 decode step per chunk; resident decode traces)"
fi
export NC95_VLLM_LLM_KWARGS="{\"config_format\": \"hf\", \"tokenizer\": \"$VIEW\", \"tokenizer_mode\": \"mistral\", \"max_model_len\": $MAX_MODEL_LEN, \"max_num_seqs\": 1, \"enable_prefix_caching\": false$spec_kwargs$chunk_kwargs, \"additional_config\": $TT_CONFIG}"
serve=(vllm serve "$VIEW" --config-format hf --tokenizer "$VIEW" --tokenizer-mode mistral
    --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$max_num_seqs" --no-enable-prefix-caching "${spec_args[@]}"
    "${chunk_args[@]}" "${gen_args[@]}"
    "${parser_args[@]}" "${host_args[@]}"
    --additional-config "$TT_CONFIG")

# (the 1-2 stream text as before S3b: a launch without the pool stays byte-identical)
if ((max_num_seqs > 2)); then v1_note="max_num_seqs 2-4 slow the other requests' steps too"
else v1_note="max_num_seqs 2 slow the other request's steps too"; fi
if [[ "$NC95_DSA_SELECT_RUST" == 0 ]]; then select_note="DSA selection by the ops (NC95_DSA_SELECT_RUST=0)"
elif [[ "$NC95_KV_PAGED" == 0 ]]; then select_note="DSA selection by the ops (NC95_KV_PAGED=0: the Rust kernel needs the paged pool)"
else select_note="DSA selection in Rust (toolchain $TT_METAL_RUST_TOOLCHAIN)"; fi
summary="nc95 vLLM launch: max_num_seqs $max_num_seqs, max_model_len $MAX_MODEL_LEN, MTP $([[ $mtp == 1 ]] && echo "K=$NC95_SPEC_DEPTH" || echo off), sampling defaults: $DEFAULTS (the view's generation_config.json; per-request values win, min_p included), prefill segment ${NC95_PREFILL_SEG:-the model rule (free DRAM at open; logged)}, $l1_note, prefix cache $NC95_VLLM_PREFIX_CACHE (model-side; vLLM's off); $pool_note; $chunk_note; $gdp_note; $route_note; $select_note; $xidx_note$norms_note; $moe_note; $page_note; $sampler_note; $small_note; $prefill_note; $share_note; plugin ${plugin_src:-of the venv}; $compat_note; $table_note; $parser_note$cache_note; v1 limitation: penalties / logprobs / top_p<1 / top_k requests decode without MTP, and at $v1_note"
case "$mode" in
    env)
        echo "$summary"
        echo "$mem_ok $mem_line"
        env | grep -E '^(NC95_|QWEN38_TP|TT_|VLLM_|EXTRA_MODELS_DIR=|OMP_NUM_THREADS=|PYTHONPATH=|PYTHONNOUSERSITE=|VIRTUAL_ENV=)' | sort
        printf 'serve:'
        printf ' %q' "${serve[@]}"
        printf '\n'
        ;;
    serve)
        echo "$summary" >&2
        echo "$mem_line" >&2
        exec "${serve[@]}" "$@"
        ;;
    offline)
        echo "$summary" >&2
        echo "$mem_line" >&2
        exec python "$@"
        ;;
esac
