#!/usr/bin/env bash
# Start the Qwen3.8-Flash-Next chat server on one 1x4 mesh of Blackhole chips (or the hybrid 1x2 / 1x1 meshes of two
# p150 cards), from this checkout's build.
#
#   tools/run_qwen38_chat_server.sh --profile tt-quietbox|p150-line|qb2|p150-x2-tp2|p150-x2-tp1 --checkpoint DIR
#                                   --cache-root DIR [options]
#
#   --profile tt-quietbox   QuietBox, 4x p150b in an ethernet ring (verified; opened as a 1x4 line through the shipped
#                           mesh graph descriptor)
#   --profile p150-line     4x p150 in one host as an ethernet line, ttnn's default descriptor; the route is
#                           derived at start
#   --profile qb2           p300-based box (QuietBox 2, or a 4x p300 host with --instance 0|1) -- UNTESTED, see README
#   --profile p150-x2-tp2   two p150 joined by one 400G cable: TP2 on the 1x2 line (FABRIC_1D, the shipped two-channel
#                           descriptor); text prefill and single-stream decode (--mtp drafts on the segmented
#                           traces, or the eager pass loop with QWEN38_HYBRID_DECODE=eager; no --lanes or images)
#   --profile p150-x2-tp1   one p150 (UMD's first card: KMD node 1 on the q38fn box): TP1 on the 1x1 mesh, no fabric;
#                           same scope as tp2; both listen on 127.0.0.1 unless --host names an address
#                           (both export QWEN38_TP; QWEN38_TTNN_CHECKOUT names the checkout whose build provides ttnn
#                           when it is not this one, e.g. a jj workspace of the model sharing one tt-metal build)
#   --devices A,B,C,D       run p150-line on these four KMD device nodes (four chips of a larger host); a container
#                           that presents exactly four nodes runs p150-line on them without it
#   --checkpoint DIR        the ModelScope checkpoint directory (tools/download_checkpoint.py)
#   --cache-root DIR        the converted weights, the BF4 expert cache, the model I/O cache, the JIT cache and the run
#                           directories (about 23 GB for 32k plus 69 GB of BF4 experts on the first start)
#   --allocated-context N   32768 (default) | 65536 | 131072 | 262144
#   --mtp K                 multi-token-prediction drafting depth, 3, 4 or 5 (greedy chunked-mode requests draft, and
#                           with --sampling sampled ones too); default 4 on p150-x2-tp2 / p150-x2-tp1, off on the
#                           four-device profiles; --mtp 0 turns it off
#   --no-mtp                the same as --mtp 0
#   --long-chunks           accepted for compatibility: the 128-row chunks are the server's default (combines with --mtp)
#   --prefill-slab ROWS     prefill in slabs of ROWS rows (a multiple of 128 in 256..2048; the MoE serves the multiples of 512)
#                           ahead of the 128-row chunks (off by default; implies --long-chunks; combines with --mtp)
#   --stream-min-rows N     TP1 / TP2: prompts of N or more rows run the streamed prefill, shorter ones the chunk driver
#                           (0: always stream; default QWEN38_STREAM_MIN_ROWS, else 1024; docs/PREFILL.md)
#   --no-sampling           serve greedy requests only (the default server takes --sampling: a request naming no
#                           sampling field is still the bitwise greedy stream, temperature > 0 samples)
#   --stall-seconds N       a request with no completed device step for N seconds ends the server with exit 1 so a
#                           supervisor restarts it (default 300; every decode step, prefill event and admission from
#                           the queue restarts the clock, so a long prompt never trips it); 0 disables the watchdog
#   --lanes B               serve up to B concurrent greedy requests through the MTP lane chain (needs --mtp and
#                           --no-sampling; B x (K + 1) <= 32 rows)
#   --lanes-stall-budget S  with --lanes: the admission work (seconds) the decoding lanes wait for before their pass
#                           runs between two segments of an admission; off: every admission runs whole (default 0.5)
#   --port N --host ADDR    default 8000 on 0.0.0.0
#   --acceptance            replay the shipped CPU greedy records (tools/acceptance/greedy-prompts.jsonl) at startup
#   --acceptance-prompts F  replay the records in F instead
#   --require-json-96       refuse to serve unless the json record matches the CPU 96/96
#   --acceptance-only       replay acceptance, write evidence and stop (requires --acceptance or --acceptance-prompts)
#   --prepare-only          build the BF4 expert cache (convert the missing layers) and stop; --bf4-stage-limit N
#                           converts at most N layers per run (resumable)
#   --serve-seconds N       stop after N seconds (default: until SIGTERM)
#   --python PATH           the interpreter that imports ttnn (default: <checkout>/python_env/bin/python)
#   --validate-only         run the checks and the CPU preparation, do not open the mesh
#   --prefill-mode M        chunked (default) | teacher_forced (every prompt token through the decode step)
#   --agreement-reference F --agreement-parts "P Q" --agreement-items "ID ID" --agreement-full-logits DIR
#                           teacher-force the reference corpus Q38-REF-v1 through the chain before READY and write
#                           the agreement records, the device column and its score against F (needs the sampled
#                           server; see tools/qwen38_reference_corpus.py)
#   QWEN38_DENSE_WEIGHT_DTYPE=bf8|bf16|bf4 (environment; default bf8): the resident dense matmul
#                           weights' dtype (ttnn/decode_matmul.py); the launcher passes it through and prints it
#   QWEN38_STREAM_MIN_ROWS=N (environment; TP1 / TP2): prompts of N or more rows run the streamed prefill, shorter
#                           ones the chunk driver (0: always stream; default TP1 / TP2 1024 / 672 with the chunk
#                           pipeline, 512 / 448 without); lower it on a host with a slower CPU (docs/PREFILL.md); printed when set
#
# The checkout this script lives in must be built (build_metal.sh, create_venv.sh); the server admits only a ttnn
# imported from it and records the checkout's commit, tree and extension digest as the runtime identity; a tree without
# git history (a CI image) names its commit in QWEN38_TT_METAL_SHA.
# Start it from any directory, the model directory included: relative path arguments are the
# caller's, and the interpreter runs from the repository root so the model's own ttnn/ package never shadows ttnn.
#
# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

readonly HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly MODEL_DIR="$(cd -- "$HERE/.." && pwd -P)"
readonly REPO_ROOT="$(cd -- "$MODEL_DIR/../../../.." && pwd -P)"
readonly SERVER="$HERE/qwen38_chat_server.py"
readonly DEVICE_ROOT=/dev/tenstorrent

die() { printf 'run_qwen38_chat_server: %s\n' "$*" >&2; exit 2; }
usage() { sed -n '2,67p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

profile= instance=0 devices= checkpoint= cache_root= allocated_context=32768 mtp=default port=8000 host= long_chunks=
prefill_slab= stream_min_rows=
acceptance= acceptance_prompts= require_json_96= acceptance_only= prepare_only= bf4_stage_limit=
serve_seconds= python= validate_only= prefill_mode=chunked sampling=1 stall_seconds=300 lanes= lanes_stall_budget=
agreement_reference= agreement_parts= agreement_items= agreement_full_logits=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile) profile=${2-}; shift 2 ;;
        --instance) instance=${2-}; shift 2 ;;
        --devices) devices=${2-}; shift 2 ;;
        --checkpoint) checkpoint=${2-}; shift 2 ;;
        --cache-root) cache_root=${2-}; shift 2 ;;
        --allocated-context) allocated_context=${2-}; shift 2 ;;
        --mtp) mtp=${2-}; shift 2 ;;
        --no-mtp) mtp=0; shift ;;
        --long-chunks) long_chunks=1; shift ;;
        --prefill-slab) prefill_slab=${2-}; shift 2 ;;
        --stream-min-rows) stream_min_rows=${2-}; shift 2 ;;
        --no-sampling) sampling=; shift ;;
        --stall-seconds) stall_seconds=${2-}; shift 2 ;;
        --lanes) lanes=${2-}; shift 2 ;;
        --lanes-stall-budget) lanes_stall_budget=${2-}; shift 2 ;;
        --port) port=${2-}; shift 2 ;;
        --host) host=${2-}; shift 2 ;;
        --acceptance) acceptance=1; shift ;;
        --acceptance-prompts) acceptance_prompts=${2-}; shift 2 ;;
        --require-json-96) require_json_96=1; shift ;;
        --acceptance-only) acceptance_only=1; shift ;;
        --prepare-only) prepare_only=1; shift ;;
        --bf4-stage-limit) bf4_stage_limit=${2-}; shift 2 ;;
        --serve-seconds) serve_seconds=${2-}; shift 2 ;;
        --python) python=${2-}; shift 2 ;;
        --prefill-mode) prefill_mode=${2-}; shift 2 ;;
        --validate-only) validate_only=1; shift ;;
        --agreement-reference) agreement_reference=${2-}; shift 2 ;;
        --agreement-parts) agreement_parts=${2-}; shift 2 ;;
        --agreement-items) agreement_items=${2-}; shift 2 ;;
        --agreement-full-logits) agreement_full_logits=${2-}; shift 2 ;;
        -h|--help) usage ;;
        *) die "unknown argument $1 (see --help)" ;;
    esac
done
[[ -n "$profile" && -n "$checkpoint" && -n "$cache_root" ]] || usage
[[ -d "$checkpoint" ]] || die "--checkpoint $checkpoint is not a directory"
[[ "$allocated_context" =~ ^(32768|65536|131072|262144)$ ]] || die "--allocated-context must be 32768, 65536, 131072 or 262144"
[[ "$instance" =~ ^[01]$ ]] || die "--instance must be 0 or 1"
[[ -z "$devices" || "$devices" =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ ]] || die "--devices must be four device nodes, e.g. 4,5,6,7"
[[ -z "$bf4_stage_limit" || "$bf4_stage_limit" =~ ^[1-9][0-9]*$ ]] || die "--bf4-stage-limit must be a positive integer"
[[ "$stall_seconds" =~ ^[0-9]+$ ]] || die "--stall-seconds must be a whole number of seconds (0 disables the watchdog)"
[[ -z "$lanes" || "$lanes" =~ ^[1-9][0-9]*$ ]] || die "--lanes must be a positive integer"
[[ -z "$acceptance" || -z "$acceptance_prompts" ]] || die "--acceptance and --acceptance-prompts are alternatives"
# The checkout whose build provides ttnn: this one, or QWEN38_TTNN_CHECKOUT (a model workspace sharing one build).
TTNN_ROOT="$REPO_ROOT"
if [[ -n "${QWEN38_TTNN_CHECKOUT:-}" ]]; then
    TTNN_ROOT="$(cd -- "$QWEN38_TTNN_CHECKOUT" && pwd -P)" || die "QWEN38_TTNN_CHECKOUT=$QWEN38_TTNN_CHECKOUT is not a directory"
fi
readonly TTNN_ROOT
[[ -z "${TT_METAL_HOME:-}" || "$(cd -- "$TT_METAL_HOME" && pwd -P)" == "$TTNN_ROOT" ]] \
    || die "TT_METAL_HOME=$TT_METAL_HOME is not the ttnn checkout ($TTNN_ROOT); unset it or run that checkout's launcher"
for name in checkpoint cache_root acceptance_prompts python agreement_reference agreement_full_logits; do
    [[ -z "${!name}" || "${!name}" == /* ]] || printf -v "$name" '%s/%s' "$PWD" "${!name}"
done
cd "$REPO_ROOT"  # from here on the real ttnn package comes first, not the model's own ttnn/
python=${python:-$TTNN_ROOT/python_env/bin/python}
[[ -x "$python" ]] || die "no python at $python: build this checkout (build_metal.sh, create_venv.sh) or pass --python"

case "$profile" in
    tt-quietbox)
        [[ "$instance" == 0 && -z "$devices" ]] || die "--instance and --devices do not apply to --profile tt-quietbox"
        hardware_profile=tt-quietbox visible_devices=0,1,2,3
        descriptor="$HERE/qb_p150_x4_1x4_line_mesh_graph_descriptor.textproto" ;;
    p150-line)
        [[ "$instance" == 0 ]] || die "--instance applies to --profile qb2"
        # UMD reads TT_VISIBLE_DEVICES as indices over the nodes present: 0..3 when the chips are all the host
        # presents (a container), else their node numbers (hardware_profiles.with_device_nodes; the server checks)
        present=$(ls -- "$DEVICE_ROOT" 2>/dev/null | grep -xE '[0-9]+' | sort -n | paste -sd, -) || present=
        if [[ -z "$devices" && "$present" =~ ^[0-9]+(,[0-9]+){3}$ && "$present" != 0,1,2,3 ]]; then devices=$present; fi
        visible_devices=${devices:-0,1,2,3}
        sorted=$(tr , '\n' <<<"$visible_devices" | sort -n | paste -sd, -)
        if [[ "$sorted" == "$present" ]]; then visible_devices=0,1,2,3; fi
        hardware_profile=p150-line descriptor= ;;
    qb2)
        [[ -z "$devices" ]] || die "--devices applies to --profile p150-line"
        printf 'run_qwen38_chat_server: the qb2 profile is UNTESTED (no QuietBox 2 was available); the first run prints the derived route to pin\n' >&2
        if [[ "$instance" == 0 ]]; then hardware_profile=tt-quietbox-2 visible_devices=0,1,2,3; else hardware_profile=tt-quietbox-2-instance-1 visible_devices=4,5,6,7; fi
        descriptor="$HERE/qb2_p300_1x4_line_mesh_graph_descriptor.textproto" ;;
    p150-x2-tp2)
        [[ "$instance" == 0 && -z "$devices" ]] || die "--instance and --devices do not apply to --profile p150-x2-tp2"
        hardware_profile=p150-x2-tp2 visible_devices=0,1 tp=2 default_host=127.0.0.1
        descriptor="$HERE/p150_x2_400g_1x2_line_mesh_graph_descriptor.textproto" ;;
    p150-x2-tp1)
        [[ "$instance" == 0 && -z "$devices" ]] || die "--instance and --devices do not apply to --profile p150-x2-tp1"
        # one card shown to the process (UMD's index 0), no descriptor: the 1x2 one cannot embed into one chip, and an
        # inherited one is unset below
        hardware_profile=p150-x2-tp1 visible_devices=0 tp=1 descriptor= default_host=127.0.0.1 ;;
    *) die "--profile must be tt-quietbox, p150-line, qb2, p150-x2-tp2 or p150-x2-tp1" ;;
esac
tp=${tp:-4}
# the p150-x2 profiles do not serve the LAN (the server refuses a non-loopback --host there); the others keep 0.0.0.0
host=${host:-${default_host:-0.0.0.0}}

# -- the checkout identity the server admits (printed here, proven there) -----------------------------------------
if [[ -e "$TTNN_ROOT/.git" ]]; then
    head=$(git -C "$TTNN_ROOT" rev-parse HEAD 2>/dev/null) || die "$TTNN_ROOT is not a git checkout"
    dirty=$(git -C "$TTNN_ROOT" status --porcelain=v1 --untracked-files=no | wc -l | tr -d ' ')
else  # a tree without git history, such as a CI image: the server admits the head declared in QWEN38_TT_METAL_SHA
    head=${QWEN38_TT_METAL_SHA:-} dirty=0
    [[ "$head" =~ ^[0-9a-f]{40}$ ]] \
        || die "$TTNN_ROOT has no git history: set QWEN38_TT_METAL_SHA to the commit it was built from"
fi
extension=$("$python" -c 'import ttnn._ttnn as m; print(m.__file__)') || die "$python cannot import ttnn"
case "$(readlink -f -- "$extension")" in
    "$TTNN_ROOT"/*) ;;
    *) die "$python imports ttnn from $extension, not from $TTNN_ROOT; build it or pass the checkout's --python" ;;
esac

# -- caches, run directory, environment ---------------------------------------------------------------------------------
label="c$allocated_context-$hardware_profile"
# Model-keyed caches (manifests.keyed_cache_root): the first model's caches stay at caches/; any other model's
# (QWEN38_MODEL) go under caches/<model key>/.
model_caches="$cache_root/caches"
if [[ -n "${QWEN38_MODEL:-}" && "$QWEN38_MODEL" != qwen38-flash-next ]]; then
    model_caches="$cache_root/caches/$QWEN38_MODEL"
fi
caches="$model_caches/$label"
run_dir="$cache_root/runs/q38-chat-server-$hardware_profile-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$caches/components" "$model_caches/bf4-experts" "$caches/model-io" "$cache_root/jit-cache" "$run_dir/tmp"

export TT_METAL_HOME="$TTNN_ROOT"
export TT_VISIBLE_DEVICES="$visible_devices"
export QWEN38_TP="$tp"
if [[ -n "$descriptor" ]]; then
    export TT_MESH_GRAPH_DESC_PATH="$descriptor"
elif [[ "$tp" != 4 ]]; then
    unset TT_MESH_GRAPH_DESC_PATH  # the 1x1 mesh: an inherited (two-card) descriptor cannot embed into one chip
fi
export TT_METAL_TRACE_ALLOC_TRACKING=1
export TT_METAL_CACHE="$cache_root/jit-cache"
export TT_METAL_LOGS_PATH="$run_dir/metal-logs"
export TMPDIR="$run_dir/tmp"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# the BF4 expert cache is keyed by the build identity inside; one root serves every allocated context
args=(
    --hardware-profile "$hardware_profile"
    --checkpoint "$checkpoint"
    --component-cache-root "$caches/components"
    --routed-bf4-scratch-root "$model_caches/bf4-experts"
    --model-io-cache-root "$caches/model-io"
    --phase-log "$run_dir/phase-markers.jsonl"
    --evidence "$run_dir"
    --allocated-context "$allocated_context"
    --prefill-mode "$prefill_mode"
    --host "$host" --port "$port"
)
[[ -z "$devices" ]] || args+=(--device-nodes "$devices")
if [[ "$mtp" == default ]]; then
    # TP1 / TP2 serve with MTP drafting at depth 4 (the validated hybrid form); the four-device profiles keep it opt-in
    if [[ "$tp" != 4 ]]; then mtp=4; else mtp=0; fi
fi
if [[ "$mtp" != 0 ]]; then
    [[ "$mtp" == 3 || "$mtp" == 4 || "$mtp" == 5 ]] || die "--mtp takes 3, 4 or 5 (0 or --no-mtp: off), got $mtp"
    args+=(--mtp "$mtp")
fi
if [[ "$tp" != 4 ]]; then
    # M5 decode expert cache: on by default on the validated launches (TP2, context <= 32768, 1-2 lanes);
    # QWEN38_EXPERT_CACHE=0 turns it off. Elsewhere off with one info line; an explicit QWEN38_EXPERT_CACHE there falls
    # back to off with one warning (QWEN38_EXPERT_CACHE_FALLBACK carries the reason into the chain's startup summary).
    # TP4 builds no hybrid experts: the cache's variables do nothing there.
    # shellcheck source=qwen38_pinned_cache.sh
    source "$HERE/qwen38_pinned_cache.sh"
    qwen38_expert_cache_gate "$tp" "$allocated_context" "${lanes:-1}"
    # D39: the MTP drafter's sampled-draft bf4 LM head, on by default on the validated launches (TP4 is not one);
    # QWEN38_MTP_DRAFT_LM_HEAD_DTYPE=bf8 turns it off.
    qwen38_draft_lm_head_gate "$tp" "$allocated_context" "${lanes:-1}" "$([[ "$mtp" == 0 ]] && echo 0 || echo 1)"
fi
if [[ "$tp" != 4 && -z "${TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES:-}" ]]; then
    # TP1 / TP2: the streamed prefill re-uploads every offloaded MoE layer per prompt from pinned BF4 cache pages; the
    # pins must outlive a prompt (below the offloaded bytes the LRU re-pins every layer every prompt, ~3x slower
    # uploads). The default follows the build's offloaded layers (tools/qwen38_pinned_cache.sh); an explicit value wins.
    # shellcheck source=qwen38_pinned_cache.sh
    source "$HERE/qwen38_pinned_cache.sh"
    TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=$(qwen38_pinned_cache_bytes "$tp" "$allocated_context" "${lanes:-1}" \
        "$([[ "$mtp" == 0 ]] && echo 0 || echo 1)" 0)
    export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES
fi
[[ -z "$long_chunks" ]] || args+=(--long-chunks)
if [[ -n "$prefill_slab" ]]; then
    [[ "$prefill_slab" =~ ^[0-9]+$ && $((prefill_slab % 128)) == 0 && "$prefill_slab" -ge 256 && "$prefill_slab" -le 2048 ]] \
        || die "--prefill-slab takes a multiple of 128 in 256..2048 (the MoE serves the multiples of 512; 2048 rows is the largest slab measured to serve), got $prefill_slab"
    args+=(--prefill-slab "$prefill_slab")
fi
if [[ -n "$stream_min_rows" ]]; then
    [[ "$stream_min_rows" =~ ^[0-9]+$ ]] || die "--stream-min-rows takes an integer >= 0 (0: always stream), got $stream_min_rows"
    args+=(--stream-min-rows "$stream_min_rows")
fi
[[ -z "$sampling" ]] || args+=(--sampling)
[[ "$stall_seconds" == 0 ]] || args+=(--stall-seconds "$stall_seconds")
[[ -z "$lanes" ]] || args+=(--lanes "$lanes")
[[ -z "$lanes_stall_budget" ]] || args+=(--lanes-stall-budget "$lanes_stall_budget")
[[ -z "$acceptance" ]] || args+=(--acceptance-prompts "$HERE/acceptance/greedy-prompts.jsonl")
[[ -z "$acceptance_prompts" ]] || args+=(--acceptance-prompts "$acceptance_prompts")
[[ -z "$acceptance_only" ]] || args+=(--acceptance-only)
[[ -z "$require_json_96" ]] || args+=(--require-json-96)
[[ -z "$prepare_only" ]] || args+=(--prepare-only)
[[ -z "$bf4_stage_limit" ]] || args+=(--bf4-stage-limit "$bf4_stage_limit")
[[ -z "$validate_only" ]] || args+=(--validate-only)
if [[ -n "$agreement_reference" ]]; then
    [[ -n "$sampling" ]] || die "--agreement-reference needs the sampled server (drop --no-sampling)"
    [[ -f "$agreement_reference" ]] || die "--agreement-reference $agreement_reference is not a file"
    args+=(--agreement-reference "$agreement_reference")
    if [[ -n "$agreement_parts" ]]; then read -r -a agreement_part_list <<<"$agreement_parts"; args+=(--agreement-parts "${agreement_part_list[@]}"); fi
    if [[ -n "$agreement_items" ]]; then read -r -a agreement_item_list <<<"$agreement_items"; args+=(--agreement-items "${agreement_item_list[@]}"); fi
    [[ -z "$agreement_full_logits" ]] || args+=(--agreement-full-logits "$agreement_full_logits")
else
    [[ -z "$agreement_parts$agreement_items$agreement_full_logits" ]] || die "--agreement-parts, --agreement-items and --agreement-full-logits need --agreement-reference"
fi

printf 'run_qwen38_chat_server: checkout %s (%s) head %s%s\n' "$REPO_ROOT" "$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null)" "$head" "$([[ "$dirty" == 0 ]] || printf ' (%s modified files)' "$dirty")" >&2
printf 'run_qwen38_chat_server: python %s, ttnn extension %s\n' "$python" "$extension" >&2
printf 'run_qwen38_chat_server: profile %s devices %s TP%s context %s MTP %s run %s\n' "$hardware_profile" "$visible_devices" "$tp" "$allocated_context" "$([[ "$mtp" == 0 ]] && printf off || printf 'depth %s' "$mtp")" "$run_dir" >&2
[[ -z "${QWEN38_STREAM_MIN_ROWS:-}" ]] || printf 'run_qwen38_chat_server: QWEN38_STREAM_MIN_ROWS=%s (streamed prefill cutoff, rows)\n' "$QWEN38_STREAM_MIN_ROWS" >&2
[[ -z "${QWEN38_DENSE_WEIGHT_DTYPE:-}" ]] || printf 'run_qwen38_chat_server: QWEN38_DENSE_WEIGHT_DTYPE=%s (resident dense matmul weights; default bf8)\n' "$QWEN38_DENSE_WEIGHT_DTYPE" >&2
if [[ -n "$serve_seconds" ]]; then
    exec timeout --signal=TERM "$serve_seconds" "$python" "$SERVER" "${args[@]}"
fi
exec "$python" "$SERVER" "${args[@]}"
