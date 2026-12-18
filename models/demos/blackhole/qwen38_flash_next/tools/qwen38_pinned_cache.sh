#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
#
# The default TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES of a TP1 / TP2 launch (M4 W39), derived from the build.
#
#   qwen38_pinned_cache.sh --tp 1|2 --context N [--seqs B] [--mtp] [--host-gib G] [--explain]
#       prints the byte count (--explain: the derivation on stderr too)
#   source qwen38_pinned_cache.sh; qwen38_pinned_cache_bytes TP CONTEXT SEQS MTP(0|1) HOST_GIB
#       the same as a shell function (run_qwen38_chat_server.sh and qwen38_vllm_serve.sh source it)
#   qwen38_draft_lm_head_gate TP CONTEXT SEQS MTP (sourced): the MTP drafter's sampled-draft bf4 LM head (D39), on by
#       default in a validated launch, off elsewhere; QWEN38_MTP_DRAFT_LM_HEAD_DTYPE=bf8 turns it off
#   qwen38_expert_cache_gate TP CONTEXT SEQS (sourced, before the pinned default): the expert cache's launch decision --
#       on by default in a validated launch (with the per-seqs resident list, or the long seqs-2 layout above 32768, and
#       the repo warm set), off elsewhere;
#       QWEN38_EXPERT_CACHE=0 turns it off; an explicit request in an unsupported launch falls back to off (one warning)
#
# The streamed prefill re-uploads every offloaded MoE layer per prompt from the BF4 cache's mmapped pages
# (ttnn/bf4.py, Qwen38BF4PrefillStreamer): 1.416 GB per layer (4 groups x 353,894,400 B, at TP1 and TP2). The pins
# must outlive a prompt: below the offloaded bytes the LRU evicts and re-pins every layer every prompt (uploads at
# ~10 GB/s host-blocked instead of ~30 GB/s: W38 measured 1.42-1.56 s per prompt on the 262k build, 21 offloaded
# layers = 29.7 GB, under the old fixed 24 GiB; 4k TTFT 3.2 -> 2.2 s with the cache above them).
#
# The residency map itself is decided in the process after the dense build (ttnn/hybrid.py plan_residency: free DRAM
# less the build's state, traces and workspace), so the launcher takes the offloaded count from the build:
#   TP2, by the tokens the build allocates per process (allocated context x sequences), measured on q38fn/main
#   1c0ad821 (two p150): 32k x 1 -> 16 offloaded (32 resident), 32k x 2 -> 18 (30), 262k x 1 -> 21 (27),
#   262k x 2 -> 24 (24); the buckets in between take the next measured point's count, 131k the 262k one less one.
#   With MTP the build offloads more: the MTP layer's MoE takes a resident slot, and its state and traces take DRAM
#   that grows with the tokens. Measured (MTP 4; `offloaded_count` of hybrid_expert_residency, out of 49 with the
#   MTP layer, which stays resident) on q38fn/main 0b4ad575, the same counts on 1c0ad821 where logged:
#   32k x 1 -> 18 (+2), 32k x 2 -> 21 (+3), 262k x 1 -> 23 (+2), 262k x 2 -> 28 (+4). So one sequence takes +2 at
#   any context; several take +3 up to 262144 tokens in all (131k x 2 and 3-4 sequences unmeasured) and +4 above.
#   TP1: every layer (48 backbone + the MTP layer; TP1 keeps ~11 resident at 32k).
# plus a margin of 2 layers (a residency that moves by a layer or two still fits), rounded up to a GiB; plus the TT
# host-swap KV connector's host_gib (its host entries are pinned through the same cache); bounded by half the host's
# RAM (MemTotal: 251 GB on the reference host; the experts' page cache, the CPU MoE and vLLM need the rest).
# An explicit TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES in the environment wins over all of this (the launchers keep it).
#
# With the M5 expert cache on (QWEN38_EXPERT_CACHE, ttnn/expert_cache.py) the build streams every non-resident layer,
# cached ones included (the cache's slots take the DRAM of the layers it gives up): the count is the 48 backbone
# layers less the QWEN38_RESIDENT_EXPERT_LAYERS list ("0,1,2,6-8" form; the MTP layer stays resident), or 48 without one.
# Each is counted at the full layer's bytes (an upper bound: the C3 complement path uploads half of a cached layer).
# The cache-off estimate above and TP1 (every layer) are unchanged.
#
# The cache limit is an LRU bound, not an allocation: only what is uploaded gets pinned (the offloaded layers' pages
# and the connector's entries), so a margin costs no memory by itself.

QWEN38_EXPERT_LAYER_BYTES=$((4 * 353894400))
QWEN38_PINNED_MARGIN_LAYERS=2

qwen38_expert_cache_streamed() {  # -> the streamed layers of an expert-cache build, or nothing when the cache is off
    local resident=${QWEN38_RESIDENT_EXPERT_LAYERS:-} count=0 part lo hi
    qwen38_expert_cache_on || return 0
    if [[ -z "$resident" ]]; then
        echo 48
        return
    fi
    IFS=',' read -ra parts <<<"$resident"
    for part in "${parts[@]}"; do
        part=${part// /}
        [[ -z "$part" ]] && continue
        if [[ "$part" == *-* ]]; then
            lo=${part%-*} hi=${part#*-}
            count=$((count + hi - lo + 1))
        else
            count=$((count + 1))
        fi
    done
    ((count > 48)) && count=48
    echo $((48 - count))
}

# The M5 expert cache (ttnn/expert_cache.py) is on by default where it is validated (M5 C4, default since C5): TP2, a
# launch length up to the 32k build (--max-model-len <= 32768), 1-2 sequences; and (FIT3) TP2 above 32768 at 2 sequences
# with the long layout below. Elsewhere it does not fit the DRAM the
# build plans for (C4 gate 5: TP1 and the 262k launch failed at start), so it stays off there. The chain checks the
# same allowlist (ttnn/expert_cache.py launch_support, SUPPORTED_*) and the same defaults (DEFAULT_RESIDENT, WARM_FILE).
QWEN38_EXPERT_CACHE_TP=2
QWEN38_EXPERT_CACHE_MAX_CONTEXT=32768
QWEN38_EXPERT_CACHE_MAX_SEQS=2
# FIT3: the long seqs-2 launch (--max-num-seqs 2 above 32768: the 384k pool) is validated with its own layout -- 85 slots
# per card per cached layer, the resident list below (+ the MTP layer), the other 41 backbone layers cached
# (expert_cache.py SUPPORTED_LONG_SEQS / LONG_SLOTS / LONG_RESIDENT). Seqs 1 and 3+ above 32768 stay off.
QWEN38_EXPERT_CACHE_LONG_SEQS=2
QWEN38_EXPERT_CACHE_LONG_SLOTS=85
QWEN38_EXPERT_CACHE_RESIDENT_LONG="0,1,2,6,7,10,13"
# The cache build's resident MoE layers per --max-num-seqs (M5 C2; the cache's slots take the DRAM of the rest)
QWEN38_EXPERT_CACHE_RESIDENT_1="0,1,2,6,7,8,10,11,13,18,22,26"
QWEN38_EXPERT_CACHE_RESIDENT_2="0,1,2,7,10,13"
# The warm start (M5 C1 hot sets, the ranking only): the repo file next to the cache's code
QWEN38_EXPERT_CACHE_WARM_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/ttnn/expert_cache_warm.json"

qwen38_expert_cache_on() {  # -> success when QWEN38_EXPERT_CACHE asks for the cache
    local cache=${QWEN38_EXPERT_CACHE:-}
    cache=${cache,,}
    [[ -n "$cache" && "$cache" != 0 && "$cache" != off && "$cache" != none ]]
}

qwen38_expert_cache_gate() {  # TP CONTEXT SEQS: the cache's launch decision (sourced; exports what it decides)
    # QWEN38_EXPERT_CACHE unset or empty (the default): on in a validated launch -- QWEN38_EXPERT_CACHE=1, the per-seqs
    #   resident list and the repo warm set unless they are set -- with one info line; off elsewhere (one info line,
    #   nothing exported: the cache-off launch).
    # 0 / off / none: nothing (the cache-off launch, byte for byte).
    # on / 1 / K slots (explicit): the same defaults where unset in a validated launch; elsewhere one warning and the
    #   fallback to off (QWEN38_EXPERT_CACHE=off, QWEN38_EXPERT_CACHE_FALLBACK=<reason> for the chain's startup
    #   summary; a resident list set with it is dropped, as a cache build's list can exceed what TP1 holds).
    # FIT3: the long seqs-2 launch takes its own layout (QWEN38_EXPERT_CACHE=85 for the default and for on / 1, the long
    #   resident list) and QWEN38_EXPERT_CACHE_AUTO=budget when the launcher chose the resident list (=free for the 32k
    #   lists): the chain then falls back to the cache-off build with one warning if that layout does not fit.
    local tp=$1 context=$2 seqs=${3:-1} why= explicit=1 resident long=0
    unset QWEN38_EXPERT_CACHE_FALLBACK QWEN38_EXPERT_CACHE_AUTO  # only this launch's own decision reaches the chain
    [[ -z "${QWEN38_EXPERT_CACHE:-}" ]] && explicit=0
    ((explicit)) && ! qwen38_expert_cache_on && return 0
    if [[ "$tp" != "$QWEN38_EXPERT_CACHE_TP" ]]; then
        why="TP${tp}"
    elif ! [[ "$seqs" =~ ^[0-9]+$ ]] || ((seqs < 1 || seqs > QWEN38_EXPERT_CACHE_MAX_SEQS)); then
        why="--max-num-seqs ${seqs}"
    elif ! [[ "$context" =~ ^[0-9]+$ ]]; then
        why="--max-model-len ${context}"
    elif ((context > QWEN38_EXPERT_CACHE_MAX_CONTEXT)); then
        if ((seqs == QWEN38_EXPERT_CACHE_LONG_SEQS)); then
            long=1
        else
            why="--max-model-len ${context} at --max-num-seqs ${seqs}"
        fi
    fi
    local validated="TP${QWEN38_EXPERT_CACHE_TP}, --max-model-len <= ${QWEN38_EXPERT_CACHE_MAX_CONTEXT} at --max-num-seqs 1-${QWEN38_EXPERT_CACHE_MAX_SEQS}, or above it at --max-num-seqs ${QWEN38_EXPERT_CACHE_LONG_SEQS}"
    # FIT2 trial opt-in: QWEN38_EXPERT_CACHE_UNVALIDATED=1 with an explicit cache request and an explicit resident list
    # lets a TP2 launch through the context / seqs limits (one warning; the chain's ttnn/expert_cache.py launch_support
    # reads the same variable). Without the resident list it falls back as below: no per-seqs default exists there.
    if [[ -n "$why" && "$why" != TP* && "${QWEN38_EXPERT_CACHE_UNVALIDATED:-}" == 1 ]] && ((explicit)); then
        if [[ -n "${QWEN38_RESIDENT_EXPERT_LAYERS:-}" ]]; then
            [[ -n "${QWEN38_EXPERT_CACHE_SETS:-}" ]] || export QWEN38_EXPERT_CACHE_SETS="$QWEN38_EXPERT_CACHE_WARM_FILE"
            echo "WARNING qwen38: expert cache on outside the validated launches (${why}; validated: ${validated}) by QWEN38_EXPERT_CACHE_UNVALIDATED=1: QWEN38_EXPERT_CACHE=${QWEN38_EXPERT_CACHE}, resident MoE layers ${QWEN38_RESIDENT_EXPERT_LAYERS}" >&2
            return 0
        fi
        why+="; QWEN38_EXPERT_CACHE_UNVALIDATED=1 needs QWEN38_RESIDENT_EXPERT_LAYERS"
    fi
    if [[ -n "$why" ]]; then
        if ((!explicit)); then
            echo "INFO qwen38: expert cache off for this launch (${why}; it is on by default only with ${validated})" >&2
            return 0
        fi
        QWEN38_EXPERT_CACHE_FALLBACK="QWEN38_EXPERT_CACHE=${QWEN38_EXPERT_CACHE} is not supported with ${why} (validated: ${validated}); the expert cache is off for this launch"
        if [[ -n "${QWEN38_RESIDENT_EXPERT_LAYERS:-}" ]]; then
            # the resident list was the cache build's (C2: few resident layers, the cache's slots take the rest); the
            # cache-off build plans its own residency (a cache list can exceed what TP1 holds)
            QWEN38_EXPERT_CACHE_FALLBACK+=", with its QWEN38_RESIDENT_EXPERT_LAYERS=${QWEN38_RESIDENT_EXPERT_LAYERS} dropped (the build plans the residency)"
            unset QWEN38_RESIDENT_EXPERT_LAYERS
        fi
        echo "WARNING qwen38: ${QWEN38_EXPERT_CACHE_FALLBACK}" >&2
        export QWEN38_EXPERT_CACHE=off QWEN38_EXPERT_CACHE_FALLBACK
        return 0
    fi
    if ((long)); then
        # the long layout's slot count: the default and a plain on / 1 (128 slots would not fit beside the 384k pool)
        local asked=${QWEN38_EXPERT_CACHE:-}
        asked=${asked,,}
        [[ -z "$asked" || "$asked" == 1 || "$asked" == on ]] && export QWEN38_EXPERT_CACHE=$QWEN38_EXPERT_CACHE_LONG_SLOTS
    else
        ((explicit)) || export QWEN38_EXPERT_CACHE=1
    fi
    if [[ -z "${QWEN38_RESIDENT_EXPERT_LAYERS:-}" ]]; then
        if ((long)); then
            export QWEN38_RESIDENT_EXPERT_LAYERS="$QWEN38_EXPERT_CACHE_RESIDENT_LONG" QWEN38_EXPERT_CACHE_AUTO=budget
        else
            resident="QWEN38_EXPERT_CACHE_RESIDENT_${seqs}"
            export QWEN38_RESIDENT_EXPERT_LAYERS="${!resident}" QWEN38_EXPERT_CACHE_AUTO=free
        fi
    fi
    [[ -n "${QWEN38_EXPERT_CACHE_SETS:-}" ]] || export QWEN38_EXPERT_CACHE_SETS="$QWEN38_EXPERT_CACHE_WARM_FILE"
    echo "INFO qwen38: expert cache on ($([[ $explicit == 1 ]] && echo "QWEN38_EXPERT_CACHE=${QWEN38_EXPERT_CACHE}" || echo "the default with ${validated}")$( ((long)) && echo ", the long seqs-${seqs} layout: ${QWEN38_EXPERT_CACHE} slots per card per cached layer"); resident MoE layers ${QWEN38_RESIDENT_EXPERT_LAYERS}; QWEN38_EXPERT_CACHE=0 turns it off)" >&2
}

# D39: the MTP drafter's bf4 LM head copy (QWEN38_MTP_DRAFT_LM_HEAD_DTYPE, ttnn/decode_matmul.py), read only by the
# split form's sampled-draft twins (the passes whose next drafts are sampled draws; greedy and argmax-draft passes keep
# the bf8 verify head). On by default where it was measured to fit (D36: 171.6 MiB per card at TP2, beside the expert
# cache's 128 slots at --max-model-len 32768, 1-2 sequences); elsewhere (TP1, TP4, longer launches, more sequences) it
# would take DRAM the build gives to resident experts or the cache, so it stays off there with one info line.
QWEN38_DRAFT_LM_HEAD_TP=2
QWEN38_DRAFT_LM_HEAD_MAX_CONTEXT=32768
QWEN38_DRAFT_LM_HEAD_MAX_SEQS=2

qwen38_draft_lm_head_gate() {  # TP CONTEXT SEQS MTP: the drafter head copy's launch decision (sourced; exports it)
    # QWEN38_MTP_DRAFT_LM_HEAD_DTYPE unset or empty (the default): bf4 in a validated MTP launch (one info line); off
    #   elsewhere (one info line when MTP is on, nothing exported: the drafter shares the verify head).
    # Set (bf4 / bf8 / bf16 / off ...): kept as given; bf8 or off is the kill switch (no copy, the D37 forms exactly).
    local tp=$1 context=$2 seqs=${3:-1} mtp=${4:-1} why=
    [[ -n "${QWEN38_MTP_DRAFT_LM_HEAD_DTYPE:-}" ]] && return 0
    [[ "$mtp" == 0 ]] && return 0
    if [[ "$tp" != "$QWEN38_DRAFT_LM_HEAD_TP" ]]; then
        why="TP${tp}"
    elif ! [[ "$context" =~ ^[0-9]+$ ]] || ((context > QWEN38_DRAFT_LM_HEAD_MAX_CONTEXT)); then
        why="--max-model-len ${context}"
    elif ! [[ "$seqs" =~ ^[0-9]+$ ]] || ((seqs < 1 || seqs > QWEN38_DRAFT_LM_HEAD_MAX_SEQS)); then
        why="--max-num-seqs ${seqs}"
    fi
    local validated="TP${QWEN38_DRAFT_LM_HEAD_TP}, --max-model-len <= ${QWEN38_DRAFT_LM_HEAD_MAX_CONTEXT}, --max-num-seqs 1-${QWEN38_DRAFT_LM_HEAD_MAX_SEQS}"
    if [[ -n "$why" ]]; then
        echo "INFO qwen38: sampled-draft bf4 LM head off for this launch (${why}; it is on by default only with ${validated})" >&2
        return 0
    fi
    export QWEN38_MTP_DRAFT_LM_HEAD_DTYPE=bf4
    echo "INFO qwen38: sampled-draft bf4 LM head on (the default with ${validated}; QWEN38_MTP_DRAFT_LM_HEAD_DTYPE=bf8 turns it off)" >&2
}

qwen38_offloaded_layers() {  # TP CONTEXT SEQS MTP -> the build's offloaded MoE layers (estimate, see above)
    local tp=$1 context=$2 seqs=$3 mtp=$4 tokens offloaded
    if [[ "$tp" == 1 ]]; then
        echo 49
        return
    fi
    offloaded=$(qwen38_expert_cache_streamed)
    if [[ -n "$offloaded" ]]; then
        echo "$offloaded"
        return
    fi
    tokens=$((context * seqs))
    if ((tokens <= 32768)); then
        offloaded=16
    elif ((tokens <= 65536)); then
        offloaded=18
    elif ((tokens <= 131072)); then
        offloaded=20
    elif ((tokens <= 262144)); then
        offloaded=21
    elif ((tokens <= 524288)); then
        offloaded=24
    else
        offloaded=48
    fi
    if ((mtp)); then
        if ((seqs <= 1)); then
            offloaded=$((offloaded + 2))
        elif ((tokens <= 262144)); then
            offloaded=$((offloaded + 3))
        else
            offloaded=$((offloaded + 4))
        fi
    fi
    ((offloaded > 49)) && offloaded=49
    echo "$offloaded"
}

qwen38_pinned_cache_bytes() {  # TP CONTEXT SEQS MTP(0|1) HOST_GIB -> bytes
    local tp=$1 context=$2 seqs=${3:-1} mtp=${4:-0} host_gib=${5:-0}
    local offloaded experts gib total mem_kib bound
    offloaded=$(qwen38_offloaded_layers "$tp" "$context" "$seqs" "$mtp")
    experts=$(((offloaded + QWEN38_PINNED_MARGIN_LAYERS) * QWEN38_EXPERT_LAYER_BYTES))
    gib=$(((experts + (1 << 30) - 1) >> 30))
    total=$(((gib + host_gib) << 30))
    mem_kib=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || true)
    if [[ "$mem_kib" =~ ^[0-9]+$ ]]; then
        bound=$((((mem_kib << 10) / 2) >> 30 << 30))
        if ((total > bound)); then
            echo "qwen38_pinned_cache: ${total} B (${offloaded} offloaded layers + ${QWEN38_PINNED_MARGIN_LAYERS} margin = ${gib} GiB, host_gib ${host_gib}) exceeds half the host RAM; bounded to ${bound} B" >&2
            total=$bound
        fi
    fi
    if [[ -n "${QWEN38_PINNED_EXPLAIN:-}" ]]; then
        echo "qwen38_pinned_cache: TP${tp} context ${context} x ${seqs} seqs mtp ${mtp}: ${offloaded} offloaded layers + ${QWEN38_PINNED_MARGIN_LAYERS} margin x ${QWEN38_EXPERT_LAYER_BYTES} B = ${gib} GiB, + host_gib ${host_gib} -> ${total} B" >&2
    fi
    echo "$total"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    tp= context= seqs=1 mtp=0 host_gib=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --tp) tp=${2-}; shift 2 ;;
            --context) context=${2-}; shift 2 ;;
            --seqs) seqs=${2-}; shift 2 ;;
            --mtp) mtp=1; shift ;;
            --host-gib) host_gib=${2-}; shift 2 ;;
            --explain) export QWEN38_PINNED_EXPLAIN=1; shift ;;
            *) echo "usage: qwen38_pinned_cache.sh --tp 1|2 --context N [--seqs B] [--mtp] [--host-gib G] [--explain]" >&2; exit 2 ;;
        esac
    done
    [[ "$tp" == 1 || "$tp" == 2 ]] || { echo "qwen38_pinned_cache.sh: --tp must be 1 or 2" >&2; exit 2; }
    [[ "$context" =~ ^[0-9]+$ && "$seqs" =~ ^[0-9]+$ && "$host_gib" =~ ^[0-9]+$ ]] \
        || { echo "qwen38_pinned_cache.sh: --context, --seqs and --host-gib take integers" >&2; exit 2; }
    qwen38_pinned_cache_bytes "$tp" "$context" "$seqs" "$mtp" "$host_gib"
fi
