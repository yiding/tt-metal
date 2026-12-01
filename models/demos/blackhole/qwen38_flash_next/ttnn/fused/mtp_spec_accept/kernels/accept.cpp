// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// D26: the sampled MTP pass decided on one core, speculative sampling over D21's device-sampled drafts.
//
// Laws (both the device sampler's, sampler_tail's sample.cpp bit for bit: integer table weights, exact prefix sums,
// theta = fl32(u * S)): p_j over verify row j's candidate row (from the split head's readback row), q_j over the
// candidate row draft d_{j+1} was drawn from (the D21 wide row the previous draft landed).  q_j(lane i) is the exact
// count of the 2**24 uniforms n * 2**-24 the sampler maps to lane i, found by binary search with the sampler's own
// fp32 multiply: N(c) = #{n : fl32(fl32(n * 2**-24) * fl32(S)) < c}.
//
// Per pass a host-written control row (fp32 [1,1,1,32]):
//   lane 0 mode: 0 greedy copy (the head's device verdict, as decide_greedy writes it), 1 point mass (fused/mtp_accept's
//   rule), 2 speculative with q from source A, 3 speculative with q from source B;
//   lanes 1 .. k+1: u_0 .. u_{k-1}, v; lanes 8 .. 8+k-1: the uniforms the incoming drafts were drawn with;
//   lanes 16 .. 31: the next drafts' uniforms (copied into the draft sampler's 16-lane uniforms row).
// Speculative: every draft is first re-derived from its q row and uniform (any miss, or q(d) = 0, sends the whole pass
// to the point-mass rule: exact for any drafts).  Row j accepts d iff n_j * S_p * c < w * 2**48 (u_j = n_j 2**-24 <
// p/q exactly, in integers).  The first rejection draws x from r(x) = max(0, w_x 2**24 - c_x S_p) over p's kept lanes
// (exact integers; the rejected draft has r = 0): the first lane whose prefix exceeds floor(n_v * R / 2**24).  Full
// acceptance draws from the bonus row with v (theta rule).
// Outputs: the split verify's decision buffers (accept tile, accept index, next token, alignment lanes), the 16-lane
// statistics row, and (modes 1-3) the draft sampler's uniforms row and q_index (a * row_width + lane).
// Named compile-time args: cb_stage, rows (k + 1), lanes (32 x TP), table_size, head_offset (floats into the head row),
// qa_offset / qb_offset (floats into the q sources: the first q row).  Compile-time args: TensorAccessorArgs of head,
// drafts, qa, qb, policy, table, control, accept_tile, accept_index, next_token, alignment, stats, sampler_uniforms,
// q_index.  Runtime args: the fourteen addresses in that order.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t lanes = get_named_compile_time_arg_val("lanes");
constexpr uint32_t table_size = get_named_compile_time_arg_val("table_size");
constexpr uint32_t head_offset = get_named_compile_time_arg_val("head_offset");
constexpr uint32_t qa_offset = get_named_compile_time_arg_val("qa_offset");
constexpr uint32_t qb_offset = get_named_compile_time_arg_val("qb_offset");
constexpr uint32_t drafts = rows - 1;
constexpr uint32_t shard_lanes = 32;
constexpr uint32_t row_words = 2 * lanes;  // one candidate row: values and ids per shard
constexpr uint32_t row_bytes = row_words * 4;
constexpr uint32_t fp32_tile_bytes = 4096;
constexpr uint32_t grain = 64;
constexpr uint32_t token_row_bytes = 32 * 4;
constexpr uint32_t stats_lanes = 16;
constexpr uint32_t max_top_k = shard_lanes;
constexpr uint32_t head_fixed = 2 + 32;  // a, t', 32 argmaxes
constexpr uint32_t head_words = head_fixed + rows * row_words;
constexpr uint32_t q_words = drafts * row_words;

constexpr uint32_t round_grain(uint32_t bytes) { return (bytes + grain - 1) / grain * grain; }
// an unaligned span of `words` read through its 64-byte aligned superset: at most 60 bytes in front of it
constexpr uint32_t span_bytes(uint32_t words) { return round_grain(grain + words * 4); }

constexpr uint32_t stage_tile = 0;
constexpr uint32_t stage_head = fp32_tile_bytes;
constexpr uint32_t stage_qa = stage_head + span_bytes(head_words);
constexpr uint32_t stage_qb = stage_qa + span_bytes(q_words);
constexpr uint32_t stage_drafts = stage_qb + span_bytes(q_words);
constexpr uint32_t stage_policy = stage_drafts + token_row_bytes;
constexpr uint32_t stage_control = stage_policy + grain;
constexpr uint32_t stage_alignment = stage_control + token_row_bytes;
constexpr uint32_t stage_stats = stage_alignment + token_row_bytes;
constexpr uint32_t stage_index = stage_stats + grain;
constexpr uint32_t stage_next_token = stage_index + grain;
constexpr uint32_t stage_sampler_uniforms = stage_next_token + grain;
constexpr uint32_t stage_q_index = stage_sampler_uniforms + grain;
constexpr uint32_t stage_table = stage_q_index + round_grain(row_bytes);
constexpr uint32_t stage_work = stage_table + max_top_k * grain;
// work words: the row scratch, then two kept sets (P, Q), Q's thresholds, the residual weights (64-bit as two words)
constexpr uint32_t work_values = stage_work / 4, work_ids = work_values + lanes, work_keys = work_ids + lanes;
constexpr uint32_t work_chunk = work_keys + lanes;
constexpr uint32_t set_words = 4 * max_top_k;  // sorted ids, sorted values, weights, inclusive
constexpr uint32_t work_p = work_chunk + max_top_k, work_q = work_p + set_words;
constexpr uint32_t work_below = work_q + set_words;  // N(C_i) of the Q set's lanes, max_top_k + 1
constexpr uint32_t work_r_lo = work_below + max_top_k + 1, work_r_hi = work_r_lo + max_top_k;
constexpr uint32_t work_end = work_r_hi + max_top_k;
constexpr uint32_t stage_bytes = work_end * 4;
static_assert(rows >= 2 && rows <= 6, "a pass has 1..5 drafts and its bonus row");
static_assert(lanes % shard_lanes == 0 && lanes >= shard_lanes && lanes <= 4 * shard_lanes, "1..4 shards of 32");

// control lanes
constexpr uint32_t ctl_mode = 0, ctl_accept = 1, ctl_previous = 8, ctl_next = 16, next_lanes = 16;
// statistics lanes
constexpr uint32_t stat_mode = 0;        // the rule that decided (2/3 -> 1 after a draft miss)
constexpr uint32_t stat_requested = 1;   // the control row's mode
constexpr uint32_t stat_accepted = 2;    // a*
constexpr uint32_t stat_token = 3;       // x*
constexpr uint32_t stat_resampled = 4;   // x* drawn from a rejected row
constexpr uint32_t stat_miss = 5;        // bit j: draft j + 1 is not its q row's draw at its uniform (or q = 0)
constexpr uint32_t stat_guard = 6;       // bit j: p row j's kept minimum did not clear the shard floor
constexpr uint32_t stat_kept = 7;        // the drawing row's kept count
constexpr uint32_t stat_ratio = 8;       // fp32 min(1, p/q) (speculative) or p (point mass) per evaluated row, 5 lanes
constexpr uint32_t stat_draws = 13;      // uniforms of the acceptance row the rule consumed (a* + 2 or k + 1)

constexpr uint32_t uniform_scale = 1u << 24;

union Bits {
    float value;
    uint32_t word;
};

FORCE_INLINE uint32_t key_of(uint32_t bits) {
    bits = (bits & 0x7FFFFFFFu) ? bits : 0u;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

FORCE_INLINE float as_float(uint32_t bits) {
    Bits pun;
    pun.word = bits;
    return pun.value;
}

FORCE_INLINE uint32_t as_bits(float value) {
    Bits pun;
    pun.value = value;
    return pun.word;
}

// D29: the data-movement cores are rv32im (no F): every float op is a soft-float call.  These are the bit-exact
// integer forms of the casts / compares the kernel makes on its hot paths.
// static_cast<uint32_t>(float) (truncation; libgcc's __fixunssfsi: 0 for negatives) for |x| < 2**32
FORCE_INLINE uint32_t trunc_u32(uint32_t bits) {
    if (bits & 0x80000000u) {
        return 0;
    }
    const int32_t e = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    if (e < 0) {
        return 0;
    }
    const uint32_t mantissa = (bits & 0x7FFFFFu) | 0x800000u;
    return e >= 23 ? mantissa << (e - 23) : mantissa >> (23 - e);
}
// the largest integer m with float(m) <= x, for x >= 0 below 2**32 (x < 0: no integer qualifies -> returns false)
FORCE_INLINE bool floor_u32(float x, uint32_t& m) {
    if (!(x >= 0.0f)) {
        return false;
    }
    m = trunc_u32(as_bits(x));
    return true;
}

namespace {

struct SamplingPolicy {
    uint32_t top_k;
    float top_p;
    float min_weight;
};

struct KeptSet {
    CoreLocalMem<volatile uint32_t> ids, values, weights, inclusive;
    uint32_t kept, total;
    bool guard_failed;
};

KeptSet set_at(CoreLocalMem<volatile uint32_t> words, uint32_t base) {
    return KeptSet{
        words + base,
        words + base + max_top_k,
        words + base + 2 * max_top_k,
        words + base + 3 * max_top_k,
        0,
        0,
        false};
}

// fl32(x * -1024) on bits: exact as an exponent shift and sign flip for normal x whose result stays normal (and +-0);
// subnormals, overflow, inf and NaN take the soft-float multiply (the same RNE result).
FORCE_INLINE uint32_t times_minus_1024(uint32_t bits) {
    const uint32_t exponent = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFFFu) == 0) {
        return bits ^ 0x80000000u;
    }
    if (exponent >= 1 && exponent + 10 <= 254) {
        return (bits ^ 0x80000000u) + (10u << 23);
    }
    return as_bits(as_float(bits) * -1024.0f);
}

constexpr uint32_t float_bits_of_integer(uint32_t n) {  // n < 2**24, n > 0: the exact float's bits
    uint32_t e = 0;
    while ((n >> e) > 1) {
        ++e;
    }
    return ((127 + e) << 23) | ((n << (23 - e)) & 0x7FFFFFu);
}
constexpr uint32_t table_last_bits = float_bits_of_integer(table_size - 1);

// The sampler's kept set of the candidate row at `row_lanes` into `set` (sample.cpp's code: rank, table weights,
// prefix sums, top-p over the exclusive prefixes, min-p over the weights, at least one lane).
template <typename Table>
void build(
    CoreLocalMem<volatile uint32_t> row_lanes,
    CoreLocalMem<volatile uint32_t> words,
    const SamplingPolicy& policy,
    const Table& table,
    DataflowBuffer& stage,
    KeptSet& set) {
    const Noc noc;
    const uint32_t top_k = policy.top_k;
    CoreLocalMem<volatile uint32_t> values = words + work_values;
    CoreLocalMem<volatile uint32_t> ids = words + work_ids;
    CoreLocalMem<volatile uint32_t> keys = words + work_keys;
    CoreLocalMem<volatile uint32_t> chunk_offset = words + work_chunk;
    uint32_t floor_key = 0;
    for (uint32_t d = 0; d < lanes / shard_lanes; ++d) {
        uint32_t shard_min_key = 0xFFFFFFFFu;
        for (uint32_t c = 0; c < shard_lanes; ++c) {
            const uint32_t lane = d * shard_lanes + c;
            values[lane] = row_lanes[d * 2 * shard_lanes + c];
            ids[lane] = trunc_u32(row_lanes[d * 2 * shard_lanes + shard_lanes + c]);
            keys[lane] = key_of(values[lane]);
            if (keys[lane] < shard_min_key) {
                shard_min_key = keys[lane];
            }
        }
        if (shard_min_key > floor_key) {
            floor_key = shard_min_key;
        }
    }
    // D29: the top_k lanes by (key descending, id ascending), ties to the lower lane: one pass with a stable insertion
    // into a sorted list of top_k (was top_k selection passes over every lane); the same order lane for lane.
    uint64_t rank[max_top_k];
    uint32_t order[max_top_k];
    uint32_t filled = 0;
    for (uint32_t j = 0; j < lanes; ++j) {
        const uint64_t r = (static_cast<uint64_t>(keys[j]) << 32) | (0xFFFFFFFFu - ids[j]);
        if (filled == top_k && r <= rank[top_k - 1]) {
            continue;  // not above the current last (an equal rank keeps the earlier lane)
        }
        uint32_t at = filled < top_k ? filled++ : top_k - 1;
        while (at > 0 && rank[at - 1] < r) {
            rank[at] = rank[at - 1];
            order[at] = order[at - 1];
            --at;
        }
        rank[at] = r;
        order[at] = j;
    }
    for (uint32_t k = 0; k < top_k; ++k) {
        set.values[k] = values[order[k]];
        set.ids[k] = ids[order[k]];
    }
    const float s_max = as_float(set.values[0]);
    for (uint32_t k = 0; k < top_k; ++k) {
        const float below = as_float(set.values[k]) - s_max;
        const uint32_t scaled = times_minus_1024(as_bits(below));
        // scaled >= table_size - 1 -> the last entry; scaled > 0 -> trunc; else (<= 0, NaN) 0.  Positive floats order
        // as their bits, so the compares are integer compares (bit-exact with the float ones).
        uint32_t index;
        if ((scaled & 0x7FFFFFFFu) > 0x7F800000u || (scaled & 0x80000000u) || scaled == 0) {
            index = 0;
        } else if (scaled >= table_last_bits) {
            index = table_size - 1;
        } else {
            index = trunc_u32(scaled);
        }
        const uint32_t byte = index * 4;
        chunk_offset[k] = byte & (grain - 1);
        noc.async_read(
            table,
            stage,
            grain,
            {.page_id = 0, .offset_bytes = byte - chunk_offset[k]},
            {.offset_bytes = stage_table + k * grain});
    }
    noc.async_read_barrier();
    uint32_t running = 0;
    for (uint32_t k = 0; k < top_k; ++k) {
        set.weights[k] = static_cast<uint32_t>(as_float(words[(stage_table + k * grain + chunk_offset[k]) / 4]));
        running += set.weights[k];
        set.inclusive[k] = running;
    }
    const uint32_t total_top_k = running;
    const float tau = policy.top_p * static_cast<float>(total_top_k);  // RNE site 1
    // float(exclusive) <= tau  <=>  exclusive <= floor(tau) (integers < 2**24 are exact floats); likewise
    // float(w) >= min_weight  <=>  w >= ceil(min_weight) (min_weight <= 0: every lane)
    uint32_t tau_floor = 0;
    const bool tau_ok = floor_u32(tau, tau_floor);
    uint32_t weight_floor = 0;
    bool weight_none = false;
    if (policy.min_weight > 0.0f) {
        if (policy.min_weight >= 4294967296.0f) {
            weight_none = true;
        } else {
            weight_floor = trunc_u32(as_bits(policy.min_weight));
            if (static_cast<float>(weight_floor) < policy.min_weight) {
                ++weight_floor;
            }
        }
    }
    uint32_t kept_top_p = 0, kept_min_weight = 0;
    for (uint32_t j = 0; j < lanes; ++j) {
        const uint32_t exclusive = j < top_k ? set.inclusive[j] - set.weights[j] : total_top_k;
        if (tau_ok && exclusive <= tau_floor) {
            ++kept_top_p;
        }
        if (j < top_k && !weight_none && set.weights[j] >= weight_floor) {
            ++kept_min_weight;
        }
    }
    uint32_t kept = kept_top_p < kept_min_weight ? kept_top_p : kept_min_weight;
    if (kept < 1) {
        kept = 1;
    }
    set.kept = kept;
    set.total = set.inclusive[kept - 1];
    set.guard_failed = key_of(set.values[kept - 1]) <= floor_key;
}

// N(c): the uniforms n * 2**-24 whose sampler theta fl32(u * S) is below c (theta is non-decreasing in n).
uint32_t theta_below_search(uint32_t c, uint32_t total) {
    const float total_f = static_cast<float>(total);
    const float c_f = static_cast<float>(c);
    uint32_t low = 0, high = uniform_scale;
    while (low < high) {
        const uint32_t mid = (low + high) >> 1;
        const float u = static_cast<float>(mid) * 5.9604644775390625e-8f;  // exact: mid < 2**24, a power of two
        const float theta = u * total_f;                                       // the sampler's RNE site 2
        if (theta < c_f) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    return low;
}

// D29: N(c) in closed form (D25's _theta_below_closed, in integers): for c, total in [1, 2**24) fl32(x) >= c iff
// x > m, or x == m when fl32(c)'s mantissa is even, m = (prev_fl32(c) + c) / 2; x = n * total / 2**24, so with
// B = (prev + c) * 2**24 = 2c 2**24 - (2**e if c = 2**e else 2**(e+1)) (e = floor(log2 c)) the first n is
// ceil(B / 2 total) (even) or floor(B / 2 total) + 1 (odd: only e = 23 with c odd).  One 64 / 32 division instead of
// 24 soft-float steps; outside the domain (never for a kept set: weights < 2**19, at most 32 lanes) the search.
uint32_t theta_below(uint32_t c, uint32_t total) {
    if (c < 1 || c >= uniform_scale || total < 1 || total >= uniform_scale) {
        return theta_below_search(c, total);
    }
    const uint32_t e = 31u - static_cast<uint32_t>(__builtin_clz(c));
    const bool pow2 = (c & (c - 1)) == 0;
    const uint64_t b = (static_cast<uint64_t>(c) << 25) - (pow2 ? (1ull << e) : (1ull << (e + 1)));
    const uint64_t d = static_cast<uint64_t>(total) << 1;
    const bool odd = e == 23 && (c & 1u);
    const uint64_t n = odd ? b / d + 1 : (b + d - 1) / d;
    return n > uniform_scale ? uniform_scale : static_cast<uint32_t>(n);
}

// lane i of the Q set draws n in [start(i), end(i)): start(0) = 0, end(kept - 1) = 2**24, else N(C_i)
FORCE_INLINE uint32_t q_start(const KeptSet& q, uint32_t i) { return i == 0 ? 0 : theta_below(q.inclusive[i - 1], q.total); }
FORCE_INLINE uint32_t q_end(const KeptSet& q, uint32_t i) {
    return i + 1 >= q.kept ? uniform_scale : theta_below(q.inclusive[i], q.total);
}

FORCE_INLINE uint32_t lane_of(const KeptSet& set, uint32_t token) {
    for (uint32_t i = 0; i < set.kept; ++i) {
        if (set.ids[i] == token) {
            return i;
        }
    }
    return lanes;
}

FORCE_INLINE uint32_t uniform_n(uint32_t bits) { return static_cast<uint32_t>(as_float(bits) * 16777216.0f); }

// floor(n * a / 2**24) for n < 2**24, a < 2**48 (exact, 32 x 32 -> 64 multiplies only)
FORCE_INLINE uint64_t mul_shift24(uint32_t n, uint64_t a) {
    const uint32_t a_hi = static_cast<uint32_t>(a >> 24), a_lo = static_cast<uint32_t>(a & 0xFFFFFFu);
    return static_cast<uint64_t>(n) * a_hi + ((static_cast<uint64_t>(n) * a_lo) >> 24);
}

// The theta rule (mtp_accept's draw): the lane whose prefix first exceeds fl32(u * total), skipping lane `skip`.
uint32_t theta_draw(uint32_t uniform_bits, uint32_t skip, uint32_t total, const KeptSet& set, uint32_t& kept_out) {
    const float theta = as_float(uniform_bits) * static_cast<float>(total);
    uint32_t theta_floor = 0;
    const bool theta_ok = floor_u32(theta, theta_floor);  // float(running) <= theta  <=>  running <= floor(theta)
    uint32_t below = 0, count = 0, running = 0;
    for (uint32_t i = 0; i < set.kept; ++i) {
        if (i == skip) {
            continue;
        }
        running += set.weights[i];
        ++count;
        if (theta_ok && running <= theta_floor) {
            ++below;
        }
    }
    kept_out = set.kept;
    if (count == 0) {
        return set.ids[skip == 0 ? 1 : 0];
    }
    uint32_t lane = below < count - 1 ? below : count - 1;
    for (uint32_t i = 0; i < set.kept; ++i) {
        if (i == skip) {
            continue;
        }
        if (lane == 0) {
            return set.ids[i];
        }
        --lane;
    }
    return set.ids[set.kept - 1];
}

}  // namespace

void kernel_main() {
    constexpr auto head_args = TensorAccessorArgs<0>();
    constexpr auto drafts_args = TensorAccessorArgs<head_args.next_compile_time_args_offset()>();
    constexpr auto qa_args = TensorAccessorArgs<drafts_args.next_compile_time_args_offset()>();
    constexpr auto qb_args = TensorAccessorArgs<qa_args.next_compile_time_args_offset()>();
    constexpr auto policy_args = TensorAccessorArgs<qb_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<policy_args.next_compile_time_args_offset()>();
    constexpr auto control_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto accept_tile_args = TensorAccessorArgs<control_args.next_compile_time_args_offset()>();
    constexpr auto accept_index_args = TensorAccessorArgs<accept_tile_args.next_compile_time_args_offset()>();
    constexpr auto next_token_args = TensorAccessorArgs<accept_index_args.next_compile_time_args_offset()>();
    constexpr auto alignment_args = TensorAccessorArgs<next_token_args.next_compile_time_args_offset()>();
    constexpr auto stats_args = TensorAccessorArgs<alignment_args.next_compile_time_args_offset()>();
    constexpr auto uniforms_args = TensorAccessorArgs<stats_args.next_compile_time_args_offset()>();
    constexpr auto q_index_args = TensorAccessorArgs<uniforms_args.next_compile_time_args_offset()>();
    const auto head = TensorAccessor(head_args, get_arg_val<uint32_t>(0));
    const auto draft_row = TensorAccessor(drafts_args, get_arg_val<uint32_t>(1));
    const auto qa = TensorAccessor(qa_args, get_arg_val<uint32_t>(2));
    const auto qb = TensorAccessor(qb_args, get_arg_val<uint32_t>(3));
    const auto policy = TensorAccessor(policy_args, get_arg_val<uint32_t>(4));
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(5));
    const auto control = TensorAccessor(control_args, get_arg_val<uint32_t>(6));
    const auto accept_tile = TensorAccessor(accept_tile_args, get_arg_val<uint32_t>(7));
    const auto accept_index = TensorAccessor(accept_index_args, get_arg_val<uint32_t>(8));
    const auto next_token = TensorAccessor(next_token_args, get_arg_val<uint32_t>(9));
    const auto alignment = TensorAccessor(alignment_args, get_arg_val<uint32_t>(10));
    const auto stats = TensorAccessor(stats_args, get_arg_val<uint32_t>(11));
    const auto sampler_uniforms = TensorAccessor(uniforms_args, get_arg_val<uint32_t>(12));
    const auto q_index = TensorAccessor(q_index_args, get_arg_val<uint32_t>(13));

    const Noc noc;
    DataflowBuffer stage(cb_stage);
    stage.reserve_back(1);
    const uint32_t base = stage.get_write_ptr();
    CoreLocalMem<volatile uint32_t> words(base);

    constexpr uint32_t head_front = (head_offset * 4) & (grain - 1);
    noc.async_read(
        head,
        stage,
        round_grain(head_front + head_words * 4),
        {.page_id = 0, .offset_bytes = head_offset * 4 - head_front},
        {.offset_bytes = stage_head});
    noc.async_read(
        draft_row, stage, token_row_bytes, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = stage_drafts});
    noc.async_read(policy, stage, grain, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = stage_policy});
    noc.async_read(control, stage, token_row_bytes, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = stage_control});
    noc.async_read_barrier();

    CoreLocalMem<volatile uint32_t> head_words_l1 = words + (stage_head + head_front) / 4;
    CoreLocalMem<volatile uint32_t> draft_words = words + stage_drafts / 4;
    CoreLocalMem<volatile uint32_t> policy_words = words + stage_policy / 4;
    CoreLocalMem<volatile uint32_t> control_words = words + stage_control / 4;
    CoreLocalMem<volatile uint32_t> alignment_words = words + stage_alignment / 4;
    CoreLocalMem<volatile uint32_t> stat_words = words + stage_stats / 4;
    CoreLocalMem<volatile uint32_t> index_words = words + stage_index / 4;
    CoreLocalMem<volatile uint32_t> next_token_words = words + stage_next_token / 4;
    CoreLocalMem<volatile uint32_t> sampler_uniform_words = words + stage_sampler_uniforms / 4;
    CoreLocalMem<volatile uint32_t> q_index_words = words + stage_q_index / 4;
    CoreLocalMem<volatile uint32_t> tile = words + stage_tile / 4;

    for (uint32_t i = 0; i < fp32_tile_bytes / 4; ++i) {
        tile[i] = 0;
    }
    for (uint32_t i = 0; i < stats_lanes; ++i) {
        stat_words[i] = as_bits(i >= stat_ratio && i < stat_ratio + 5 ? -1.0f : 0.0f);
    }
    for (uint32_t i = 0; i < grain / 4; ++i) {
        index_words[i] = 0;
        next_token_words[i] = 0;
    }
    const uint32_t sentinel = draft_words[drafts];  // the draft lanes past k hold the zero-embedding sentinel
    for (uint32_t i = 0; i < 32; ++i) {
        alignment_words[i] = sentinel;
    }
    const uint32_t requested = static_cast<uint32_t>(as_float(control_words[ctl_mode]));
    uint32_t mode = requested <= 3 ? requested : 1;
    uint32_t accepted = drafts, token = 0, resampled = 0, decided_kept = 0, miss_mask = 0, guard_mask = 0;

    if (mode == 0) {
        // the head's device verdict: (a, t') and the alignment lanes = the rows' argmaxes (decide_greedy)
        accepted = static_cast<uint32_t>(as_float(head_words_l1[0]));
        token = static_cast<uint32_t>(as_float(head_words_l1[1]));
        for (uint32_t i = 0; i < rows; ++i) {
            alignment_words[i] = head_words_l1[2 + i];
        }
        tile[0] = head_words_l1[0];
        index_words[0] = accepted;
        next_token_words[0] = head_words_l1[1];
    } else {
        const SamplingPolicy sampling_policy = {
            .top_k = static_cast<uint32_t>(as_float(policy_words[0])),
            .top_p = as_float(policy_words[1]),
            .min_weight = as_float(policy_words[2])};
        KeptSet p = set_at(words, work_p);
        KeptSet q = set_at(words, work_q);
        CoreLocalMem<volatile uint32_t> below = words + work_below;
        CoreLocalMem<volatile uint32_t> r_lo = words + work_r_lo;
        CoreLocalMem<volatile uint32_t> r_hi = words + work_r_hi;
        uint32_t q_counts[5] = {};
        CoreLocalMem<volatile uint32_t> q_rows = words + stage_qa / 4;
        if (mode >= 2) {
            constexpr uint32_t qa_front = (qa_offset * 4) & (grain - 1);
            constexpr uint32_t qb_front = (qb_offset * 4) & (grain - 1);
            if (mode == 2) {
                noc.async_read(
                    qa,
                    stage,
                    round_grain(qa_front + q_words * 4),
                    {.page_id = 0, .offset_bytes = qa_offset * 4 - qa_front},
                    {.offset_bytes = stage_qa});
                q_rows = words + (stage_qa + qa_front) / 4;
            } else {
                noc.async_read(
                    qb,
                    stage,
                    round_grain(qb_front + q_words * 4),
                    {.page_id = 0, .offset_bytes = qb_offset * 4 - qb_front},
                    {.offset_bytes = stage_qb});
                q_rows = words + (stage_qb + qb_front) / 4;
            }
            noc.async_read_barrier();
            // every draft re-derived from its q row and uniform first: a miss sends the pass to the point-mass rule
            for (uint32_t j = 0; j < drafts; ++j) {
                build(q_rows + j * row_words, words, sampling_policy, table, stage, q);
                const uint32_t draft = static_cast<uint32_t>(as_float(draft_words[j]));
                const uint32_t lane = lane_of(q, draft);
                uint32_t start = 0, end = 0;
                if (lane < lanes) {
                    start = q_start(q, lane);
                    end = q_end(q, lane);
                }
                const uint32_t drawn = uniform_n(control_words[ctl_previous + j]);
                if (lane >= lanes || end <= start || drawn < start || drawn >= end) {
                    miss_mask |= 1u << j;
                }
                q_counts[j] = end - start;
            }
            if (miss_mask) {
                mode = 1;
            }
        }
        for (uint32_t j = 0; j < drafts; ++j) {
            build(head_words_l1 + head_fixed + j * row_words, words, sampling_policy, table, stage, p);
            guard_mask |= static_cast<uint32_t>(p.guard_failed) << j;
            const uint32_t draft = static_cast<uint32_t>(as_float(draft_words[j]));
            const uint32_t draft_lane = lane_of(p, draft);
            const uint32_t w = draft_lane < lanes ? p.weights[draft_lane] : 0;
            const uint32_t u_bits = control_words[ctl_accept + j];
            bool accept;
            if (mode == 1) {
                const float theta = as_float(u_bits) * static_cast<float>(p.total);  // RNE
                accept = theta < static_cast<float>(w);
                stat_words[stat_ratio + j] = as_bits(static_cast<float>(w) / static_cast<float>(p.total));
            } else {
                // u_j < p / q  <=>  n * S_p * c < w * 2**48 (exact)
                const uint64_t a = static_cast<uint64_t>(p.total) * q_counts[j];
                accept = mul_shift24(uniform_n(u_bits), a) < (static_cast<uint64_t>(w) << 24);
                const float ratio = static_cast<float>(w) * 16777216.0f / (static_cast<float>(p.total) * static_cast<float>(q_counts[j]));
                stat_words[stat_ratio + j] = as_bits(ratio < 1.0f ? ratio : 1.0f);
            }
            if (accept) {
                alignment_words[j] = draft_words[j];
                continue;
            }
            accepted = j;
            resampled = 1;
            const uint32_t v_bits = control_words[ctl_accept + drafts];
            if (mode == 1) {
                token = theta_draw(v_bits, draft_lane, p.total - w, p, decided_kept);
            } else {
                // the residual max(0, p - q) over p's kept lanes, exact integers over the denominator S_p 2**24
                build(q_rows + j * row_words, words, sampling_policy, table, stage, q);
                for (uint32_t m = 0; m < q.kept; ++m) {
                    below[m] = q_start(q, m);
                }
                below[q.kept] = uniform_scale;
                uint64_t total_r = 0;
                for (uint32_t i = 0; i < p.kept; ++i) {
                    const uint32_t m = lane_of(q, p.ids[i]);
                    const uint64_t c = m < lanes ? below[m + 1] - below[m] : 0;
                    const uint64_t pw = static_cast<uint64_t>(p.weights[i]) << 24;
                    const uint64_t qw = c * p.total;
                    const uint64_t r = pw > qw ? pw - qw : 0;
                    r_lo[i] = static_cast<uint32_t>(r);
                    r_hi[i] = static_cast<uint32_t>(r >> 32);
                    total_r += r;
                }
                const uint64_t theta = mul_shift24(uniform_n(v_bits), total_r);
                uint64_t running = 0;
                uint32_t lane = p.kept - 1;
                for (uint32_t i = 0; i < p.kept; ++i) {
                    running += (static_cast<uint64_t>(r_hi[i]) << 32) | r_lo[i];
                    if (running > theta) {
                        lane = i;
                        break;
                    }
                }
                token = p.ids[lane];
                decided_kept = p.kept;
            }
            break;
        }
        if (accepted == drafts) {
            build(head_words_l1 + head_fixed + drafts * row_words, words, sampling_policy, table, stage, p);
            guard_mask |= static_cast<uint32_t>(p.guard_failed) << drafts;
            token = theta_draw(control_words[ctl_accept + drafts], lanes, p.total, p, decided_kept);
        }
        alignment_words[accepted] = as_bits(static_cast<float>(token));
        tile[0] = as_bits(static_cast<float>(accepted));
        index_words[0] = accepted;
        next_token_words[0] = as_bits(static_cast<float>(token));
        for (uint32_t i = 0; i < next_lanes; ++i) {
            sampler_uniform_words[i] = control_words[ctl_next + i];
        }
        for (uint32_t i = 0; i < row_words; ++i) {
            q_index_words[i] = accepted * row_words + i;
        }
    }
    stat_words[stat_mode] = as_bits(static_cast<float>(mode));
    stat_words[stat_requested] = as_bits(static_cast<float>(requested));
    stat_words[stat_accepted] = as_bits(static_cast<float>(accepted));
    stat_words[stat_token] = as_bits(static_cast<float>(token));
    stat_words[stat_resampled] = as_bits(static_cast<float>(resampled));
    stat_words[stat_miss] = as_bits(static_cast<float>(miss_mask));
    stat_words[stat_guard] = as_bits(static_cast<float>(guard_mask));
    stat_words[stat_kept] = as_bits(static_cast<float>(decided_kept));
    stat_words[stat_draws] = as_bits(static_cast<float>(mode == 0 ? 0 : (resampled ? accepted + 2 : drafts + 1)));

    noc.async_write(stage, accept_tile, fp32_tile_bytes, {.offset_bytes = stage_tile}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write(stage, accept_index, 4, {.offset_bytes = stage_index}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write(stage, next_token, 4, {.offset_bytes = stage_next_token}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write(stage, alignment, token_row_bytes, {.offset_bytes = stage_alignment}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write(stage, stats, stats_lanes * 4, {.offset_bytes = stage_stats}, {.page_id = 0, .offset_bytes = 0});
    if (mode != 0) {
        noc.async_write(
            stage, sampler_uniforms, next_lanes * 4, {.offset_bytes = stage_sampler_uniforms}, {.page_id = 0, .offset_bytes = 0});
        noc.async_write(stage, q_index, row_bytes, {.offset_bytes = stage_q_index}, {.page_id = 0, .offset_bytes = 0});
    }
    noc.async_write_barrier();
    stage.push_back(1);
}
