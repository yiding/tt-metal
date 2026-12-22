# Two long conversations under vLLM (TP2)

This page covers the M4 configuration: two conversations of up to 262k tokens each on two p150 cards (TP2), served
by vLLM 0.31 through vllm-tt-plugin. It runs batched decode at B=2, the paged QSA pools, the interleaved prefill and
the TT host-swap KV connector, with MTP 4 optional. The basic launch and the request rules are in the
[README](../README.md#vllm-one-or-two-p150-cards).

## Launch

```bash
MODEL=models/demos/blackhole/qwen38_flash_next
HOST_SWAP='{"kv_connector": "TTHostSwapConnector", "kv_connector_module_path": "vllm_tt_plugin.kv_swap_connector",
  "kv_role": "kv_both", "kv_connector_extra_config": {"host_gib": 32}}'
bash "$MODEL/tools/qwen38_vllm_serve.sh" --tp 2 serve --served-model-name q38fn --port 8241 \
  --max-num-seqs 2 --max-model-len 262080 --kv-transfer-config "$HOST_SWAP" \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}'   # optional: MTP 4
```

- `--max-model-len 262080` selects the 262144 build (the context limit of one conversation).
- `--max-num-seqs 2` gives two decode lanes and turns the interleaved prefill on.
- `--kv-transfer-config` turns on the host swap. The serve script grows the pinned host memory limit by `host_gib`.
- Start-up takes about 80-140 s with a warm JIT cache, plus about 4 s to reserve the host entries. The expert cache is
  on by default here ([below](#decode-expert-cache)): the run prints `"resident_count": 7` in `hybrid_expert_residency`
  (8 with MTP): 7 of the 48 MoE layers keep all their experts in DRAM, and the other 41 keep 85 per card there and run
  the rest on the CPU. With `QWEN38_EXPERT_CACHE=0`, as in the 2026-11-24 measurements on this page, it is 24 (21 with
  MTP).

## What the launch does

- **Batched decode.** Two conversations decode in one step (the plain lanes at MTP off, the batched MTP pass at
  MTP 4). Each lane's tokens are bitwise those of the same request served alone on the same launch.
- **Paged QSA pool.** The QSA KV and index of all conversations live in one pool addressed by vLLM's block ids
  (2048-token blocks). The pool holds `max_model_len x max_num_seqs` tokens, capped at 384,000 at TP2: 190 blocks,
  one of them the null block.
- **Interleaved prefill.** While another request runs, a prompt is prefilled in chunks of T tokens, with M decode
  steps of the running requests after each chunk. A prompt alone is prefilled whole. The tokens are bitwise those of a
  whole-prompt prefill. Image prompts interleave too (T15): the tower runs at the first chunk and each chunk splices
  its own pads' rows. With `QWEN38_STREAMED_IMAGES=0` (image prompts on the chunk driver) an image prompt's
  intermediate chunks compute nothing and its last chunk prefills it whole.
- **Host swap.** At each prompt end the model saves the conversation's state (the GDN/conv/PLE state and the QSA
  blocks under it) to host RAM: a *point*. When a request finishes, its blocks are copied to the host a block per
  step. A later request whose tokens start with a point's tokens (the conversation's next turn) loads the point instead
  of prefilling again. A request preempted for lack of blocks is saved at its exact position and resumes from there.
  Host entries are evicted least recently used within `host_gib`.

## Knobs

| knob | default | meaning |
|---|---|---|
| `--max-num-seqs` | 1 (2 in this configuration) | conversations decoding at once (2-4). A further request waits in vLLM's queue. |
| `QWEN38_VLLM_INTERLEAVE` | on at seqs >= 2 | `0` turns the interleaved prefill off: a newcomer's whole prompt then runs before the others' next token. |
| `QWEN38_VLLM_INTERLEAVE_TOKENS` (T) | 8192 | chunk size: vLLM's `--long-prefill-token-threshold` |
| `QWEN38_VLLM_INTERLEAVE_DECODE_STEPS` (M) | 1 | decode steps of the running requests after each chunk |
| `QWEN38_STREAMED_IMAGES` | on | image prompts from the streamed cutoff (at TP2 672 rows, 448 with the chunk pipeline off) up take the streamed prefill and interleave; `0`: the chunk driver for every image prompt, prefilled whole in its last chunk |
| `QWEN38_STREAM_UPLOAD_ASYNC` | on | the streamed prefill's expert uploads (command queue 1) return once enqueued, so the host enqueues the next layer during the transfer (needs a ttnn whose `copy_host_to_device_tensor` takes `blocking=`; an older one keeps blocking uploads and says so once in the log); `0`: blocking uploads, as before PU1b. Output unchanged either way. |
| live T / M | | with `VLLM_SERVER_DEV_MODE=1`: `curl -X POST :PORT/collective_rpc -d '{"method": "tt_decode_interleave", "kwargs": {"long_prefill_token_threshold": "4096", "decode_steps": "2"}}'` |
| `host_gib` (in `--kv-transfer-config`) | 32 | host RAM for the swap's entries. It is reserved (allocated and pinned) at start-up. A block takes 53.5 MB of host RAM at TP2 (both cards), and a state 119 MB. |
| `--speculative-config` MTP 4 | off | MTP drafting, see the README. At seqs 2 the lanes speculate together; logprobs requests speculate too. |
| `QWEN38_QSA_POOL_TOKENS` | 384000 at TP2 | the pool's size in tokens. Set 524160 for true 2 x 262k concurrency: both conversations stay on the device to 262k, at the cost of two resident expert layers (see below). |
| `QWEN38_VLLM_PREFIX_CACHING` | 0 | vLLM's prefix caching. Do not combine it with the host swap: the connector refuses a launch that has prefix caching on. |
| `QWEN38_DEVICE_PENALTIES` | 1 | on (D28; the default since D31) serves `presence_penalty` / `frequency_penalty` with vLLM 0.31's arithmetic on the device-sampled routes at seqs 1 and 2, MTP on and off (needs vllm-tt-plugin with `device_penalties`, q38fn/d28-penalties f7386ac2 or later). The host decides a penalized row from the read candidate rows under an exact guard and reads the full row when the guard cannot prove it. `0`: as before D28 (seqs 1 vLLM's host sampler, seqs 2 refused). Values other than `0`, `1` or empty refuse the start. Penalties 0 are unchanged either way; repetition_penalty stays host-sampled / refused. Measured in notes `2026-12-01 - q38fn d28 presence frequency penalties`. |
| `QWEN38_PENALTY_DRAFTS` | argmax | with `QWEN38_DEVICE_PENALTIES` on and MTP: a sampled penalized request's drafts. `argmax` (point-mass acceptance) or `sampled` (D21's unpenalized draws, speculative acceptance). |
| `QWEN38_MTP_SAMPLED_DRAFTS` | 1 | with MTP: a sampled request's drafts are drawn on the device from the drafter's law and accepted by speculative sampling (D21; default since D21b). `0`: argmax drafts, point-mass acceptance. |
| `QWEN38_MTP_SPEC_DEVICE_ACCEPT` | 1 | with MTP and `QWEN38_MTP_SAMPLED_DRAFTS` on: the accept program (`fused/mtp_spec_accept`) decides a sampled request's split passes on the device, so the host no longer stops mid-pass (D26, kernel D29; the default since D31). Requests the planner refuses (penalties, logprobs, top_k > 32, ...) keep the host-decided pass. `0`: every split pass host-decided, bitwise as before D26. Notes `2026-11-30 - q38fn d26 device mtp accept`, `2026-12-01 - q38fn d29 accept kernel speed`. |
| fused candidate rows | on | with MTP: the split verify's candidate rows (head, tail and draft, B=1 and the seqs-2 batch) come from the greedy_tail scan's per-row lists (`fused/greedy_tail` `rows_scan` / `rows_merge`) instead of `ttnn.topk` (D32; the default since D34). Values are the chain's lane for lane; ids come in (value desc, id asc) order, which every consumer applies anyway, so the served tokens are the same. Saves ~2.5 ms per sampled pass at B=1 and ~3.3 ms per batch pass at B=2. `QWEN38_FUSED_OFF=candidate_row`: the topk chain, bitwise as before D32. Note `2026-12-02 - q38fn d32 cheaper candidate rows`. |

## Structured outputs

Served on this launch, with and without MTP: `response_format` (`json_schema`, `json_object`), `structured_outputs`
(validated with `regex` and `choice`), and `tool_choice` `required`, a named function, or `auto` with
`strict: true` tools (add `--enable-auto-tool-choice --tool-call-parser qwen3_coder`). Sampled or greedy, streamed or
not, next to any other request, with logprobs, through a preemption and a next turn. vllm-tt-plugin compiles JSON
grammars without free whitespace, so a request cannot loop on blanks.

- **With MTP** a structured request keeps its drafts: vLLM cuts them to the prefix its grammar accepts, the lanes verify
  them, and vLLM's accept walk samples every column under the grammar's mask (a `logits` verify). At
  `--max-num-seqs 1` with MTP structured outputs are refused.
- **With thinking on**, nothing is constrained before the end of the reasoning, and until then a structured request runs
  at the speed of a plain one: the device samples it, and the step in which the reasoning can end, and every one after
  it, takes the host walk (needs vllm-tt-plugin with the reasoning rule, SPEC_DECODE_CONTRACT.md "A request that is
  still reasoning"). Only the early next pass stays off beside it (1-2 ms a pass).
- **A quoted `<tool_call>` loses the answer.** vLLM's qwen3 parser also ends the reasoning at a `<tool_call>` token, tools
  in the request or not. A model that quotes one while thinking gets its grammar from there, and with
  `--tool-call-parser qwen3_coder` the text after the marker is dropped as an unfinished tool call: the JSON is in the
  token ids only, `content` and `tool_calls` are empty and `finish_reason` is `stop`. Treat an empty `content` as a failed
  request and retry it. Plain requests lose text the same way, also when the answer itself quotes the marker.
- **Put the schema in the prompt too.** The mask guarantees the syntax only; a model that does not know the schema can
  fill a legal string with anything until `max_tokens`.
- **Refused** with MTP at `--max-num-seqs` > 1: `bad_words`, `allowed_token_ids`, `min_tokens`.
- **Cost.** A step with a request in its constrained part runs on vLLM's host walk for every request in it. Sampled, 7k-token code
  prompts, decode only (TP2, the launch above, note `2026-12-21 - q38fn so1 structured outputs with mtp`):

  | live requests | MTP 4: ms per pass, tok/s each | MTP off: ms per step, tok/s each |
  |---|---|---|
  | one plain | 34, 79 | 23, 43 |
  | one structured (thinking / JSON) | 35, 88 / 52, 51 | 24, 42 / 43, 24 |
  | two plain | 46, 63 | 29, 34 |
  | two structured (thinking / JSON) | 47, 69 / 66, 43 | 28, 35 / 53, 19 |
  | structured thinking + plain | 49, 64 | - |
  | structured JSON + plain | 64, 41 | 54, 19 |

A chat text that quotes `<|image_pad|>` or `<|video_pad|>` (source code about this model family) is refused with a 400:
the chat template's text is tokenized with its special tokens, so the server cannot tell it from an image's place.

## Decode expert cache

M5 (notes `2026-12-02 - q38fn milestone 5 plan`, `2026-12-02 - q38fn m5 c4 gates`). The launch keeps some backbone
MoE layers' experts resident in DRAM and runs the rest on the CPU (`hybrid_expert_residency` in the log). With the
cache on, each of those offloaded layers also gets 128 expert slots per card in DRAM: a routed expert found there runs
on the device, a missed one on the CPU. After each decode pass, experts that missed again within the doorkeeper window
(8 passes) are uploaded, least recently used out, ranked by their decayed miss count within an upload budget of 8 MB
per card per pass.

- **When it is on.** By default on the TP2 launch with `--max-model-len` <= 32768 and `--max-num-seqs` 1 or 2, MTP or
  not. The launcher (`tools/qwen38_pinned_cache.sh`, `qwen38_expert_cache_gate`) then exports
  `QWEN38_EXPERT_CACHE=1`, `QWEN38_RESIDENT_EXPERT_LAYERS` (seqs 1: `0,1,2,6,7,8,10,11,13,18,22,26`; seqs 2:
  `0,1,2,7,10,13`: fewer fully resident layers leave DRAM for the slots) and `QWEN38_EXPERT_CACHE_SETS` (the warm start,
  `ttnn/expert_cache_warm.json`, the C1 hot-set ranking), keeping any of them you set. It prints
  `INFO qwen38: expert cache on (...)`.
- **The long seqs-2 launch** (FIT3): TP2 with `--max-num-seqs 2` and `--max-model-len` above 32768 (the 384k pool)
  takes its own layout by default: `QWEN38_EXPERT_CACHE=85` (also for a plain `1` / `on`), resident MoE layers
  `0,1,2,6,7,10,13` (+ the MTP layer), the other 41 backbone layers cached, the same warm start. The residency plan
  counts the cache's slots with the resident layers; if the launcher's layout does not fit the expert budget
  (`QWEN38_EXPERT_CACHE_AUTO`, set by the launcher) the launch falls back to the cache-off build with one warning.
- **Off.** `QWEN38_EXPERT_CACHE=0` (or `off`, `none`; any case): no gate exports, the resident layers and pinned cache
  size are those of the launch without the cache, and the tokens are bitwise those of that launch.
- **Other launches** (TP1, `--max-model-len` above 32768 at seqs 1, seqs 3-4): off, with one line
  `INFO qwen38: expert cache off for this launch (...)`. An explicit `QWEN38_EXPERT_CACHE=1` there prints a `WARNING`
  and falls back to off (the chain's startup summary names the reason). Trials: `QWEN38_EXPERT_CACHE_UNVALIDATED=1`
  with an explicit `QWEN38_EXPERT_CACHE=K` and `QWEN38_RESIDENT_EXPERT_LAYERS` lets a TP2 launch past the context and
  seqs limits (one warning).
- **Cost and gain** (TP2 32k, sampled mix, C4): decode +7.6% (seqs 1) and +12.7% (seqs 2); time to first token
  +0.12-0.45 s from 512 to 8k tokens, +0.08 s from 17.5k. Not bitwise the cache-off launch: an expert on the device
  and on the CPU round differently. Measured KL to the reference and IFBench are equal within noise.
- **Log.** Every 256 passes `expert cache: ...` gives the window's hit rate and uploads; every fourth such
  line adds `expert cache per-layer hit since start (N passes): L:rate ...` (distinct routed experts per pass found
  in the cache, per cached layer, since the start). The close summary (`summary()`, also in the chain's shutdown
  log) carries the totals and `per_layer` hits, misses and admissions.
- **Knobs** (`ttnn/expert_cache.py`): `QWEN38_EXPERT_CACHE=K` (slots per card per layer, `1` = 128),
  `QWEN38_EXPERT_CACHE_MODE` (`lru`, `frozen`: the warm set only, `reset`), `QWEN38_EXPERT_CACHE_BUDGET_MB` (8),
  `QWEN38_EXPERT_CACHE_WINDOW` (8), `QWEN38_EXPERT_CACHE_LAYERS`, `QWEN38_EXPERT_CACHE_SETS` (empty value: the repo
  file), `QWEN38_EXPERT_CACHE_ASSERT=1` (compare the host's hit view with the device's every pass; slow).

## Measured (TP2, 2026-11-24, tt-metal 1c0ad821 + plugin 7c5adb24)

Two conversations of five turns each: a 32,000-token first prompt, then +54,000 new tokens per turn (to 249,024),
256 tokens out per turn, greedy (B sampled in the MTP runs), the second conversation starting while the first decodes.
"Alone" is the same requests one after another on the same launch. Numbers from `/data/q38fn-ws/validation/e2e`
(`e2e_client.py`, `analyze.py`); the load average of the 48-thread host was 1-8 unless noted.

| | MTP off | MTP 4 |
|---|---|---|
| start-up (warm JIT cache) | 79-106 s | 88-140 s |
| `resident_count` | 24 | 21 |
| decode alone, 32k-249k | 38.1-39.0 ms/token | 18.5-29.5 ms/token |
| decode, both conversations decoding | 38-39.4 ms/token each (~52 tok/s together) | 31-51 ms/token each |
| a running conversation's longest pause while the other prefills | 3.6-4.4 s | 3.9-4.8 s |
| TTFT, 32k first turn | 11.9-13.3 s | 12.8-14.3 s |
| TTFT, a +54k turn at 86k / 141k / 195k / 249k (alone) | 21.6 / 24.3 / 26.2 / 28.9 s | 22.6 / 25.5 / 27.9 / 30.8 s |
| TTFT, the 86k / 141k turns with the other conversation decoding | 24.1-24.6 / 26.7-27.0 s | 26.1-26.5 / 28.9-29.3 s |
| a next turn's restore from host RAM (state + blocks) | 0.037 / 0.088 / 0.137 / 0.187 s at 32k / 86k / 141k / 195k | same |
| tokens vs alone | all 10 turns bitwise equal | all 10 turns bitwise equal (greedy and sampled) |

Past about 190k each the two conversations no longer fit the 384,000-token pool together: the fourth and fifth
turns run one after another (a turn waits in vLLM's queue until the other conversation's request ends: A4 TTFT 64.3 s
= about 35 s waiting + 29 s prefill).

**Preemption** (two 190k prompts with 3,000 tokens out each, so the pool runs out while both decode): the running
request vLLM preempts is saved to host RAM at its exact position (94-95 blocks plus its state) and restored when blocks
free up, in 0.17-0.22 s (+0.3 s lane admission), against about 80 s to prefill its 192.5k tokens again. Its tokens are
bitwise those of the request served alone, at MTP off and at MTP 4.

A third conversation arriving while two run waits in vLLM's queue (`--max-num-seqs 2`) until one of them ends; it is
not a preemption trigger. With three conversations taking turns (the five-turn pair above plus a third with a 100k
and a 130k turn, on the one-prefill scheduler): all 12 turns bitwise equal to alone at MTP off and at MTP 4, a
running conversation's longest pause 4.4 / 4.8 s. A turn's TTFT is then its wait for a running slot and for the
prompt prefilling ahead of it, plus its own prefill: the 195k turn of the second conversation waited 40 s for the
third conversation's request to end, then took 26.5 s (alone 26.2 s; 28.2 vs 27.9 s at MTP 4).

**Two full 262k conversations on the device** (`QWEN38_QSA_POOL_TOKENS=524160`, MTP off): `resident_count` 22.
Both conversations run together to 249k (fifth turns' TTFT 32.5 / 33.8 s, against 64.3 / 67.4 s serialised at the
default pool); all 10 turns bitwise equal to alone. Decode 39.6-42.8 ms/token alone and 39.9-40.8 each with both
decoding, a +54k turn's TTFT about 2-4 s longer than at the default pool (part of it host load).

**Soak** (MTP 4, three clients for 35 minutes: conversations growing to 157k, 2k-32k prompts, logprobs, client aborts,
EOS stops, penalty requests): 356 requests, no failures beyond the expected penalty refusals (an error event in the
stream), `/health` always 200, longest request 63 s, clean shutdown. DRAM and L1 allocation constant; the engine
process's RSS rose from 111.8 to 123.1 GB in the first 11 minutes (while the conversations grew) and by 0.9 GB over
the remaining 25.

**Pinned host memory.** One LRU (`TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES`) covers every pinned host buffer: the
swap's entries (`host_gib`, pinned at start-up) and the streamed expert layers (1.416 GB per offloaded layer). The
serve script sizes it from the build (`tools/qwen38_pinned_cache.sh`: the offloaded layers + 2, + `host_gib`): 67 GiB
for this launch at MTP off (24 offloaded), 72 GiB at MTP 4 (28 offloaded). With a limit below both together (56 GiB
in the first runs, 68 GiB before the MTP counts were corrected) the first prompt after start-up took about 1.5 s
longer, and later prompts did not re-pin; at 72 GiB the first 1,064-token prompt takes 2.47 s like the ones after it.

## Known limits

- **One prompt prefills at a time.** The interleaved prefill places each chunk inside a plan of the whole prompt, so
  the plugin's scheduler gives a step at most one prefilling request (vllm-tt-plugin with the one-prefill rule,
  `q38fn/2prefill` 5f5790df or later). A prompt that arrives while another is prefilling waits until that prefill is
  done, while the running conversations keep decoding between the chunks. Without the rule two prompts chunked in
  the same steps made one of them start over in a single step (73 s at 195k, a 73 s pause in the other
  conversation's decode, and tokens no longer bitwise those of the turn served alone).
- **Pool size.** At the default 384,000-token pool two conversations fit together up to about 190k each. Past that a
  turn waits for the other conversation's request to end, and a running request can be preempted (saved to host RAM
  and restored when the other ends, see above). The default stays 384,000. For true 2 x 262k concurrency set
  `QWEN38_QSA_POOL_TOKENS=524160`: both conversations then stay on the device to 262k, at the cost of two resident
  expert layers (22 instead of 24: about 2-3 ms/token of decode and about 2 s per 54k of prefill; measured above).
- **MTP takes resident layers.** With MTP 4 and the expert cache off `resident_count` is 21 instead of 24.
- **Pinned host memory.** The swap's entries and the offloaded experts share the pinned-memory LRU. The serve
  script's default covers both; an explicit `TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES` below them costs the first
  prompt after start-up about 1.5 s.
- **Shared prefixes are not bitwise.** Prompt-end points are global: a request whose prompt starts with another
  request's whole prompt loads that point and prefills only the rest. The output is correct, but it is not bitwise
  that of the same request on a cold server, because the prefill is split at a different point (seen at token 54 of
  a greedy 64-token probe in the soak). A conversation's own next turn is not affected: it loads its own last turn's
  point and stays bitwise its alone reference.
- **A third conversation** waits in vLLM's queue while two run (`--max-num-seqs 2`). Raising `--max-num-seqs` to 3-4
  shares the same pool.
- **Images** are served, but a request with an image never loads a host point (it prefills in full), and its prefill
  saves no prefix-cache states inside the prompt.
- **Start-up** takes 80-140 s with a warm JIT cache (about 5 minutes with a cold one); the host entries
  (`host_gib`) are reserved and pinned at start-up and stay allocated.
- **The host swap** refuses vLLM's prefix caching, async scheduling, lane-DP and a second connector at launch.
