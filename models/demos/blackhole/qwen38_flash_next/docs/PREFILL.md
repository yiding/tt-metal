# Prefill

The server prefills a prompt on the same device state the decode traces use. In every form the last prompt token is
teacher-forced through the decode traces, so decode, the MTP hand-off and the prompt-end snapshot all start from the
same state: the fp32 GDN recurrent state and conv history, the QSA KV and compressed caches, the staging tile and
raw-key ring, the PLE history and the device position.

## Forms

| form | flag | what runs |
|---|---|---|
| chunked (default) | `--prefill-mode chunked` | 128-row chunks where the prompt allows, then 32-row chunks and a padded tail; fewer than 16 rows after the alignment steps are teacher-forced |
| teacher-forced | `--prefill-mode teacher_forced` | every prompt token through the decode step |
| slab | `--prefill-slab ROWS` | slabs of ROWS rows (a multiple of 512 up to 2048) ahead of the 128-row chunks |

`--long-chunks` is accepted for compatibility: the 128-row chunks are the default. `--prefill-slab` implies it and
combines with `--mtp`.

## Two-card chain: chunk driver or streamed prefill

On the two-card (TP1 / TP2) chain only some layers' routed experts live in device DRAM. A prompt takes one of two
paths, decided by its row count past the alignment steps:

- fewer than the **streamed cutoff**: the chunk driver (the forms above, pass-major). The offloaded layers' routed
  experts run on the host CPU; with the chunk pipeline (`ttnn/chunk_pipeline.py`) the device runs the next
  chunk's resident layers while the CPU works. Its cost grows with the prompt and with the host CPU's expert speed.
- the cutoff or more: the layer-major streamed prefill (`ttnn/streamed_prefill.py`). Every offloaded layer's experts
  are uploaded to the device once per prompt and all passes run on the device. Its cost is a fixed upload time per
  prompt plus device time, so it hardly depends on the host CPU.

Image prompts (feature rows) take the same two paths at the same cutoff (T15, `QWEN38_STREAMED_IMAGES`, default on):
each streamed pass splices its image pads' tower rows into its embedding, and the MTP layer's rows get the rows of the
tokens one ahead. `QWEN38_STREAMED_IMAGES=0` restores the earlier routing (VS4), where every image prompt runs the
chunk driver whatever its length. The two routes are not bitwise for an image prompt (CPU vs device routed experts,
different row grouping), as for a text prompt near the cutoff.

| chain | default cutoff (rows) |
|---|---|
| TP1, chunk pipeline on (default) | 1024 |
| TP2, chunk pipeline on (default) | 672 |
| TP1 / TP2, no chunk pipeline split planned at chain open (nothing offloaded, or layer 0 is) | 512 / 448 |
| TP4 | 0 (no streamed prefill; the experts are all resident) |

Override it without code edits, first match wins:

1. `--stream-min-rows N` on the chat server (or `run_qwen38_chat_server.sh`), which sets
   `Qwen38ChainConfig.stream_min_rows` (`tools/qwen38_chain_build.py`; also `stream_min_rows=` on `construct_chain`
   / `Qwen38TracedChain.open` / `streamed_prefill.attach_streamed_prefill`);
2. `QWEN38_STREAM_MIN_ROWS=N` in the environment (the vLLM adapter has no CLI: export it before starting vLLM; its
   settings carry it into the chain config);
3. the default in the table.

N is an integer of 0 or more; 0 streams every prompt. Anything else is refused at start. The start-up log names the
effective cutoff and where it came from (`streamed prefill cutoff 672 rows (default (chunk pipeline on))`; the
server also logs a `stream_cutoff` event and reports `stream_min_rows` / `stream_min_rows_source` under `chain` in
its start report). Each request's record says which path it took: `prefill_streamed` (true: streamed) and
`prefill_pipelined` (true: the pipelined chunk driver). `streamed_prefill.resolve_stream_min_rows()` is the one
function that decides the value; `chain_plan` refuses a bad config or environment value before any device work and
reports it in the `chain_plan` log line.

### The pinned upload cache

Every offloaded layer's experts (1.416 GB) are uploaded from the BF4 cache's mmapped pages, which ttnn pins on the
first upload and keeps pinned in an LRU bounded by `TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES`. When the bound is below
the offloaded layers' bytes the LRU evicts and re-pins every layer every prompt, and the uploads run host-blocked at
~10 GB/s instead of ~30 GB/s (262k build, 21 offloaded layers: 1.4-1.6 s per prompt, 4k TTFT 3.2 vs 2.2 s). Both
launchers (`run_qwen38_chat_server.sh`, `qwen38_vllm_serve.sh`) default it to the build's offloaded layers plus two,
plus the host-swap connector's `host_gib`, at most half the host RAM (`tools/qwen38_pinned_cache.sh` derives it; run
it with `--explain` to see the derivation, and export its output for a bench run outside the launchers). An explicit
value in the environment wins.

The uploads on command queue 1 are non-blocking (PU1b, `QWEN38_STREAM_UPLOAD_ASYNC`, default on): the host enqueues
the writes and the events around them and goes on enqueuing the next layer while the device pulls the pinned pages.
The events alone order the device, as with blocking writes: cq1 waits for the slot set's previous layer (two
offloaded layers back) before writing it, and cq0 waits for the event after the writes before the layer's MoE. The
streamer holds the writes' host tensors until a cq1 fence at the group's end (also at the next group's start and at
close, which surfaces a failed transfer). `0` restores the blocking writes, where the host waited ~22 ms per layer.

| launch (TP2) | offloaded layers (measured) | default |
|---|---|---|
| 32k build | 16; 18 at 2 sequences; MTP 4: 18, 21 at 2 sequences | 24 GiB; 27; MTP 4: 27, 31 |
| 262k build | 21; MTP 4: 23 | 31 GiB; MTP 4: 35 GiB |
| 2 x 262k serve | 24; MTP 4: 28 | 35 GiB; MTP 4: 40 GiB (+ 32 GiB with the host-swap connector) |
| TP1 (any build) | ~37 at 32k | 68 GiB (every layer) |

### The streamed prefill's host work

Before the first layer the host prepares every pass: token rows, RoPE rows and the PLE n-gram rows (16 table rows
of 320 B per token from the checkpoint's 102 GB n-gram table, mostly not in the page cache). The table rows of the
whole prompt are hashed in numpy and gathered in one batch from memory mappings of the table files on a background
thread, which fans out over a thread pool (`QWEN38_PLE_READ_THREADS`, default 64: parallel page-ins for cold rows),
while the main thread prepares the other inputs and enqueues layer 0; layer 1 takes the rows. Batches below 4096
table rows (decode steps, MTP passes, short chunks) keep one `posix_fadvise(WILLNEED)` and one `pread` per distinct
row. Both forms return the same bytes.

### Choosing the streamed cutoff for a host

The TP2 defaults were measured on the reference host after the traced padded slab bodies (2026-12-06), served
through vLLM (MTP 4, seqs 1, the default expert cache), every prompt streamed vs every prompt on the chunk driver
(`QWEN38_STREAM_MIN_ROWS=0` / `4096`), TTFT in seconds. Chunk pipeline on (the first model): 512 tokens 1.18 vs 1.33,
640 1.37 vs 1.43, 768 1.56 vs 1.42, 1024 1.98 vs 1.43; crossover ~680, default 672. Chunk pipeline off (the second
model): 384 0.44 vs 0.47, 448 0.46 vs 0.46, 512 0.55 vs 0.46; default 448. The bench's cutoff sweep runs without
the expert cache (half the offloaded layers to stream) and crosses lower (~440 for both); measure in the
configuration you serve. The earlier 1024 (pipeline on, before the traced
bodies: 700 rows 1.07 vs 1.83, 1000 rows 1.51 vs 1.78) stays the TP1 default (lab note of 2026-11-21). The chunk driver's critical path is the CPU's routed experts, so on a host whose CPU is slower (fewer
cores, less memory bandwidth, another job on it) the crossover moves to shorter prompts and the cutoff should go
down. To find it, run the bench's cutoff sweep on a quiet host, under the hardware lock, at the TP you serve:

```bash
export QWEN38_TP=2 QWEN38_CHECKPOINT=<checkpoint>   # plus the TT_* environment the server uses, e.g. the pinned cache:
export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=$(models/demos/blackhole/qwen38_flash_next/tools/qwen38_pinned_cache.sh --tp 2 --context 32768)
python -m models.demos.blackhole.qwen38_flash_next.tools.qwen38_decode_trace_bench device --out <DIR> \
    --phases cutoff --cutoff-lengths 512 700 1000 1500 2048 --cutoff-reps 2 --streamed-greedy 4
```

Add `--mtp 4` to measure the MTP serving chain (its TTFT includes the first draft pass; the shape of the result is
the same). Per length the sweep runs the prompt once through the chain's own cutoff (`default`, which path it took),
then the chunk driver forced and the streamed prefill forced, `--cutoff-reps` times each. It logs one `cutoff` line
per run (`path`, `took`, `seconds`, `tokens`, the load average) and ends with:

```
recommended QWEN38_STREAM_MIN_ROWS=1536  (chunk driver wins at 1500, streaming at 2048: crossover ~1597 rows; ...)
```

How to read it: per length, compare the minimum `seconds` of `chunk` and `streamed` (`bench.json`, `cutoff.lengths`).
The crossover is where `chunk` stops winning; the recommendation interpolates between the last length where the
chunk driver wins and the first from which streaming always wins, rounded down to 128 rows. Check that
`tokens_equal` is true (both paths gave the same tokens). If the note says the chunk driver wins everywhere, add
longer lengths; if streaming wins everywhere, add shorter ones. If the winner flips more than once, the host was
busy: re-run when the load average is low (each `cutoff` line records it). Then set `QWEN38_STREAM_MIN_ROWS` (or
`--stream-min-rows`) to the recommendation or a bit lower: a cutoff that is too low costs less (the streamed path's
time is flat) than one that is too high on a loaded host. With the chunk pipeline off, the crossover sits between
700 and 1000 rows on the reference host; the default there stays 512.

## The slab

Inside a slab every layer runs all ROWS rows in one pass: the dense linears as one matmul over the rows, the GDN
recurrence as main's `ttnn.transformer.chunk_gated_delta_rule` over the whole slab, the routed experts on
`moe_compute`'s local output path, and the QSA layer's KV writes, block selection and sparse attention over all rows.
The PLE runs the 128-row pass per 128-row block, and so do the routed experts where `moe_compute` refuses the one
call.
With `--mtp` the MTP layer's rows run inside the slab body as ROWS / 128 slices of the 128-row form, so its KV rows
land where the 128-row chunks would write them. On the two-card (TP1 / TP2) chain's layer-major streamed prefill the
MTP layer runs after layer 47 over the whole slab in one pass instead (its chunk state at each slab form's rows, on
the slab state's token row and combine buffer; bitwise the slices' KV and index rows up to the prompt end).

At start, before any slab state:

- `moe_compute` is asked, on a probe instance of layer 0, whether it takes the slab's rows in one call. Where it
  does, each layer routes the slab's experts in one call; where it refuses, as on main, which caps one call at 128
  tokens for this model, each layer routes ROWS / 128 calls of 128 tokens (16 for a 2048-row slab) through a 128-row
  worker. The start-up log names the form and the op's reason. Packed routing
  ([#60469](https://github.com/tenstorrent/tt-metal/pull/60469), open) would allow the one call.
- The slab's resident dense-weight copies are allocated after the decode weights and the experts, and refused with
  the numbers when the free DRAM would not also hold the context state, the slab's working set and a margin. A build
  without a slab allocates no copies.
- A slab is a multiple of 512 rows up to 2048: the one-call form reduces in 512-row blocks and the probe instance
  is built in that form, so other row counts are refused before any slab work.

`/health` reports `prefill_slab_rows`.

### The QSA block scores at TP2

A QSA layer scores the slab's rows against the compressed index keys per 512-row score block, then keeps each row's
top 512 blocks. The four index heads are split two per card, so each card scores its two heads and the two partial
score rows are summed across the cards. Summing them took an all-gather of the score rows, which at a 250k-token
position is about 64 MB per card per score block, then two slices, an add and the causal mask add.

At TP2 the fused `qsa_slab_score` program (ttnn/fused/qsa_slab, on by default) replaces that sum:

- The rotated index query is all-gathered once per layer, about 4 KB per row.
- Each card scores both head pairs itself: heads 0-1 are card 0's partial and heads 2-3 are card 1's.
- One program adds the two partials in card order, builds the causal mask from the slab position, and adds it.

The result is bitwise the chain's (tests/test_qsa_slab_device.py). It needs no new weights, since the index gate is
one constant for every head. Score widths that are not a multiple of 1024 columns keep the chain.
`QWEN38_FUSED_OFF=qsa_slab_score` restores the chain.

## Numerics

The slab is tolerance class against the chunk bodies: its matmuls accumulate K in another block order than the
per-tile DRAM-sharded programs, so each linear's output can differ by one bf16 ULP of its scale. The acceptance
records are shorter than a slab except the slab record `document`; longer prompts (the reference corpus's long items)
exercise the slab body. The 128-row and 32-row chunk bodies are not bitwise alike on every tt-metal; compare their
streams on the build in use. See [NUMERICS.md](NUMERICS.md).

## Running it

```bash
models/demos/blackhole/qwen38_flash_next/tools/run_qwen38_chat_server.sh --profile <profile> \
    --checkpoint <DIR> --cache-root <DIR> --prefill-slab 2048 [--acceptance --require-json-96]
```

The first start compiles the slab body's programs in the warm pass and captures its trace after the 128-row chunk
trace.
