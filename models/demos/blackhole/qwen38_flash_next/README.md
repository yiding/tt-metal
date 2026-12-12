# Qwen3.8-Flash-Next on Blackhole

Qwen3.8-Flash-Next (hybrid GDN / QSA attention, 512 routed experts, MTP layer, vision tower) on four Blackhole
devices as one 1x4 mesh. Routed experts run in BF4, dense weights in BF8, and the PLE n-gram table stays in the
checkpoint and is read by the host. The port is by Samuel Jett ([sjettTT](https://github.com/sjettTT)); see
[PROVENANCE.md](PROVENANCE.md). It runs on tt-metal main and calls only public operations.

Validated configuration: one request at a time with a 32,768-token allocation (32,704 usable tokens), served with
`--mtp 4` MTP drafting. The standalone server also has image input and concurrent lanes; their coverage is separate.
On two p150 cards the port also serves under vLLM through vllm-tt-plugin ([vLLM](#vllm-one-or-two-p150-cards)).

## Hardware

| profile | hardware | status |
|---|---|---|
| `tt-quietbox` | QuietBox, 4x p150b, opened as a 1x4 line through `tools/qb_p150_x4_1x4_line_mesh_graph_descriptor.textproto` | validated |
| `p150-line` | 4x p150 in one host on an ethernet line; the route is derived at start | supported |
| `qb2` | QuietBox 2 (2x p300c), or a 4x p300 host with `--instance 0\|1` | untested |

## Build and checkpoint

Build this checkout with the standard [build instructions](../../../../README.md) using clang-20 and the default
SFPI toolchain, then install Transformers 5.16.1 (the checkpoint's `qwen4_exp` configuration).

```bash
./build_metal.sh --build-ttnn-tests
./create_venv.sh
python_env/bin/python -m models.demos.blackhole.qwen38_flash_next.tools.download_checkpoint --out "$CHECKPOINT"
python_env/bin/python -m models.demos.blackhole.qwen38_flash_next.tools.prewarm_ple_table --checkpoint "$CHECKPOINT"
```

The downloader pins ModelScope revision `2741eec155d03a8ce151b993ccce1a7b1e398d6b`, verifies each file's SHA256
and resumes partial downloads. Disk: 360 GB for the checkpoint, about 69 GB for the BF4 expert cache, about 23 GB
for the 32k component and model I/O caches, plus the build and the JIT cache. Keep the 104 GB PLE table in the
host page cache when timing.

Keep `CACHE_ROOT` dedicated to this model and unchanged while a server loads or runs: new cache files are published
by the converter's temporary-file and atomic-rename step before readers start; concurrent replacement, in-place
writes and truncation are unsupported. The model checks cache identity, checksums, headers, metadata and topology,
and releases loaded tensors when a check fails.

To verify a shared read-only checkpoint without network access or cache writes (the manifest's SHA256 is
`2618cf53db8e04d539d96bb03d3f5c6e08f8ad3dddd0a54252d5d1b739d84ded`; write the report outside the checkpoint):

```bash
python -m models.demos.blackhole.qwen38_flash_next.tools.verify_release \
  --checkpoint "$CHECKPOINT" --manifest "$CHECKPOINT_MANIFEST" \
  --output "$RESULTS/checkpoint-verification.json" --workers 2
```

## Standalone server

Run on an allocated four-device mesh:

```bash
export TT_METAL_TRACE_ALLOC_TRACKING=1
MODEL=models/demos/blackhole/qwen38_flash_next
bash "$MODEL/tools/run_qwen38_chat_server.sh" --profile tt-quietbox \
  --checkpoint "$CHECKPOINT" --cache-root "$CACHE_ROOT" --prepare-only
bash "$MODEL/tools/run_qwen38_chat_server.sh" --profile tt-quietbox \
  --checkpoint "$CHECKPOINT" --cache-root "$CACHE_ROOT" \
  --mtp 4 --acceptance --require-json-96 --acceptance-only
```

The first command converts the missing BF4 expert layers and stops. The second replays the acceptance records,
writes the tokens and the runtime identity under `$CACHE_ROOT/runs/` and closes the mesh; drop `--acceptance-only`
to serve. The server speaks the OpenAI chat API (`/v1/chat/completions`, `/v1/models`, `/health`).

Main flags (`run_qwen38_chat_server.sh --help` lists all of them):

| flag | meaning |
|---|---|
| `--allocated-context N` | 32768 (default), 65536, 131072 or 262144 |
| `--acceptance`, `--require-json-96` | replay the CPU greedy records at start; refuse to serve unless `json` matches 96/96 |
| `--prepare-only [--bf4-stage-limit N]` | build the BF4 expert cache, at most N layers per run |
| `--mtp K` | MTP drafting with K = 3, 4 or 5 drafts; `--mtp 4` is the serving form (off by default on the four-device profiles; the two-card `p150-x2-tp2` / `p150-x2-tp1` profiles default to `--mtp 4`; `--mtp 0` or `--no-mtp` turns it off) |
| `--prefill-slab ROWS` | prefill in slabs ahead of the 128-row chunks; where `moe_compute` refuses the slab in one call (as on main), each layer routes it in 128-token calls |
| `--stream-min-rows N` | two-card profiles: prompts of N or more rows take the streamed prefill, shorter ones the chunk driver (default at TP2 672 with the chunk pipeline on, 448 with it off; 1024 at TP1; or `QWEN38_STREAM_MIN_ROWS`; lower it on a host with a slower CPU, see [docs/PREFILL.md](docs/PREFILL.md)) |
| `--no-sampling` | greedy requests only (the default server samples when a request asks for it) |
| `--stall-seconds N` | exit 1 after N seconds without device progress (default 300; 0 disables) |
| `--host ADDR --port N` | listen address; use `--host 127.0.0.1` for a local endpoint |

[docs/SERVER.md](docs/SERVER.md) covers the request rules, `/health`, follow-up turns, lanes and MTP;
[docs/PREFILL.md](docs/PREFILL.md) the prefill forms and how to choose the streamed cutoff for a host.

To chat with a running server from a terminal (`/reset` clears the history, `/quit` exits):

```bash
python -m models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_cli --url http://127.0.0.1:8000/v1
```

## vLLM (one or two p150 cards)

`tools/qwen38_vllm_serve.sh` runs `vllm serve` (vLLM 0.31.0 with vllm-tt-plugin, in a venv layered on this build:
`/data/venvs/vllm-q38fn-cuda` with CUDA torch by default, `QWEN38_VLLM_VENV=/data/venvs/vllm-q38fn` for the CPU-torch
venv) with the arguments the port needs: `--max-model-len 32704 --max-num-seqs 1 --no-enable-prefix-caching`, two command
queues and the TT settings in `--additional-config`, the mesh descriptor and `VLLM_WORKER_MULTIPROC_METHOD=spawn`.
`--help` in the script lists everything it sets. The TP2 launch (two cards) uses MTP 4 through vLLM's own
speculative argument:

```bash
bash "$MODEL/tools/qwen38_vllm_serve.sh" --tp 2 serve \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}' --served-model-name q38fn --port 8241
```

Several conversations at once: add `--max-num-seqs 2` (up to 4). Such a launch interleaves a long prompt's prefill with
the running conversations' decode by default: the prompt is prefilled in chunks of 8192 tokens (vLLM's
`--long-prefill-token-threshold`, `QWEN38_VLLM_INTERLEAVE_TOKENS`), with one decode step of the others after each
chunk (`QWEN38_VLLM_INTERLEAVE_DECODE_STEPS`); the tokens are bitwise those of whole-prompt prefill. At 32k this cuts a
running conversation's longest pause from about 15.6 s to 4.3 s for about 0.7 s more time to the newcomer's first
token. `QWEN38_VLLM_INTERLEAVE=0` turns it off, `=1` on whatever the sequence count. With `VLLM_SERVER_DEV_MODE=1`
the chunk size and decode steps can be changed while the server runs (`POST /collective_rpc`, method
`tt_decode_interleave`; the plugin's SCHEDULING.md).

Decode expert cache (M5): on the TP2 launch with `--max-model-len` up to 32768 and `--max-num-seqs` 1 or 2 (the
default launch above, with or without MTP), the backbone layers whose experts would run on the CPU keep a cache of
128 experts per card in DRAM, filled least recently used from the routed experts each decode pass (warm-started from
`ttnn/expert_cache_warm.json`). It is on by default there: decode +7.6% at seqs 1 and +12.7% at seqs 2 on the
sampled mix, about 0.1-0.45 s more time to first token, outputs not bitwise those of the cache-off launch (accuracy
measured equal: note `2026-12-02 - q38fn m5 c4 gates`). `QWEN38_EXPERT_CACHE=0` turns it off and restores the
cache-off launch exactly (resident layers and pinned cache size included). Every other launch (TP1, 262k, seqs 3-4)
runs without it and says so in one info line; asking for it there (`QWEN38_EXPERT_CACHE=1`) falls back to off with
a warning. [docs/VLLM.md](docs/VLLM.md#decode-expert-cache) has the knobs and the log lines.

Idle power: a vLLM server with no request for `QWEN38_IDLE_CLOCK_S` seconds (default 30) puts both cards at the
long-idle AI clock and powers their GDDR PHY down (self-refresh; about 150 to 97 W per card on a p150a), and wakes
them before the next request touches the device (about 4 ms more time to first token). `QWEN38_IDLE_GDDR=0` keeps the
clock part only, `QWEN38_IDLE_CLOCK_S=0` turns both off. The PHY powerdown needs `TT_METAL_INSPECTOR_RPC=0`, which
the serve launcher sets unless you set it (with the inspector RPC server on, for tt-triage, it stays off and says so).
While a server sits idle nothing else may touch the cards' memory (a second UMD process, tt-smi, tt-triage): an
access with the PHY down may hang the cards until a host PCIe reset. Every device call inside the server is fenced and
guarded; tools outside it are not.

Two conversations of up to 262k each (TP2, `--max-num-seqs 2`, `--max-model-len 262080`, the TT host-swap KV
connector, optional MTP 4): [docs/VLLM.md](docs/VLLM.md) has the launch, the knobs, the measured numbers and the
known limits.

MTP stays off unless `--speculative-config` is given; depth 4 is the only one served. On one card (`--tp 1`) it is
optional. With MTP on:

- greedy requests, and sampled ones with `temperature > 0`, `top_k` 1-32 and no penalty, speculate;
- a request asking for `logprobs` runs unspeculated (one-row steps on vLLM's host sampler, MTP off for that request
  only); a plugin without that admission rule refuses it with HTTP 400. Requests with a penalty or with `top_k` unset
  or above 32 take the same path. Its logprobs are not bitwise those of a launch without MTP: the MTP layer's experts
  take a DRAM slot, so at TP2 backbone layers 30-31 run their experts on the CPU (`hybrid_expert_residency` in the
  log), and the logits move by about a BF16 ulp (logprob differences up to ~0.2 seen; tokens can differ at a near
  tie). With the same placement (`QWEN38_RESIDENT_EXPERT_LAYERS=30` on the MTP-off launch) they are bitwise equal.
  Prompt logprobs are refused on every launch. That holds with `--max-num-seqs 1`. With `--max-num-seqs` 2-4 (the MTP
  lanes) the plan also serves vLLM's `logits` accept mode: a logprobs request, and a sampled request vLLM keeps on its
  host sampler (`top_k` unset or above 32, `min_p`), speculate too. A step that carries such a row verifies every
  row's drafts on vLLM's accept walk over the verify rows' logits (its logprobs are the raw logprobs of those rows,
  as vLLM computes them for spec decode), and the lanes draft again from its verdict. A step whose rows are all greedy
  (logprobs or not) instead takes the device's own greedy decisions and answers the logprobs alongside the ids: the
  tail and draft run at once, and under them the host reads the head's logits and computes the committed columns'
  logprobs with vLLM's sampler (`spec_argmax_logprobs`; tokens and logprobs bitwise those of the `logits` path, about
  9 ms a pass less at B=2; `QWEN38_VLLM_MTP_ARGMAX_LOGPROBS=0` turns it off). Grammars and token filters stay refused
  with MTP at `--max-num-seqs` > 1.
  A step that runs every lane's split head before the tails (a lane's first verify after an admission, in the
  `logits` path or the logprobs fallback) overwrites a later lane's head roots with an earlier lane's trace scratch
  (they were allocated inside the head's capture): that lane drafts from garbage once, and the MTP layer keeps a+1
  garbage rows. Tokens are unaffected (the target model's state is not touched). `QWEN38_MTP_LANE_DRAFT_FIX=1`
  (the default since D15b) allocates the roots before any capture (D15, `2026-11-28 - q38fn d15 mtp lane draft`);
  `0` keeps the old capture for A/B (it changes drafts after an overwritten head, so logprob values and sampled
  streams differ from `1`; greedy tokens are equal).

The OpenAI endpoints are vLLM's (`/v1/completions`, `/v1/chat/completions`); `--reasoning-parser qwen3` is set.

Images (`image_url` content in chat messages) are served at TP1 and TP2: the vision tower runs on the host, inside
vLLM's engine process, on the GPU when torch sees one (the CUDA venv) and otherwise on the CPU
(`QWEN38_VLLM_VISION_DEVICE=auto|cuda|cpu|off`); its features enter the chain through the chunk prefill. By default an
image is resized to at most 1792² pixels and a prompt takes at most 4 images; `--mm-processor-kwargs
'{"max_pixels": N}'` and `--limit-mm-per-prompt '{"image": N}'` change that. Video is not served.

## Testing

```bash
QWEN38_CHECKPOINT="$CHECKPOINT" python_env/bin/python -m pytest models/demos/blackhole/qwen38_flash_next/tests
```

`tests/` holds the no-device tests, the checkpoint-reading component tests (skipped without `QWEN38_CHECKPOINT`)
and the device tests (`*_device.py`, `*_tp.py`). `tests/test_gdn_public_device.py` checks the public GDN dispatch
against an independent recurrence; set `QWEN38_FUSED_DEVICE_TEST=1` on the held mesh.
[docs/TESTING.md](docs/TESTING.md) covers the acceptance gate and the reference corpus.

`tools/benchmark.py` scores and times GSM8K through a live OpenAI endpoint (the official 1,319-item test file at
revision `3101c7d5072418e28b9008a6636bde82a006892c`, hash-checked; `--limit 64` takes its first 64 items).
`tools/report.py` with `CI=true` writes the standard tt-metal benchmark data; `--device-name` names the chips the run
used (`P150x4`, or `P300x2` for a QuietBox 2) and `--mtp-drafts` the server's `--mtp`.

```bash
python -m models.demos.blackhole.qwen38_flash_next.tools.benchmark \
  --checkpoint "$CHECKPOINT" --dataset "$GSM8K_TEST_JSONL" --output-dir "$RESULTS"
CI=true python -m models.demos.blackhole.qwen38_flash_next.tools.report "$RESULTS/summary.json" \
  --device-name P150x4 --mtp-drafts 4
```

### End-to-end demo

`demo/chat_demo.py` starts the server through the launcher with `--mtp 4 --acceptance --require-json-96`, so it
serves only after the `json` record matches 96/96. It then runs `tools/benchmark.py` on the first 64 GSM8K test
items through the server's endpoint, requires the benchmark's 0.80 floor, and stops the server. With `CI=true` it also
writes the benchmark data (`tools/report.py`).

```bash
MODEL_WEIGHTS_DIR="$CHECKPOINT" QWEN38_CACHE_ROOT="$CACHE_ROOT" QWEN38_DEVICE_NODES=4,5,6,7 \
  python_env/bin/python -m pytest models/demos/blackhole/qwen38_flash_next/demo/chat_demo.py
```

`QWEN38_PROFILE` picks the launcher profile (`p150-line` by default) and `QWEN38_DEVICE_NODES` the four chips of a
larger host. The BF4 expert cache must be in place (`--prepare-only`). On the 1x4 p150 line the demo took 13.5 min:
start-up 486 s with cold component and JIT caches, GSM8K 58/64 in 296 s. No CI pipeline runs the demo or the device
tests yet; run them on a held 1x4 mesh.

## Validation

- The acceptance gate: the `json` record matches the CPU reference 96/96 (`--require-json-96`). Other greedy
  records leave the CPU stream after a near-tie; their first divergence index is recorded per run
  ([docs/NUMERICS.md](docs/NUMERICS.md)).
- Reference agreement, task quality (GSM8K) and runtime reuse are separate gates; record each with the model
  commit, tt-metal identity, compiler, topology, checkpoint revision, command and saved responses.
