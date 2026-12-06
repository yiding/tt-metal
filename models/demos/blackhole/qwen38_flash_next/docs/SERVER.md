# The chat server

`tools/run_qwen38_chat_server.sh` starts `tools/qwen38_chat_server.py` on one 1x4 mesh; `--help` lists its flags.
This page covers what the flags do not: start-up, the request rules, `/health`, follow-up turns, lanes and MTP.

## Start-up

- **PLE table**: decode reads rows of the PLE n-gram table from the checkpoint through the host page cache. On a
  host whose RAM holds it, `tools/prewarm_ple_table.py --checkpoint DIR` reads it once before the start
  (`--report-only` prints the residency only).
- **Launcher**: prints the checkout, interpreter and `ttnn` extension, then exports the profile's mesh graph
  descriptor, the device set, the cache and log roots and `TT_METAL_HOME`. It starts the server with `--sampling` and
  `--stall-seconds 300` unless told otherwise. It takes no device locks.
- **Runtime admission** (`tools/runtime_admission.py`): the interpreter's `ttnn` and its extension must resolve
  under this checkout, or the start is refused with both paths. The checkout's head, tree, dirty flag and extension
  digest become the runtime identity, recorded in the cache namespaces, every response's `system_fingerprint` and
  `result.json`. A tree without git history needs `QWEN38_TT_METAL_SHA`.
- **BF4 expert cache** (`<cache-root>/caches/bf4-experts/`): the first start converts the routed experts of every
  MoE layer; `--prepare-only --bf4-stage-limit N` converts at most N layers per run and resumes. The cache is keyed by
  the checkpoint, the converter's sources and the mesh's DRAM bank count and order, not by the tt-metal revision.
  Every start re-packs one expert and compares it with the cache; a mismatch is refused, naming the layer, expert and
  tensor.
- **Decode expert cache** (M5): on the two-card profile with a context of at most 32768 and 1-2 lanes, the launcher
  turns on the decode expert cache with its resident layers and warm set (`INFO qwen38: expert cache on ...`);
  `QWEN38_EXPERT_CACHE=0` is the launch without it, exactly. Other one- and two-card launches run without it (one
  info line). [VLLM.md](VLLM.md#decode-expert-cache) covers what it does, the knobs and the log lines.
- **READY**: the weights load, the traces are captured, the acceptance records replay
  ([NUMERICS.md](NUMERICS.md)), then the server writes `READY` and listens.

The run directory (`<cache-root>/runs/<stamp>/`) holds `READY`, `phase-markers.jsonl`, `requests.jsonl`,
`acceptance.json` and, at shutdown, `result.json` and `STOPPED`.

## Endpoints

`POST /v1/chat/completions` (SSE stream or one JSON document), `GET /v1/models`, `GET /v1/models/<id>` (another id is
404 `model_not_found`) and `GET /health`. `/health` reports the context limit, the sampling mode and defaults, the
free DRAM after the captures, the runtime identity, the defaults (`defaults.system_prompt` is null), the
`logprobs_normalizer` and `current_request` with the seconds since its last device step; MTP, lanes and vision
servers add their own blocks. `HEAD` and `OPTIONS` are served; a request body needs `Content-Length`.

## Requests

- Fields: `messages`, `max_tokens` / `max_completion_tokens` (default and limit: the remaining context), `stream`,
  `stop`, `tools` / `tool_choice` (OpenAI shape), `enable_thinking` (default true; reasoning streams as
  `reasoning_content`), `reasoning_effort`, `thinking_budget`, `ignore_eos`, `seed`, `temperature`, `top_p`, `top_k`,
  `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logprobs`. `chat_template_kwargs`
  means the same as the top-level fields; JSON `null` is an absent field.
- A request naming no sampling field is greedy: the argmax stream the acceptance replay measures. `temperature > 0`
  samples; another sampling field alone samples with the model card's profile (`/health.sampling_defaults`). A
  `--no-sampling` server refuses sampling fields unless `temperature` is 0.
- The device samples in the TAIL trace when the request's parameters are in its range, otherwise the host samples
  the same candidate row; `qwen38.sampling.sampler` names the path. `--host-sampler` keeps every request on the
  host. `logprobs` are relative to the candidate row (`logprobs_normalizer`).
- What the server cannot honour is refused with HTTP 400, never dropped: `response_format` other than `text`,
  `logit_bias`, `parallel_tool_calls: false`, `extra_body.mtp_drafts`. Unknown fields are logged.
- One request decodes at a time and up to `--queue-limit` (4) wait; the next gets HTTP 503 with `Retry-After`. A
  prompt over the context limit gets HTTP 400 `context_length_exceeded`.
- **Images**: `image_url` parts with `data:` URLs only (nothing is fetched). `detail` `auto` / `high` use the
  checkpoint's image processor; `low` caps the pixel count at 512 x 512. Video parts, images in a system message
  and unknown part types are HTTP 400; undecodable bytes are `invalid_image`. The vision tower loads at start when
  the DRAM admission allows it; otherwise the server starts text-only and image requests get `vision_unavailable`.
  `usage.prompt_tokens` counts the image tokens; `qwen38.vision` reports the grids and tower time. On TP1 / TP2 an
  image prompt from the streamed cutoff (at TP2 672 rows, 448 with the chunk pipeline off) up takes the streamed prefill like a text prompt
  (`QWEN38_STREAMED_IMAGES`, default on; `0` keeps every image prompt on the chunk driver, about 1.3 ms per token
  slower); see `PREFILL.md`. TP4 keeps the chunk driver.

## Follow-up turns and the prompt-end snapshot

The device prompt is the client's messages rendered by the chat template; the server adds no system prompt and
reasoning never re-enters the context. When the new render extends the committed ids the server prefills only the
new turn (`qwen38.prefix_reused`). Otherwise, before resetting, it tries the prompt-end snapshot: before the last
prompt token of every request the chain copies the recurrent state (GDN states and ring slots, PLE slots, QSA
staging and raw-key rings; the KV caches are positional) into a resident snapshot, and a request whose render extends
those ids restores it and prefills only the tail (`qwen38.prefix_restored`). This is what keeps thinking
conversations incremental, since the template re-renders a past think block differently from what the model
generated. A diverging history resets and prefills the whole conversation (`qwen38.reset`). `snapshot_schedule`
says how exact the restored state is ([NUMERICS.md](NUMERICS.md)).

## Hang-ups, deadlines and the watchdog

- A client hang-up is noticed at the next device step or prefill event; a queued request whose client left gives up
  its place.
- A streaming request gets its role chunk on admission and an SSE `: keepalive` comment every `--heartbeat-seconds`
  (30) through the queue and the prefill. A socket write blocked for `--socket-timeout-seconds` (60) ends the request.
  `--request-deadline-seconds` (off by default) applies inside the prefill too.
- `--stall-seconds N` fires only on zero progress of the request holding the device: every decode step, prefill
  event and admission restarts its clock. On a stall the server logs `stalled` and exits 1 without releasing the
  chain, for a supervisor to restart it. N must exceed `--socket-timeout-seconds`; 0 disables it.
- SIGTERM or `--serve-seconds` drains: the request in flight ends at its next step with `qwen38.finish` `shutdown`,
  queued and new requests get 503, then the chain is released.

## Concurrent requests: `--lanes B`

`--lanes B` (B in 2..8, B x (k + 1) <= 32; needs `--mtp`; greedy only) serves up to B requests at once through the
MTP lane chain, each lane with its own KV, GDN and PLE state. A request that finds a free lane is admitted at the next
pass boundary: its prompt prefills on the single-stream chain and its state moves into the lane. The admission runs
in segments; between two segments the driver runs a pass for the decoding lanes once the admission work since their
last pass reaches `--lanes-stall-budget` seconds (default 0.5; `0` runs a pass at every segment, `off` runs every
admission whole). Lanes do not reuse prompt prefixes. Responses carry `qwen38.lanes`; `/health.lanes` has the live
counts. At start the server checks the lanes' DRAM admission, the measured growth of the lane traces and the
start-up gate ([NUMERICS.md](NUMERICS.md)).

## MTP: `--mtp K`

The launcher (`tools/run_qwen38_chat_server.sh`) turns MTP on at depth 4 by default for the two-card profiles
(`p150-x2-tp2`, `p150-x2-tp1`); `--mtp 0` or `--no-mtp` serves without it. The four-device profiles keep it opt-in.

The chain also holds the MTP layer and its verify, draft and commit traces. Greedy requests draft through the fused
verify; on an `--mtp --sampling` server sampled requests draft too, through the split verify, decided per pass by
exact speculative sampling on the host. The split verify samples its drafts on the device from the drafter's
distribution and accepts them with speculative sampling (D21; `QWEN38_MTP_SAMPLED_DRAFTS`, default on, `=0` keeps
argmax drafts with point-mass acceptance; requests with logprobs, penalties or top_k > 32 keep argmax drafts
either way). With the sampled drafts, `QWEN38_MTP_SPEC_DEVICE_ACCEPT` (D26; default on since D31, `=0` off) decides
those split passes on the device instead of the host; requests its planner refuses stay host-decided.
The split verify's candidate rows (head, tail, draft; at seqs 2 the batch's) come from the greedy_tail scan's
per-row candidate lists instead of `ttnn.topk` (D32, `QWEN38_MTP_FUSED_CANDIDATES`; default on since D34, `=0` keeps
the topk chain), ~2.5 ms less device time per sampled pass at B=1 and ~3.3 ms per batch pass at B=2, same tokens.
`QWEN38_MTP_DEVICE_ACCEPT=1` (default off; needs the split verify) adds a form whose acceptance runs on the device.
MTP servers sample on the host, so `--device-sampler` with `--mtp` is refused. `--mtp-gdn-anchor layer0` re-anchors layer 0's GDN state from the 1-row recurrence. The open checks the
chain's DRAM growth against the admission's estimate (`/health.mtp.admission`). `QWEN38_MTP_SAMPLED`,
`QWEN38_MTP_PLE_EARLY`, `QWEN38_MTP_DRAFTS_PER_REQUEST` and `QWEN38_MTP_MOE_ROWS` are not read; setting one refuses
the start.

## Host CPUs: keep other work on one CCD

The routed experts that run on the CPU (`cpu/moe.py`, one worker per physical core of the process's affinity) make
decode sensitive to other CPU work on the host, for this server and for the vLLM serve ([VLLM.md](VLLM.md)) alike.
On the 24-core / 48-thread Threadripper PRO 9965WX (4 CCDs of 6 cores, L3 domains 0-5,24-29 | 6-11,30-35 |
12-17,36-41 | 18-23,42-47; CPU c's SMT sibling is c+24):

- Leave the server unpinned, and confine every other CPU-heavy job (tests, builds, analysis) to CCD 3:
  `taskset -c 18-23,42-47 nice -n 10 CMD`, at most 12 threads or pytest workers.
- Pinning the server itself buys nothing once the other work is confined, and pinning it to fewer cores costs
  decode time on a quiet host (fewer expert workers).

Measured (D27, 2026-12-01; vLLM serve TP2, `--max-num-seqs 2`, MTP 4, sampled thinking prompts, median step time
B=1 / B=2; load: one pure-Python spinner, or half spinners and half numpy streaming copies, on each CPU of the named
set):

| server CPUs | other load | step ms B=1 / B=2 |
|---|---|---|
| all | none | 59.2-59.9 / 94.4 |
| all | CCD 3, spinners / streaming | 64.0 / 101.2, 64.1 / 101.9 |
| all | CCDs 2-3 (not confined), spinners / streaming | 75.9 / 118.9, 77.9 / 121.0 |
| CCDs 0-2 (`taskset -c 0-17,24-41`) | none | 62.2 / 100.6 |
| CCDs 0-2 | CCD 3, spinners / streaming | 65.3 / 103.4, 67.2 / 108.9 |
| CCDs 0-1 | none | 69.1 / 114.6 |

"none": no load on CCDs 0-2 (other agents' jobs, already confined, could still run on CCD 3). The streaming copies
(memory bandwidth) add 0-5% beyond the spinners (cores): most of the penalty is CPU time taken from the expert
workers, which confinement removes. (Six streams on one CCD may also be capped by that CCD's own memory link; a
bandwidth-heavy job spread over more CCDs was not measured.)
