# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W4: long-context accuracy gate, device vs device (no model behaviour change).

Compares two settings (A, B) of the server's chain (``qwen38_chain_build``: traced decode, chunked + streamed prefill,
device sampler, MTP off) at long positions, where the CPU fp32 oracle is impractical. Lab note:
``2026-11-21 - q38fn long accuracy gate`` (how to run, the prompt set, proposed thresholds).

Subcommands:

``prompts`` (CPU) the prompt set as JSON: real-text chat prompts (the Vim manual, Python standard library source,
            the tt-metal docs) from 2k to 250k tokens, each one user turn ending in a question with a long answer,
            plus "windows": stretches inside the document whose positions are teacher-forced on the document's own
            tokens (in-document next-token prediction at depth 2k / 8k / 32k / 128k). ``--set 262k`` or ``32k``.
``run``     (hardware) one setting over the set, in one process. Without ``--reference`` it is the REFERENCE run:
            every window teacher-forced, then greedy generation of ``--gen`` tokens from the prompt end (stops at an
            EOS). With ``--reference DIR`` every prompt is teacher-forced over the reference's generation, so its
            positions are the reference's positions. Per position it stores (``<out>/<label>.pt``):
              - ``lse``: logsumexp of the full fp32 logits row (fp64);
              - ``top_ids`` / ``top_vals``: its own top-K (K = ``--topk``, 2048);
              - ``ref_vals``: its logits at the reference's top-K ids (teacher-forced runs);
              - ``token``: the device token row (the greedy argmax the chain itself produces);
              - ``full``: the whole row for the first ``--full-rows`` positions of every segment, and (reference)
                every row whose mass beyond its top-K exceeds ``--full-tail`` (1e-3); a compared run keeps the rows
                its reference kept. bf16 when the row is bf16-exact (the device logits are), else fp32.
            ``--eval-set`` also runs the 13-prompt numerics evaluation set (the last prompt position + 16, full logits
            in ``qwen38_numerics``'s set layout, ``<out>/eval-set/<prompt>/logits.pt``), so each setting's KL vs the
            CPU fp32 oracle comes from the same chain and build.
``compare`` (CPU) a run against the reference: per prompt / segment / depth bucket and pooled: KL(ref || run) mean,
            p99, max; top-1 agreement; top-5 set changes; bitwise-equal rows; the free-running greedy divergence (the
            first generated token the run's own argmax would have changed; exact, see below); the compact-KL check on
            the full rows; with ``--oracle`` each run's evaluation-set KL vs the fp32 oracle.

Why teacher forcing on the reference's generation gives the free-running divergence: the run's greedy stream equals
the reference's until the first position where the run's argmax differs, and up to that position its inputs are the
reference's tokens. So the first teacher-forced position whose token row differs from the reference's next token is
exactly where a free-running greedy stream of the run would first differ.

Compact KL: with S the reference's top-K ids, p = softmax(ref), q = softmax(run),
``KL_S = sum_{i in S} p_i log(p_i / q_i) + p_T log(p_T / q_T)`` with the tails p_T = 1 - sum_S p, q_T = 1 - sum_S q.
It is the KL of the two distributions coarsened to S + one "other" bucket, a lower bound of the full KL (grouping
never increases KL); the gap is p_T * KL(p_tail || q_tail), i.e. of the order of the reference's tail mass beyond
the top-K times the run's relative change there. Rows whose tail exceeds ``--full-tail`` are kept in full and use
the exact KL, so the compact form is only used where p_T <= 1e-3 (``tail_beyond_topk_max_compact_rows``).
``compare`` also reports the compact KL against the exact one on every full row (``full_check``).

usage (see the lab note):
  python -m ...tools.m4.long_accuracy_gate prompts --set 262k --out prompts-262k.json
  run.sh A-ref   ... long_accuracy_gate run --prompts prompts-262k.json --context 262144 --eval-set
  run.sh B       ... long_accuracy_gate run --prompts prompts-262k.json --context 262144 --eval-set --reference A-ref
  python -m ...tools.m4.long_accuracy_gate compare --ref A-ref --runs A2 B --oracle .../set-oracle-fp32
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch

T0 = time.monotonic()
CHECKPOINT = Path("/data/models/Qwen3.8-Flash-Next")
CACHE_ROOT = Path("/data/models/qwen38-cache")
TOPK = 2048
FULL_TAIL = 1e-3  # keep the full row when the reference's mass beyond its top-K exceeds this
EVAL_SET = (
    "chat", "code", "document", "fact", "json", "list", "math", "multilingual", "prose", "refactor", "sky", "story",
    "summary",
)  # fmt: skip
# depth buckets for the pooled tables (by position)
BUCKETS = ((0, 4096, "<4k"), (4096, 16384, "4k-16k"), (16384, 65536, "16k-64k"), (65536, 163840, "64k-160k"),
           (163840, 1 << 30, ">=160k"))  # fmt: skip


def log(event: str, **kw: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "since": round(time.monotonic() - T0, 1), "event": event, **kw},
                     default=str), flush=True)  # fmt: skip


# ---------------------------------------------------------------- prompts (CPU)

VIM_DOC = Path("/usr/share/vim/vim91/doc")
PY_LIB = Path("/usr/lib/python3.14")
TT_DOCS = Path("/data/tt-metal/docs/source")

QUESTIONS = {
    "vim-sum": (
        "\n\n---\nAbove is a long excerpt from a software manual. Write a detailed, well-organised summary of it for a "
        "new user: the main concepts, the most useful commands with their keys, and how the parts fit together. Use "
        "headings and bullet points."
    ),
    "vim-qa": (
        "\n\n---\nAbove is a long excerpt from a software manual. Somewhere in it there is a sentence giving the access "
        "code for the blue vault. Reply with only a JSON object with two keys: \"vault_code\" (the access code for the "
        "blue vault, exactly as written) and \"topics\" (a list of 12 objects, each with \"title\" and a one-sentence "
        "\"summary\", describing 12 different topics covered in the excerpt)."
    ),
    "code": (
        "\n\n---\nAbove are modules of the Python standard library. Explain in detail what the last module does and how "
        "its main classes and functions work together, then write a short example program that uses it, with "
        "comments."
    ),
    "docs": (
        "\n\n---\nAbove is documentation of a software project. Write a step-by-step tutorial for a new developer based "
        "on it: what the project is, how to set it up, the key concepts, and a worked example. Use headings."
    ),
}
NEEDLE = "\n\nImportant notice: the access code for the blue vault is {code}. Keep it safe.\n\n"
CODES = ["7319-KESTREL", "4482-MARMOT", "9051-HERON", "2864-LYNX", "6137-OSPREY"]


def corpus(kind: str) -> str:
    if kind.startswith("vim"):
        files = sorted(VIM_DOC.glob("usr_*.txt")) + sorted(
            p for p in VIM_DOC.glob("*.txt") if not p.name.startswith("usr_")
        )
        return "\n\n".join(p.read_text(errors="replace") for p in files)
    if kind == "code":
        files = sorted(PY_LIB.glob("*.py"))
        return "\n\n".join(f"# ===== file: {p.name} =====\n" + p.read_text(errors="replace") for p in files)
    if kind == "docs":
        files = sorted(p for p in TT_DOCS.rglob("*") if p.suffix in (".rst", ".md"))
        return "\n\n".join(f"===== {p.relative_to(TT_DOCS)} =====\n" + p.read_text(errors="replace") for p in files)
    raise SystemExit(f"unknown corpus {kind}")


# (label, corpus kind, target tokens, corpus offset in tokens, window starts)
SETS = {
    "262k": (
        ("vim-sum-250k", "vim-sum", 250_000, 0, (2048, 8192, 32768, 131072)),
        ("code-128k", "code", 128_000, 0, (2048, 8192, 32768)),
        ("docs-32k", "docs", 32_000, 0, (2048, 8192)),
        ("vim-qa-8k", "vim-qa", 8_192, 400_000, (2048,)),
        ("code-8k", "code", 8_192, 600_000, (2048,)),
        ("vim-qa-2k", "vim-qa", 2_048, 500_000, ()),
        ("code-2k", "code", 2_048, 800_000, ()),
        ("docs-2k", "docs", 2_048, 100_000, ()),
    ),
    "32k": (
        ("vim-sum-32k", "vim-sum", 32_000, 0, (2048, 8192)),
        ("code-32k", "code", 32_000, 0, (2048, 8192)),
        ("docs-32k", "docs", 32_000, 0, (2048, 8192)),
        ("vim-qa-8k", "vim-qa", 8_192, 400_000, (2048,)),
        ("code-8k", "code", 8_192, 600_000, (2048,)),
        ("vim-qa-2k", "vim-qa", 2_048, 500_000, ()),
        ("code-2k", "code", 2_048, 800_000, ()),
        ("docs-2k", "docs", 2_048, 100_000, ()),
    ),
}


def cmd_prompts(args: argparse.Namespace) -> None:
    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_protocol as protocol

    tok = Qwen38OfficialChatTemplate(CHECKPOINT).tokenizer
    corpora: dict[str, list[int]] = {}

    def render(body: str) -> list[int]:
        return protocol.render_prompt(
            tok, [{"role": "user", "content": body}], [], enable_thinking=False, reasoning_effort="medium"
        )

    specs = []
    for index, (label, kind, target, offset, windows) in enumerate(SETS[args.set]):
        source = kind.split("-")[0] if kind != "code" and kind != "docs" else kind
        if source not in corpora:
            corpora[source] = tok.encode(corpus(source), add_special_tokens=False)
            print(f"corpus {source}: {len(corpora[source])} tokens", flush=True)
        doc = corpora[source]
        question = QUESTIONS[kind]
        overhead = len(render("x" + question)) - 1
        needle = NEEDLE.format(code=CODES[index % len(CODES)]) if kind == "vim-qa" else ""
        budget = target - overhead - (len(tok.encode(needle, add_special_tokens=False)) if needle else 0) - 8
        if offset + budget > len(doc):
            raise SystemExit(f"{label}: needs tokens [{offset}, {offset + budget}), corpus has {len(doc)}")
        piece = doc[offset : offset + budget]
        if needle:
            half = budget // 2
            body = tok.decode(piece[:half]) + needle + tok.decode(piece[half:]) + question
        else:
            body = tok.decode(piece) + question
        ids = render(body)
        if any(w + args.window >= len(ids) - len(render("x" + question)) for w in windows):
            raise SystemExit(f"{label}: a window runs past the document")
        specs.append({"label": label, "kind": kind, "target": target, "prompt_token_ids": ids,
                      "windows": list(windows), "needle_code": CODES[index % len(CODES)] if needle else None})  # fmt: skip
        print(f"{label}: {len(ids)} tokens, windows {list(windows)}", flush=True)
    Path(args.out).write_text(json.dumps({"set": args.set, "window": args.window, "prompts": specs}))


# ---------------------------------------------------------------- run (hardware)


class RowSink:
    """Per position: lse, own top-K, logits at the reference's top-K ids, the token row; full rows on request."""

    def __init__(self, topk: int, reference: dict[str, Any] | None) -> None:
        self.topk = topk
        self.reference = reference
        self.ref_index = {} if reference is None else {int(p): i for i, p in enumerate(reference["positions"])}
        self.positions: list[int] = []
        self.segments: list[str] = []
        self.tokens: list[int] = []
        self.lse: list[float] = []
        self.top_ids: list[torch.Tensor] = []
        self.top_vals: list[torch.Tensor] = []
        self.ref_vals: list[torch.Tensor] = []
        self.full: dict[int, torch.Tensor] = {}
        self.bf16_exact = True

    def add(self, position: int, segment: str, token: int, row: torch.Tensor, keep_full: bool,
            full_tail: float | None = None) -> None:
        """``keep_full``: store the whole row; ``full_tail``: also when the mass beyond the top-K exceeds it (a
        reference run; a compared run keeps the rows its reference kept)."""

        row = row.float().reshape(-1)
        self.positions.append(position)
        self.segments.append(segment)
        self.tokens.append(int(token))
        lse = float(torch.logsumexp(row.double(), dim=0))
        self.lse.append(lse)
        top = torch.topk(row, self.topk)
        if full_tail is not None and not keep_full:
            keep_full = 1 - math.exp(float(torch.logsumexp(top.values.double(), dim=0)) - lse) > full_tail
        if self.reference is not None and position in self.reference["full"]:
            keep_full = True
        self.top_ids.append(top.indices.to(torch.int32))
        self.top_vals.append(top.values)
        if self.reference is not None:
            i = self.ref_index[position]
            self.ref_vals.append(row[self.reference["top_ids"][i].long()])
        if keep_full:
            exact = torch.equal(row, row.bfloat16().float())
            self.bf16_exact &= exact
            self.full[position] = row.bfloat16() if exact else row.clone()

    def save(self, path: Path, meta: dict[str, Any]) -> None:
        out = {
            "meta": {**meta, "bf16_exact": self.bf16_exact},
            "positions": torch.tensor(self.positions, dtype=torch.int64),
            "segments": self.segments,
            "tokens": torch.tensor(self.tokens, dtype=torch.int64),
            "lse": torch.tensor(self.lse, dtype=torch.float64),
            "top_ids": torch.stack(self.top_ids) if self.top_ids else torch.empty(0, self.topk, dtype=torch.int32),
            "top_vals": torch.stack(self.top_vals) if self.top_vals else torch.empty(0, self.topk),
            "full": self.full,
        }
        if self.reference is not None:
            out["ref_vals"] = torch.stack(self.ref_vals)
        torch.save(out, path)


def prompt_plan(spec: dict[str, Any], window: int) -> tuple[list[tuple[int, str]], int]:
    """(position, segment) of every teacher-forced window position, and the last prompt position."""

    wanted = []
    for start in spec["windows"]:
        wanted += [(p, f"win{start}") for p in range(start, start + window)]
    return wanted, len(spec["prompt_token_ids"]) - 1


def run_prompt(session, spec, args, reference, tokenizer) -> dict[str, Any]:
    from models.demos.blackhole.qwen38_flash_next.chat import EOS_TOKEN_IDS
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import RESIDUE_CLASSES

    prompt = [int(t) for t in spec["prompt_token_ids"]]
    windows, last = prompt_plan(spec, args.window)
    sink = RowSink(args.topk, reference)
    segment_of = dict(windows)
    first_of_segment: dict[str, int] = {}

    def keep(position: int, segment: str) -> bool:
        first_of_segment.setdefault(segment, position)
        return position - first_of_segment[segment] < args.full_rows

    tail = args.full_tail if reference is None else None

    started = time.monotonic()
    if reference is None:
        # windows + the prompt end teacher-forced, then greedy generation from the device's own token row
        rows = session.teacher_force(
            prompt, positions=[p for p, _ in windows] + [last], prefill_mode="chunked", full_logits=True
        )
        prefill_s = time.monotonic() - started
        for p in sorted(rows.full_logits):
            segment = segment_of.get(p, "gen")
            sink.add(p, segment, rows.rows[p][0], rows.full_logits[p], keep(p, segment), tail)
        token = int(rows.rows[last][0])
        generated = [token]
        decode_started = time.monotonic()
        with session.chain.loop_guard():
            while len(generated) < args.gen and token not in EOS_TOKEN_IDS:
                session._forced_step(token)
                position = len(session.committed) - 1
                token = int(session.chain.read_token_row())
                full = session.sampling.read_full_logits(position % RESIDUE_CLASSES)
                sink.add(position, "gen", token, full, keep(position, "gen"), tail)
                generated.append(token)
        session.row_unconsumed = True
        session.row_token = None
        decode_s = time.monotonic() - decode_started
    else:
        ref_positions = [int(p) for p in reference["positions"]]
        ref_tokens = [int(t) for t in reference["tokens"]]
        gen_positions = [p for p, s in zip(ref_positions, reference["segments"]) if s == "gen"]
        # the reference's generated tokens: the token row at position p is the token at p + 1
        generated = [t for p, t, s in zip(ref_positions, ref_tokens, reference["segments"]) if s == "gen"]
        if gen_positions[0] != last or reference["meta"]["prompt_tokens"] != len(prompt):
            raise SystemExit(f"{spec['label']}: the reference was run on a different prompt")
        sequence = prompt + generated[:-1]
        rows = session.teacher_force(sequence, positions=ref_positions, prefill_mode="chunked", full_logits=True)
        prefill_s = time.monotonic() - started  # includes the teacher-forced steps
        decode_s = 0.0
        for p in sorted(rows.full_logits):
            segment = segment_of.get(p, "gen")
            sink.add(p, segment, rows.rows[p][0], rows.full_logits[p], keep(p, segment), tail)
    meta = {"label": spec["label"], "kind": spec["kind"], "prompt_tokens": len(prompt), "windows": spec["windows"],
            "window": args.window, "generated": len(generated), "reference": args.reference,
            "seconds": round(time.monotonic() - started, 2), "prefill_s": round(prefill_s, 2),
            "decode_s": round(decode_s, 2), "load": os.getloadavg()}  # fmt: skip
    sink.save(Path(args.out) / f"{spec['label']}.pt", meta)
    if reference is None:  # a compared run's "generated" is the reference's text
        if spec.get("needle_code"):
            meta["needle_found"] = spec["needle_code"] in tokenizer.decode(generated)
        meta["text_head"] = tokenizer.decode(generated[:48])
    return meta


def _compact_row(row: torch.Tensor) -> torch.Tensor:
    row = row.float()
    return row.bfloat16() if torch.equal(row, row.bfloat16().float()) else row


def run_eval_set(session, out: Path) -> None:
    """The numerics evaluation set (qwen38_numerics ``--prompts ... --continuation 16 --from-prompt-end``)."""

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_numerics import forced_tokens

    for prompt in EVAL_SET:
        tokens, prompt_len = forced_tokens(prompt, 16)
        rows = session.teacher_force(
            tokens, positions=list(range(prompt_len - 1, len(tokens))), prefill_mode="chunked", full_logits=True
        )
        (out / prompt).mkdir(parents=True, exist_ok=True)
        # bf16 when the row is bf16-exact (the device logits are): half the size, same values
        torch.save({int(p): _compact_row(row) for p, row in rows.full_logits.items()}, out / prompt / "logits.pt")
    log("eval_set_done")


def cmd_run(args: argparse.Namespace) -> None:
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import (
        Qwen38ChainConfig, build_chain, cache_layout, chain_plan, check_chain, open_chain_mesh, prepare_chain_cpu)  # fmt: skip
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession, resolve_route
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompt_set = json.loads(Path(args.prompts).read_text())
    if prompt_set["window"] != args.window:
        raise SystemExit(f"the prompt set was built for --window {prompt_set['window']}")
    specs = [s for s in prompt_set["prompts"] if not args.only or s["label"] in args.only]
    for spec in specs:
        if len(spec["prompt_token_ids"]) + args.gen > args.context:
            raise SystemExit(f"{spec['label']}: {len(spec['prompt_token_ids'])} + {args.gen} > {args.context}")
    profile_name = f"p150-x2-tp{TP_SIZE}"
    config = Qwen38ChainConfig(
        checkpoint=CHECKPOINT, **cache_layout(CACHE_ROOT, f"c{args.context}-{profile_name}"), tp=TP_SIZE,
        allocated_context=args.context, prefill_mode="chunked", sampling=True, device_sampler=True, mtp=None,
        verify_locks=False)  # fmt: skip
    plan = chain_plan(config)
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    report: dict[str, Any] = {
        "tp": TP_SIZE, "context": args.context, "prompts": args.prompts, "reference": args.reference,
        "env": {k: v for k, v in os.environ.items() if k.startswith(("QWEN38_", "TT_METAL_PINNED", "OMP_"))},
        "cwd": os.getcwd(), "load_at_start": os.getloadavg(), "results": [],
    }  # fmt: skip

    def save() -> None:
        (out / "run.json").write_text(json.dumps(report, indent=1, default=str))

    template = Qwen38OfficialChatTemplate(CHECKPOINT)
    prepared = prepare_chain_cpu(config, physical_ids=profile.route, identity=identity, marker=lambda p: None)
    mesh, _topology = open_chain_mesh(plan, profile, marker=lambda p: None)
    chain = None
    try:
        chain = build_chain(plan, prepared, mesh, marker=lambda phase: log("phase", phase=phase))
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")
        check_chain(plan, chain, session)
        report["startup_s"] = round(time.monotonic() - T0, 1)
        report["residency"] = chain.expert_residency
        log("ready", startup_s=report["startup_s"])
        save()
        if args.eval_set:
            started = time.monotonic()
            run_eval_set(session, out / "eval-set")
            report["eval_set_s"] = round(time.monotonic() - started, 1)
            save()
        for spec in specs:
            reference = None
            if args.reference:
                reference = torch.load(Path(args.reference) / f"{spec['label']}.pt")
            meta = run_prompt(session, spec, args, reference, template.tokenizer)
            log("prompt_done", **meta)
            report["results"].append(meta)
            save()
    finally:
        report["load_at_end"] = os.getloadavg()
        report["total_s"] = round(time.monotonic() - T0, 1)
        save()
        if chain is not None:
            chain.close()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


# ---------------------------------------------------------------- compare (CPU)


def compact_kl(ref: dict[str, Any], run: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """KL(ref || run) over the reference's top-K + one tail bucket (lower bound, see the module doc), and the
    reference's tail mass, per position."""

    log_p = ref["top_vals"].double() - ref["lse"][:, None]
    log_q = run["ref_vals"].double() - run["lse"][:, None]
    p = log_p.exp()
    q = log_q.exp()
    head = (p * (log_p - log_q)).sum(dim=1)
    p_tail = (1 - p.sum(dim=1)).clamp_min(0)
    q_tail = (1 - q.sum(dim=1)).clamp_min(1e-300)
    tail = torch.where(p_tail > 0, p_tail * (p_tail.clamp_min(1e-300).log() - q_tail.log()), torch.zeros_like(p_tail))
    return (head + tail).clamp_min(0), p_tail


def full_kl(a: torch.Tensor, b: torch.Tensor) -> float:
    log_p = torch.log_softmax(a.double(), dim=-1)
    log_q = torch.log_softmax(b.double(), dim=-1)
    return float((log_p.exp() * (log_p - log_q)).sum())


def stats(kls: torch.Tensor, top1: torch.Tensor, top5: torch.Tensor, bitwise: torch.Tensor) -> dict[str, Any]:
    if kls.numel() == 0:
        return {"positions": 0}
    ordered = torch.sort(kls).values
    n = len(ordered)
    return {
        "positions": n,
        "kl_mean": float(kls.mean()),
        "kl_p99": float(ordered[min(n - 1, math.ceil(0.99 * n) - 1)]),
        "kl_max": float(ordered[-1]),
        "top1_agree": float(top1.double().mean()),
        "top5_set_changed": float(top5.double().mean()),
        "bitwise_rows": float(bitwise.double().mean()),
    }


def compare_one(ref: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    if not torch.equal(ref["positions"], run["positions"]):
        raise SystemExit(f"{ref['meta']['label']}: positions differ between the reference and the run")
    compact, p_tail = compact_kl(ref, run)
    kls = compact.clone()
    exact = torch.zeros(len(kls), dtype=torch.bool)
    checks = []
    for i, position in enumerate(ref["positions"].tolist()):
        if position in ref["full"] and position in run["full"]:
            kls[i] = full_kl(ref["full"][position], run["full"][position])
            exact[i] = True
            checks.append((float(kls[i]), float(compact[i]), float(p_tail[i])))
    top1 = ref["top_ids"][:, 0] == run["top_ids"][:, 0]
    top5 = torch.tensor([set(a[:5].tolist()) != set(b[:5].tolist()) for a, b in zip(ref["top_ids"], run["top_ids"])])
    bitwise = (ref["lse"] == run["lse"]) & (ref["top_vals"] == run["top_vals"]).all(1) & (
        ref["top_ids"] == run["top_ids"]
    ).all(1)
    segments = ref["segments"]
    positions = ref["positions"]
    report: dict[str, Any] = {"all": stats(kls, top1, top5, bitwise), "segments": {}}
    for segment in dict.fromkeys(segments):
        index = torch.tensor([s == segment for s in segments])
        report["segments"][segment] = {**stats(kls[index], top1[index], top5[index], bitwise[index]),
                                       "tail_max": float(p_tail[index].max())}  # fmt: skip
    # free-running divergence: the first generated position whose token row differs from the reference's
    gen = [i for i, s in enumerate(segments) if s == "gen"]
    diverge = next((k for k, i in enumerate(gen) if int(run["tokens"][i]) != int(ref["tokens"][i])), None)
    report["greedy"] = {"generated": len(gen), "first_diff": diverge,
                        "diverged_at_position": None if diverge is None else int(positions[gen[diverge]])}  # fmt: skip
    # the compact KL against the full rows both sides kept (where the full KL is used)
    report["all"]["exact_rows"] = float(exact.double().mean())
    report["all"]["tail_beyond_topk_max_compact_rows"] = float(p_tail[~exact].max()) if (~exact).any() else 0.0
    if checks:
        report["full_check"] = {
            "rows": len(checks),
            "max_abs_diff": max(abs(f - c) for f, c, _ in checks),
            "max_rel_diff_kl_gt_1e-6": max([abs(f - c) / f for f, c, _ in checks if f > 1e-6] or [0.0]),
            "full_kl_mean": sum(f for f, _, _ in checks) / len(checks),
            "compact_kl_mean": sum(c for _, c, _ in checks) / len(checks),
        }
    report["_kls"], report["_top1"], report["_top5"], report["_bitwise"] = kls, top1, top5, bitwise
    report["_positions"] = positions
    return report


def cmd_compare(args: argparse.Namespace) -> dict[str, Any]:
    ref_dir = Path(args.ref)
    labels = [p.stem for p in sorted(ref_dir.glob("*.pt"))]
    ref_run = json.loads((ref_dir / "run.json").read_text()) if (ref_dir / "run.json").exists() else {}
    order = [r["label"] for r in ref_run.get("results", [])] or labels
    report: dict[str, Any] = {"ref": str(ref_dir), "runs": {}}
    for run_dir in map(Path, args.runs):
        per_prompt: dict[str, Any] = {}
        pooled: list[dict[str, Any]] = []
        for label in order:
            if not (run_dir / f"{label}.pt").exists():
                continue
            ref = torch.load(ref_dir / f"{label}.pt")
            run = torch.load(run_dir / f"{label}.pt")
            one = compare_one(ref, run)
            pooled.append(one)
            per_prompt[label] = {k: v for k, v in one.items() if not k.startswith("_")}
        entry: dict[str, Any] = {"prompts": per_prompt}
        if pooled:
            kls = torch.cat([o["_kls"] for o in pooled])
            top1 = torch.cat([o["_top1"] for o in pooled])
            top5 = torch.cat([o["_top5"] for o in pooled])
            bitwise = torch.cat([o["_bitwise"] for o in pooled])
            positions = torch.cat([o["_positions"] for o in pooled])
            entry["pooled"] = stats(kls, top1, top5, bitwise)
            entry["by_depth"] = {}
            for lo, hi, name in BUCKETS:
                index = (positions >= lo) & (positions < hi)
                if index.any():
                    entry["by_depth"][name] = stats(kls[index], top1[index], top5[index], bitwise[index])
            diverged = [o["greedy"]["first_diff"] for o in pooled]
            entry["greedy"] = {"prompts": len(diverged), "diverged": sum(d is not None for d in diverged),
                               "first_diff": diverged}  # fmt: skip
        if args.oracle:
            entry["oracle"] = oracle_kl(args.oracle, run_dir / "eval-set")
        report["runs"][str(run_dir)] = entry
    if args.oracle:
        report["ref_oracle"] = oracle_kl(args.oracle, ref_dir / "eval-set")
    text = json.dumps(report, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text)
    print_tables(report)
    return report


def oracle_kl(oracle: str, run_set: Path) -> dict[str, Any] | None:
    """The run's evaluation set vs the CPU fp32 oracle (qwen38_numerics' set comparison: KL mean / median /
    geomean / max, top-1)."""

    if not run_set.is_dir():
        return None
    import contextlib
    import io

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_numerics import run_logit_sets

    with contextlib.redirect_stdout(io.StringIO()):
        result = run_logit_sets(argparse.Namespace(a=oracle, b=str(run_set), base=None, out=None))
    return result["all"]


def print_tables(report: dict[str, Any]) -> None:
    def row(name: str, s: dict[str, Any], extra: str = "") -> str:
        if not s.get("positions"):
            return f"| {name} | 0 |"
        return (f"| {name} | {s['positions']} | {s['kl_mean']:.3g} | {s['kl_p99']:.3g} | {s['kl_max']:.3g} | "
                f"{100 * s['top1_agree']:.2f} % | {100 * s['top5_set_changed']:.2f} % | {100 * s['bitwise_rows']:.1f} % |"
                f"{extra}")  # fmt: skip

    header = ("| | positions | KL mean | KL p99 | KL max | top-1 agree | top-5 set changed | bitwise rows | first "
              "greedy diff |\n|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    for name, entry in report["runs"].items():
        print(f"\n### {name} vs {report['ref']}\n\n{header}")
        for label, one in entry["prompts"].items():
            g = one["greedy"]
            first = "none" if g["first_diff"] is None else str(g["first_diff"])
            print(row(label, one["all"], f" {first} / {g['generated']} |"))
            for segment, s in one["segments"].items():
                print(row(f"&nbsp;&nbsp;{segment}", s, f" tail {s['tail_max']:.1e} |"))
        if "pooled" in entry:
            g = entry["greedy"]
            print(row("**pooled**", entry["pooled"], f" {g['diverged']} of {g['prompts']} prompts diverged |"))
            for bucket, s in entry["by_depth"].items():
                print(row(f"depth {bucket}", s, " |"))
        checks = [p["full_check"] for p in entry["prompts"].values() if "full_check" in p]
        if checks:
            print(f"\ncompact KL vs full rows: {sum(c['rows'] for c in checks)} rows, max |diff| "
                  f"{max(c['max_abs_diff'] for c in checks):.2e}, max rel diff (KL > 1e-6) "
                  f"{max(c['max_rel_diff_kl_gt_1e-6'] for c in checks):.2e}")  # fmt: skip
        if entry.get("oracle"):
            o = entry["oracle"]
            print(f"\neval set vs fp32 oracle: KL mean {o['kl_mean']:.5f}, median {o['kl_median']:.2e}, geomean "
                  f"{o['kl_geomean']:.2e}, max {o['kl_max']:.3f}, top-1 {100 * o['top1']:.1f} %")  # fmt: skip
    if report.get("ref_oracle"):
        o = report["ref_oracle"]
        print(f"\nreference eval set vs fp32 oracle: KL mean {o['kl_mean']:.5f}, median {o['kl_median']:.2e}, geomean "
              f"{o['kl_geomean']:.2e}, max {o['kl_max']:.3f}, top-1 {100 * o['top1']:.1f} %")  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--set", choices=sorted(SETS), required=True)
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--prompts", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--context", type=int, default=262144)
    r.add_argument("--reference", default=None, help="teacher-force over this reference run's generations")
    r.add_argument("--gen", type=int, default=256, help="greedy tokens of the reference run")
    r.add_argument("--window", type=int, default=64)
    r.add_argument("--topk", type=int, default=TOPK)
    r.add_argument("--full-rows", type=int, default=4, help="full rows kept per segment (compact-KL check)")
    r.add_argument("--full-tail", type=float, default=FULL_TAIL, help="(reference) keep rows with a larger tail")
    r.add_argument("--eval-set", action="store_true", help="also the 13-prompt set (KL vs the CPU oracle)")
    r.add_argument("--only", nargs="*", default=None, help="run only these prompt labels")
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--oracle", default=None, help="the fp32 oracle evaluation set (qwen38_numerics oracle --prompts)")
    c.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    {"prompts": cmd_prompts, "run": cmd_run, "compare": cmd_compare}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
