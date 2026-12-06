# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The streamed prefill's cutoff (U21, ``ttnn/streamed_prefill.py``) without a device: the knob's parsing
(``QWEN38_STREAM_MIN_ROWS``, ``--stream-min-rows``), the defaults per TP and chunk pipeline (TP2 since Q4c: 672 with the
pipeline on, 448 with it off; TP1: 1024 on, 512 off), the precedence (argument, environment, default), the runner and the chain
attach taking it (and logging it with its source), and the calibration sweep's recommendation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from loguru import logger

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chain_build as chain_build
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_server as server
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session_module
from models.demos.blackhole.qwen38_flash_next.ttnn import bf4 as bf4_module
from models.demos.blackhole.qwen38_flash_next.ttnn import chunk_pipeline
from models.demos.blackhole.qwen38_flash_next.ttnn import streamed_prefill as streamed_module

ENV = streamed_module.STREAM_MIN_ROWS_ENV


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(chunk_pipeline.CHUNK_PIPELINE_ENV, raising=False)
    return monkeypatch


def test_the_tables_keep_the_pipeline_off_cutoff_and_raise_the_pipelined_one() -> None:
    # STREAM_MIN_ROWS stays importable under its name (the vLLM adapter reads it): the pipeline-off cutoff
    assert streamed_module.STREAM_MIN_ROWS == {1: 512, 2: 448, 4: 0}  # Q4c: TP2 448 (the re-measured crossover)
    assert streamed_module.STREAM_MIN_ROWS_PIPELINED == {1: 1024, 2: 672, 4: 0}  # Q4c: served crossover
    assert ENV == "QWEN38_STREAM_MIN_ROWS"
    for name in ("STREAM_MIN_ROWS", "STREAM_MIN_ROWS_PIPELINED", "resolve_stream_min_rows", "parse_stream_min_rows"):
        assert name in streamed_module.__all__


@pytest.mark.parametrize(
    "value, rows", [("0", 0), ("1024", 1024), (" 768 ", 768), ("+512", 512), ("1_536", 1536), (2048, 2048), (0, 0)]
)
def test_parse_takes_a_non_negative_integer(value, rows) -> None:
    assert streamed_module.parse_stream_min_rows(value) == rows


@pytest.mark.parametrize("value", ["-1", "", "  ", "1.5", "1e3", "abc", "0x400", -1, 1.0, True, None])
def test_parse_refuses_anything_else_naming_the_knob(expect_error, value) -> None:
    with expect_error(ValueError, match=ENV):
        streamed_module.parse_stream_min_rows(value)


def test_the_environment_variable_is_read_and_validated(clean_env, expect_error) -> None:
    assert streamed_module.stream_min_rows_from_env() is None
    clean_env.setenv(ENV, "")
    assert streamed_module.stream_min_rows_from_env() is None
    clean_env.setenv(ENV, "640")
    assert streamed_module.stream_min_rows_from_env() == 640
    clean_env.setenv(ENV, "-5")
    with expect_error(ValueError, match="QWEN38_STREAM_MIN_ROWS must be an integer >= 0"):
        streamed_module.stream_min_rows_from_env()
    with expect_error(ValueError, match="QWEN38_STREAM_MIN_ROWS"):
        streamed_module.resolve_stream_min_rows(tp=2, pipelined=True)


@pytest.mark.parametrize("tp, on, off", [(1, 1024, 512), (2, 672, 448), (4, 0, 0)])
def test_the_default_follows_tp_and_the_chunk_pipeline(clean_env, tp, on, off) -> None:
    cutoff = streamed_module.resolve_stream_min_rows(tp=tp, pipelined=True)
    assert (cutoff.rows, cutoff.source) == (on, "default (chunk pipeline on)")
    cutoff = streamed_module.resolve_stream_min_rows(tp=tp, pipelined=False)
    assert (cutoff.rows, cutoff.source) == (off, "default (chunk pipeline off)")


def test_the_pipeline_off_fallback_reads_the_pipeline_switch(clean_env) -> None:
    # pipelined None: QWEN38_CHUNK_PIPELINE decides (default on)
    assert streamed_module.resolve_stream_min_rows(tp=1).rows == 1024
    assert streamed_module.resolve_stream_min_rows(tp=2).rows == 672
    clean_env.setenv(chunk_pipeline.CHUNK_PIPELINE_ENV, "0")
    cutoff = streamed_module.resolve_stream_min_rows(tp=1)
    assert (cutoff.rows, cutoff.source) == (512, "default (chunk pipeline off)")
    assert streamed_module.resolve_stream_min_rows(tp=2).rows == 448
    clean_env.setenv(chunk_pipeline.CHUNK_PIPELINE_ENV, "1")
    assert streamed_module.resolve_stream_min_rows(tp=1).rows == 1024
    assert streamed_module.resolve_stream_min_rows(tp=2).rows == 672


def test_an_argument_beats_the_environment_which_beats_the_default(clean_env) -> None:
    clean_env.setenv(ENV, "512")
    cutoff = streamed_module.resolve_stream_min_rows(tp=2, pipelined=True)
    assert (cutoff.rows, cutoff.source) == (512, "env QWEN38_STREAM_MIN_ROWS")
    clean_env.setenv(ENV, "0")  # 0: always stream
    assert streamed_module.resolve_stream_min_rows(tp=2, pipelined=False).rows == 0
    cutoff = streamed_module.resolve_stream_min_rows(1 << 30, tp=2, pipelined=True)  # a bench's forced chunk runner
    assert (cutoff.rows, cutoff.source) == (1 << 30, "argument")
    assert "1073741824 rows (argument)" in cutoff.describe()


def test_the_runner_takes_the_resolved_cutoff(clean_env) -> None:
    streamer = object()
    runner = streamed_module.streamed_prefill_runner(streamer, pipelined=True)
    expected = streamed_module.STREAM_MIN_ROWS_PIPELINED.get(streamed_module.TP_SIZE, 0)
    assert runner.min_rows == runner.cutoff.rows == expected
    assert runner.cutoff.source == "default (chunk pipeline on)"
    runner = streamed_module.streamed_prefill_runner(streamer, pipelined=False)
    assert runner.min_rows == streamed_module.STREAM_MIN_ROWS.get(streamed_module.TP_SIZE, 0)
    clean_env.setenv(ENV, "300")
    runner = streamed_module.streamed_prefill_runner(streamer, pipelined=True)
    assert (runner.min_rows, runner.cutoff.source) == (300, "env QWEN38_STREAM_MIN_ROWS")
    runner = streamed_module.streamed_prefill_runner(streamer, min_rows=0)
    assert (runner.min_rows, runner.cutoff.source) == (0, "argument")


@pytest.mark.parametrize("chunk_split", [{"split_layer": 32}, None])
def test_attach_takes_the_chains_pipeline_and_logs_the_cutoff(clean_env, chunk_split) -> None:
    """The chain open's split (``chain.chunk_pipeline``) decides the default, not only the switch: a chain whose
    chunk traces did not pipeline keeps the pipeline-off cutoff (TP1 1024 / 512, TP2 672 / 448 since Q4c).  The
    effective cutoff and its source are logged."""

    table = streamed_module.STREAM_MIN_ROWS_PIPELINED if chunk_split is not None else streamed_module.STREAM_MIN_ROWS
    rows = table.get(streamed_module.TP_SIZE)

    made = []

    class Streamer:
        def __init__(self, *args, **kwargs):
            made.append(kwargs)

    clean_env.setattr(bf4_module, "Qwen38BF4PrefillStreamer", Streamer)
    builder = SimpleNamespace(
        expert_streamer=SimpleNamespace(cache="cache"), mesh_device="mesh", mesh_contract="contract"
    )
    chain = SimpleNamespace(construction=SimpleNamespace(builder=builder), chunk_pipeline=chunk_split)
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="INFO")
    try:
        streamed_module.attach_streamed_prefill(chain, upload_cq=1)
        if streamed_module.TP_SIZE != 4:
            assert chain.prefill_runner.min_rows == rows
        source = "on" if chunk_split is not None else "off"
        assert any(
            f"streamed prefill cutoff {chain.prefill_runner.min_rows} rows (default (chunk pipeline {source}))" in m
            for m in messages
        ), messages
        messages.clear()
        clean_env.setenv(ENV, "512")
        streamed_module.attach_streamed_prefill(chain, upload_cq=1)
        assert chain.prefill_runner.min_rows == 512
        assert any("streamed prefill cutoff 512 rows (env QWEN38_STREAM_MIN_ROWS)" in m for m in messages), messages
        messages.clear()
        streamed_module.attach_streamed_prefill(chain, upload_cq=1, min_rows=700)  # the CLI / chain config
        assert (chain.prefill_runner.min_rows, chain.prefill_runner.cutoff.source) == (700, "argument")
        assert any("streamed prefill cutoff 700 rows (argument)" in m for m in messages), messages
    finally:
        logger.remove(sink)
    assert len(made) == 3


def test_the_chat_server_flag_parses_and_validates(expect_error) -> None:
    parser = server._parser()
    argv = "--checkpoint c --component-cache-root c --routed-bf4-scratch-root c --model-io-cache-root c".split()
    argv += ["--phase-log", "p"]
    assert parser.parse_args(argv).stream_min_rows is None
    assert parser.parse_args(argv + ["--stream-min-rows", "512"]).stream_min_rows == 512
    assert parser.parse_args(argv + ["--stream-min-rows", "0"]).stream_min_rows == 0
    for bad in ("-1", "1.5", "soon"):
        with expect_error(SystemExit):  # allow-pytest.raises: argparse refuses the value
            parser.parse_args(argv + ["--stream-min-rows", bad])
    with expect_error(Exception, match="--stream-min-rows must be an integer >= 0"):
        server.stream_min_rows_argument("-1")


def test_the_completion_reports_the_streamed_path() -> None:
    fields = session_module.Qwen38ChatCompletion.__dataclass_fields__
    assert fields["prefill_streamed"].default is False


@pytest.mark.parametrize(
    "chunk, streamed, rows, note",
    [
        # U20's TP2 numbers (pipeline on): chunk wins to 1500, streaming at 2048, crossover ~1597
        (
            {700: 1.07, 1000: 1.51, 1500: 2.10, 2048: 2.82},
            {700: 1.83, 1000: 1.78, 1500: 2.24, 2048: 2.17},
            1536,
            "crossover ~1597",
        ),
        # a slower host: streaming already wins at 1000
        ({512: 1.0, 700: 1.6, 1000: 2.4}, {512: 1.6, 700: 1.8, 1000: 2.0}, 768, "crossover ~"),
        ({512: 0.5, 1000: 1.0}, {512: 1.5, 1000: 2.0}, 1024, "measure longer"),
        ({600: 2.0, 1000: 3.0}, {600: 1.0, 1000: 1.5}, 512, "measure shorter"),
        # noisy: wins flip (chunk, stream, chunk, stream) -> the first length from which streaming always wins
        ({500: 1.0, 700: 2.0, 1000: 1.0, 1500: 3.0}, {500: 1.5, 700: 1.5, 1000: 1.5, 1500: 2.0}, 1152, "flips"),
    ],
)
def test_the_recommendation_interpolates_the_crossover(chunk, streamed, rows, note) -> None:
    got, text = streamed_module.recommend_stream_min_rows(chunk, streamed)
    assert got == rows and note in text, (got, text)


def test_the_recommendation_needs_a_common_length(expect_error) -> None:
    with expect_error(ValueError, match="no prompt length"):
        streamed_module.recommend_stream_min_rows({512: 1.0}, {700: 1.0})


def _chain_config(**overrides):
    root = Path("/nonexistent/qwen38")
    fields = dict(
        checkpoint=root / "checkpoint",
        component_cache_root=root / "components",
        routed_bf4_scratch_root=root / "bf4",
        model_io_cache_root=root / "model-io",
    )
    fields.update(overrides)
    return chain_build.Qwen38ChainConfig(**fields)


def _plan(**overrides):
    return chain_build.chain_plan(
        _chain_config(**overrides),
        streamed_wanted=lambda: True,
        slab_rows_from_env=lambda: (2048, 512),
    )


def test_the_chain_config_carries_the_cutoff_to_the_chain_open(clean_env, expect_error) -> None:
    """``Qwen38ChainConfig.stream_min_rows`` (the server's ``--stream-min-rows``, the vLLM adapter's environment)
    reaches ``construct_chain``; ``None`` leaves the environment / default to the attach.  Bad values are refused by
    ``chain_plan`` before any device."""

    plan = _plan()
    assert plan.construct_kwargs()["stream_min_rows"] is None and plan.stream_min_rows is None
    assert plan.summary()["stream_min_rows"] is None
    plan = _plan(stream_min_rows=512)
    assert plan.construct_kwargs()["stream_min_rows"] == 512
    assert (plan.summary()["stream_min_rows"], plan.summary()["stream_min_rows_source"]) == (512, "config")
    clean_env.setenv(ENV, "768")
    plan = _plan()
    assert plan.construct_kwargs()["stream_min_rows"] is None  # the attach reads it (source: env)
    assert (plan.summary()["stream_min_rows"], plan.summary()["stream_min_rows_source"]) == (
        768,
        "env QWEN38_STREAM_MIN_ROWS",
    )
    assert _plan(stream_min_rows=0).summary()["stream_min_rows"] == 0  # the config beats the environment
    clean_env.setenv(ENV, "soon")
    with expect_error(chain_build.Qwen38ChainConfigError, match="QWEN38_STREAM_MIN_ROWS"):
        _plan()
    clean_env.delenv(ENV)
    with expect_error(chain_build.Qwen38ChainConfigError, match="stream_min_rows must be an integer >= 0"):
        _plan(stream_min_rows=-1)


def test_the_vllm_settings_read_the_cutoff_from_the_environment(tmp_path, expect_error) -> None:
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter

    hf_config = SimpleNamespace(_name_or_path=str(tmp_path))
    settings = vllm_adapter.Qwen38VLLMSettings.from_env(hf_config, 1000, environ={})
    assert settings.stream_min_rows is None
    assert settings.chain_config(command_queues=2).stream_min_rows is None
    environ = {vllm_adapter.STREAM_MIN_ROWS_VARIABLE: "640"}
    settings = vllm_adapter.Qwen38VLLMSettings.from_env(hf_config, 1000, environ=environ)
    assert settings.stream_min_rows == 640
    assert settings.chain_config(command_queues=2).stream_min_rows == 640
    with expect_error(vllm_adapter.Qwen38VLLMError, match="QWEN38_STREAM_MIN_ROWS must be an integer >= 0"):
        vllm_adapter.Qwen38VLLMSettings.from_env(hf_config, 1000, environ={vllm_adapter.STREAM_MIN_ROWS_VARIABLE: "-2"})
