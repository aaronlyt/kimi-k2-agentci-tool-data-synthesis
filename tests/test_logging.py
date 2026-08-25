"""Unified logging: the ``--log-level`` knob, method logger visibility, and
the AgentInstruct progress rebasing onto stdlib logging."""

import logging

from toolsynth.cli import _run_parser, configure_logging, default_log_level
from toolsynth.methods.agent_instruct import progress
from toolsynth.methods.acebench.pipeline import ACEBenchPipeline


def test_default_log_level_env_fallback(monkeypatch):
    monkeypatch.delenv("TOOLSYNTH_LOG_LEVEL", raising=False)
    assert default_log_level() == "INFO"
    for raw, expected in [
        ("debug", "DEBUG"),
        ("Warning", "WARNING"),
        ("ERROR", "ERROR"),
    ]:
        monkeypatch.setenv("TOOLSYNTH_LOG_LEVEL", raw)
        assert default_log_level() == expected
    # Out-of-range values fall back to INFO rather than guessing.
    monkeypatch.setenv("TOOLSYNTH_LOG_LEVEL", "LOUD")
    assert default_log_level() == "INFO"


def test_configure_logging_sets_root_level(caplog):
    configure_logging("DEBUG")
    try:
        assert logging.getLogger().level == logging.DEBUG
        # A method module logger (the ported ToolACE progress calls ride the
        # same mechanism) becomes visible through the root wiring.
        toolace_logger = logging.getLogger("toolsynth.methods.toolace.pipeline")
        with caplog.at_level(logging.DEBUG):
            toolace_logger.info("hello from toolace")
        assert "hello from toolace" in caplog.text
    finally:
        configure_logging("INFO")


def test_run_parser_accepts_log_level_and_method_flags():
    # The per-method parser must consume only the flags AFTER the method key
    # (regression: it used to reparse the method positional and reject it).
    args = _run_parser(ACEBenchPipeline).parse_args(
        ["--mode", "construct", "--log-level", "DEBUG"]
    )
    assert args.log_level == "DEBUG"
    assert args.mode == "construct"
    # Default comes from the env knob.
    args = _run_parser(ACEBenchPipeline).parse_args(["--mode", "grade"])
    assert args.log_level == default_log_level()


def test_progress_log_debug_by_default(monkeypatch, caplog):
    monkeypatch.delenv("AGENTINSTRUCT_VERBOSE", raising=False)
    with caplog.at_level(logging.DEBUG, logger=progress.__name__):
        progress.log("per-seed line")
    (record,) = caplog.records
    assert record.levelno == logging.DEBUG
    assert "per-seed line" in record.getMessage()


def test_progress_log_promoted_to_info_when_verbose(monkeypatch, caplog):
    monkeypatch.setenv("AGENTINSTRUCT_VERBOSE", "1")
    with caplog.at_level(logging.DEBUG, logger=progress.__name__):
        progress.log("verbose line")
    (record,) = caplog.records
    assert record.levelno == logging.INFO
