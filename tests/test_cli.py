"""Tests for the command line, using the same commands as the README."""

import numpy as np
import pytest
from click.testing import CliRunner

from turboquant_tools.cli import main


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    vectors = np.random.default_rng(0).normal(size=(50, 384)).astype(np.float32)
    np.save("embeddings.npy", vectors)
    return lambda *args: CliRunner().invoke(main, args)


def test_compress_then_decompress(run):
    result = run("compress", "embeddings.npy", "--bits", "4", "--output", "out.tq")
    assert result.exit_code == 0, result.output
    result = run("decompress", "out.tq", "--output", "restored.npy")
    assert result.exit_code == 0, result.output
    a, b = np.load("embeddings.npy"), np.load("restored.npy")
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.99


def test_default_file_names(run, tmp_path):
    assert run("compress", "embeddings.npy").exit_code == 0
    assert run("decompress", "embeddings_tq3.tq").exit_code == 0
    assert (tmp_path / "embeddings_tq3_restored.npy").exists()


def test_estimate(run):
    result = run("estimate", "embeddings.npy")
    assert result.exit_code == 0
    assert "10.33x" in result.output


@pytest.mark.parametrize("command", ["compress", "decompress", "estimate"])
def test_bad_file_gives_a_short_error(run, tmp_path, command):
    (tmp_path / "bad").write_bytes(b"not a real file")
    result = run(command, "bad")
    assert result.exit_code == 1
    assert result.output.startswith("Error: ")


def test_output_goes_exactly_where_asked(run, tmp_path):
    assert run("compress", "embeddings.npy", "--output", "a").exit_code == 0
    assert run("decompress", "a", "--output", "b").exit_code == 0
    assert (tmp_path / "b").exists()
    for args in (("compress", "embeddings.npy"), ("decompress", "a")):
        result = run(*args, "--output", "missing/folder/x")
        assert result.exit_code == 1
        assert "Error: can't write" in result.output


def test_pickled_input_is_refused(run):
    np.save("pickled.npy", np.array([[object()]], dtype=object))
    for command in ("compress", "estimate"):
        result = run(command, "pickled.npy")
        assert result.exit_code == 1
        assert result.output.startswith("Error: ")


def test_unsupported_bits(run):
    assert run("compress", "embeddings.npy", "--bits", "8").exit_code == 2


def test_mcp_server_command_exists(run):
    assert run("mcp-server", "--help").exit_code == 0
