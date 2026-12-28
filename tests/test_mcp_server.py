"""Tests that call the MCP tools through a real MCP client."""

import asyncio

import numpy as np
import pytest

fastmcp = pytest.importorskip("fastmcp")

from turboquant_tools.mcp_server import build_server


def call(tool, **arguments):
    async def go():
        async with fastmcp.Client(build_server()) as client:
            return (await client.call_tool(tool, arguments)).data

    return asyncio.run(go())


def test_registered_tools():
    async def go():
        async with fastmcp.Client(build_server()) as client:
            return {tool.name for tool in await client.list_tools()}

    assert asyncio.run(go()) == {
        "compress_embeddings", "decompress_embeddings", "estimate_savings", "embed_and_compress",
    }


def test_roundtrip():
    vectors = np.random.default_rng(0).normal(size=(5, 64))
    packed = call("compress_embeddings", vectors=vectors.tolist(), bits=4)
    assert packed["shape"] == [5, 64]
    restored = np.array(call("decompress_embeddings", compressed_b64=packed["compressed"]))
    assert np.corrcoef(vectors.ravel(), restored.ravel())[0, 1] > 0.99


def test_estimate():
    result = call("estimate_savings", n_vectors=100_000, dim=384, bits=3)
    assert result == {
        "original_mb": 153.6, "compressed_mb": 14.8, "ratio": 10.38, "saved_percent": 90.4,
    }


def test_embed_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "error" in call("embed_and_compress", texts=["hello"])


def test_invalid_input_is_a_tool_error():
    with pytest.raises(fastmcp.exceptions.ToolError, match="NaN|bits"):
        call("compress_embeddings", vectors=[[1.0, 2.0]], bits=7)
    with pytest.raises(fastmcp.exceptions.ToolError, match="not a .tq"):
        call("decompress_embeddings", compressed_b64="aGVsbG8=")
