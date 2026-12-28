"""
CLI for turboquant-tools.

Usage:
    turboquant compress <input.npy> [--bits 3] [--output <file.tq>]
    turboquant decompress <file.tq> [--output <restored.npy>]
    turboquant estimate <input.npy> [--bits 3]
    turboquant mcp-server
"""

from __future__ import annotations

import sys
from pathlib import Path

import click
import numpy as np

from turboquant_tools import compress, decompress, estimate_savings
from turboquant_tools.core import SUPPORTED_BITS, CompressedVectors

BITS = click.Choice([str(b) for b in SUPPORTED_BITS])


def _load_npy(path, mmap_mode=None):
    try:
        array = np.load(path, mmap_mode=mmap_mode)
    except (ValueError, EOFError, OSError) as e:
        raise click.ClickException(f"{path} is not a readable .npy file: {e}")
    if not isinstance(array, np.ndarray):
        raise click.ClickException(f"{path} is not a .npy file")
    if array.ndim != 2:
        raise click.ClickException(f"expected 2D array, got {array.ndim}D")
    return array


def _write(path, save):
    try:
        with open(path, "wb") as f:
            save(f)
    except OSError as e:
        raise click.ClickException(f"can't write {path}: {e.strerror}")


@click.group()
def main():
    """TurboQuant Tools — compress AI embeddings about 8-16x."""
    pass


@main.command("compress")
@click.argument("input", type=click.Path(exists=True, dir_okay=False))
@click.option("--bits", "-b", default="3", type=BITS, help="Bits per dimension (default: 3)")
@click.option("--output", "-o", default=None, help="Output .tq file path")
@click.option("--no-qjl", is_flag=True, default=False, hidden=True, help="Ignored; kept for old scripts")
def compress_cmd(input, bits, output, no_qjl):
    """Compress .npy embedding vectors to a .tq file."""
    bits = int(bits)
    vectors = _load_npy(input, mmap_mode="r")
    n, d = vectors.shape
    click.echo(f"Compressing {n} × {d} vectors at {bits} bits...", err=True)
    try:
        compressed = compress(vectors, bits=bits)
    except ValueError as e:
        raise click.ClickException(str(e))

    if output is None:
        stem = Path(input).stem
        output = f"{stem}_tq{bits}.tq"

    _write(output, lambda f: f.write(compressed.data))

    ratio = compressed.memory.ratio
    click.echo(
        f"Compressed: {compressed.nbytes / 1e6:.2f} MB "
        f"({ratio:.1f}x compression, saved {compressed.memory.saved_percent:.0f}%)"
    )
    click.echo(f"Saved to: {output}")


@main.command("decompress")
@click.argument("input", type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", default=None, help="Output .npy file path")
def decompress_cmd(input, output):
    """Restore approximate vectors from a .tq file to .npy."""
    try:
        compressed = CompressedVectors.from_bytes(Path(input).read_bytes())
    except ValueError as e:
        raise click.ClickException(f"{input}: {e}")
    n, d = compressed.shape
    click.echo(f"Decompressing {n} × {d} vectors, {compressed.bits}-bit...", err=True)
    restored = decompress(compressed)

    if output is None:
        stem = Path(input).stem
        output = f"{stem}_restored.npy"

    _write(output, lambda f: np.save(f, restored))
    click.echo(f"Restored: {restored.shape} ({restored.nbytes / 1e6:.2f} MB)")
    click.echo(f"Saved to: {output}")


@main.command("estimate")
@click.argument("input", type=click.Path(exists=True, dir_okay=False))
@click.option("--bits", "-b", default="3", type=BITS, help="Bits per dimension (default: 3)")
def estimate_cmd(input, bits):
    """Show the exact compressed size without compressing."""
    n, d = _load_npy(input, mmap_mode="r").shape
    try:
        est = estimate_savings(n, d, bits=int(bits))
    except ValueError as e:
        raise click.ClickException(str(e))
    click.echo(str(est))


@main.command("mcp-server")
def mcp_server():
    """Start MCP server for AI agent integration."""
    try:
        from turboquant_tools.mcp_server import run_server
        run_server()
    except ImportError:
        click.echo(
            "MCP server requires: pip install turboquant-tools[mcp]",
            err=True,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
