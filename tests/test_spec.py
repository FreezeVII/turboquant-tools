"""Checks that SPEC.md is complete enough to build on, and matches the code."""

import math
import random
import re
import struct
import tracemalloc
import zlib
from pathlib import Path

import numpy as np
import pytest

from turboquant_tools import compress, decompress

ROOT = Path(__file__).parent.parent
SPEC = (ROOT / "SPEC.md").read_text(encoding="utf-8")


# ── A second decoder, written from SPEC.md alone, without numpy ────────────


def spec_levels(bits):
    row = re.search(rf"^\| {bits} \| (0\.[\d., ]+) \|$", SPEC, re.M).group(1)
    half = [float(x) for x in row.split(",")]
    return [-x for x in reversed(half)] + half


def mt19937(seed):
    """Endless 32-bit outputs of MT19937 seeded with init_genrand(seed)."""
    state = [seed]
    for i in range(1, 624):
        state.append((1812433253 * (state[-1] ^ (state[-1] >> 30)) + i) & 0xFFFFFFFF)
    generator = random.Random()
    generator.setstate((3, (*state, 624), None))
    while True:
        yield generator.getrandbits(32)


def spec_decode(data):
    magic, bits, flags, reserved, seed, d, n, crc, padding = struct.unpack("<4sBBHIIQII", data[:32])
    assert (magic, flags, reserved, padding) == (b"TQT3", 0, 0, 0)
    assert zlib.crc32(data[:24] + data[32:]) == crc
    lengths = struct.unpack(f"<{n}f", data[32 : 32 + 4 * n])
    levels = spec_levels(bits)
    outputs = mt19937(seed)
    signs = [[-1 if next(outputs) & 1 else 1 for _ in range(d)] for _ in range(4)]
    m = 1 << (d.bit_length() - 1)
    row_size = math.ceil(d * bits / 8)

    vectors = []
    for row in range(n):
        start = 32 + 4 * n + row * row_size
        stream = "".join(f"{byte:08b}" for byte in data[start : start + row_size])
        x = [levels[int(stream[i * bits : (i + 1) * bits], 2)] for i in range(d)]
        size = math.sqrt(sum(v * v for v in x))
        x = [v / size for v in x]
        for r in (3, 2, 1, 0):
            first = 0 if r % 2 == 0 else d - m
            window = x[first : first + m]
            x[first : first + m] = [
                sum(-w if (i & j).bit_count() % 2 else w for j, w in enumerate(window)) / math.sqrt(m)
                for i in range(m)
            ]
            x = [v * s for v, s in zip(x, signs[r])]
        vectors.append([v * lengths[row] for v in x])
    return vectors


@pytest.mark.parametrize("bits, dim, seed", [(2, 5, 0), (3, 12, 42), (3, 16, 1), (4, 31, 2**32 - 1)])
def test_decoder_written_from_the_spec_agrees(bits, dim, seed):
    vectors = np.random.default_rng(0).normal(size=(3, dim)).astype(np.float32)
    packed = compress(vectors, bits=bits, seed=seed)
    np.testing.assert_allclose(spec_decode(packed.data), decompress(packed), atol=1e-5)


# ── Requirements and the tests that prove them ─────────────────────────────


def test_every_requirement_is_traced_to_a_real_test():
    requirements = re.findall(r"^- \*\*([A-Z]\d+)\*\*", SPEC, re.M)
    assert len(requirements) == len(set(requirements)) > 0
    traced = dict(re.findall(r"^\| ([A-Z]\d+) \| (.+) \|$", SPEC, re.M))
    assert sorted(traced) == sorted(requirements)

    sources = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").glob("test_*.py"))
    for requirement, proof in traced.items():
        names = re.findall(r"`([^`]+)`", proof)
        assert names, requirement
        for name in names:
            assert f"def {name}(" in sources or (ROOT / name).exists(), (requirement, name)


def test_working_memory_is_bounded():
    vectors = np.random.default_rng(0).normal(size=(20_000, 768)).astype(np.float32)
    tracemalloc.start()
    try:
        packed = compress(vectors, bits=4)
        assert tracemalloc.get_traced_memory()[1] < 4 * packed.nbytes + 256e6
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        restored = decompress(packed)
        assert tracemalloc.get_traced_memory()[1] - before < restored.nbytes + 256e6
    finally:
        tracemalloc.stop()
