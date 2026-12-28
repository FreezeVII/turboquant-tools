"""Tests for the compression engine. Quality limits come from SPEC.md."""

import hashlib
import struct

import numpy as np
import pytest

from turboquant_tools import CompressedVectors, compress, decompress, estimate_savings
from turboquant_tools import core

DIMS = [64, 100, 384, 768, 1000, 1536]
MIN_MEAN_COSINE = {2: 0.93, 3: 0.98, 4: 0.994}


def gaussian(n, dim, seed=0):
    return np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)


def cosine(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_roundtrip_quality(dim, bits):
    vectors = gaussian(500, dim)
    restored = decompress(compress(vectors, bits=bits))
    assert restored.shape == vectors.shape
    assert restored.dtype == np.float32
    assert cosine(vectors, restored).mean() >= MIN_MEAN_COSINE[bits]


def test_quality_does_not_depend_on_the_data_distribution():
    """Off-centre data with a few dominant dimensions, as real models produce."""
    vectors = gaussian(500, 768) * 0.1 + 1
    vectors[:, :3] *= 20
    assert cosine(vectors, decompress(compress(vectors, bits=3))).mean() >= 0.98


@pytest.mark.parametrize("dim", [1, 2, 3, 5, 8])
def test_tiny_dimensions_keep_shape_and_length(dim):
    vectors = gaussian(20, dim)
    restored = decompress(compress(vectors))
    np.testing.assert_allclose(
        np.linalg.norm(restored, axis=1), np.linalg.norm(vectors, axis=1), rtol=1e-5
    )


def test_keeps_vector_lengths():
    vectors = gaussian(100, 384) * np.logspace(-6, 6, 100, dtype=np.float32)[:, None]
    restored = decompress(compress(vectors, bits=2))
    np.testing.assert_allclose(
        np.linalg.norm(restored, axis=1), np.linalg.norm(vectors, axis=1), rtol=1e-5
    )


def test_search_finds_the_same_neighbours():
    rng = np.random.default_rng(0)
    corpus = gaussian(2000, 384)
    queries = corpus[:100] + rng.normal(size=(100, 384)).astype(np.float32)
    restored = decompress(compress(corpus, bits=3))
    assert ((queries @ restored.T).argmax(1) == np.arange(100)).all()


def test_zero_vectors_stay_zero():
    vectors = gaussian(3, 128)
    vectors[1] = 0
    restored = decompress(compress(vectors))
    assert not restored[1].any()
    assert np.isfinite(restored).all()


@pytest.mark.parametrize("dim", [1, 2, 3, 100, 384, 1023])
def test_rotation_is_orthogonal(dim):
    x = np.eye(dim, dtype=np.float32)
    signs = core._signs(dim, 7)
    core._rotate(x, signs)
    np.testing.assert_allclose(x @ x.T, np.eye(dim), atol=1e-5)
    core._unrotate(x, signs)
    np.testing.assert_allclose(x, np.eye(dim), atol=1e-5)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_packing_is_lossless(bits):
    codes = np.random.default_rng(0).integers(0, 2**bits, (50, 101), dtype=np.uint8)
    packed = core._pack(codes, bits)
    assert packed.shape == (50, (101 * bits + 7) // 8)
    np.testing.assert_array_equal(core._unpack(packed, 101, bits), codes)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_estimate_is_exact(dim, bits):
    compressed = compress(gaussian(50, dim), bits=bits)
    assert estimate_savings(50, dim, bits=bits) == compressed.memory
    assert compressed.nbytes == 32 + 50 * (4 + (dim * bits + 7) // 8)


def test_advertised_ratios():
    ratios = [round(estimate_savings(100_000, 768, bits=b).ratio, 1) for b in (2, 3, 4)]
    assert ratios == [15.7, 10.5, 7.9]


def test_ratio_counts_float64_input_as_float32():
    vectors = gaussian(50, 384)
    assert compress(vectors.astype(np.float64)).memory == compress(vectors).memory


def test_input_is_not_modified():
    vectors = gaussian(10, 100)
    before = vectors.copy()
    compress(vectors)
    np.testing.assert_array_equal(vectors, before)


def test_chunking_does_not_change_the_result(monkeypatch):
    vectors = gaussian(50, 100)
    whole = compress(vectors)
    monkeypatch.setattr(core, "_CHUNK_VALUES", 700)
    assert compress(vectors).data == whole.data
    chunked = decompress(whole)
    monkeypatch.undo()
    np.testing.assert_array_equal(chunked, decompress(whole))


def test_file_format_is_stable():
    """If this fails, existing .tq files can no longer be read: bump the format."""
    vectors = np.arange(1, 25, dtype=np.float32).reshape(2, 12) % 7 - 3
    data = compress(vectors, bits=3, seed=42).data
    assert data[:4] == b"TQT3"
    assert struct.unpack_from("<BBHIIQ", data, 4) == (3, 0, 0, 42, 12, 2)
    assert hashlib.sha256(data).hexdigest() == (
        "6c24a571716f1f6e3f50b662c138ac64479aaeecf42bce22816d760c62f5fcad"
    )


def test_from_bytes_restores_everything():
    original = compress(gaussian(10, 100), bits=4, seed=9)
    loaded = CompressedVectors.from_bytes(original.data)
    assert loaded == original


@pytest.mark.parametrize(
    "vectors, message",
    [
        (np.zeros((0, 128)), "nothing to compress"),
        (np.zeros((3, 0)), "nothing to compress"),
        (np.zeros(128), "2D"),
        (np.full((2, 8), np.nan), "NaN"),
        (np.full((2, 8), np.inf), "infinite"),
        (np.full((2, 8), 1e300), "too large"),
        (np.zeros((2, 8), dtype=complex), "real numbers"),
        (np.array([["a", "b"]]), "real numbers"),
    ],
)
def test_rejects_bad_vectors(vectors, message):
    with pytest.raises(ValueError, match=message):
        compress(vectors)


def test_rejects_bad_options():
    vectors = gaussian(2, 8)
    for bits in (0, 1, 5, 8):
        with pytest.raises(ValueError, match="bits"):
            compress(vectors, bits=bits)
        with pytest.raises(ValueError, match="bits"):
            estimate_savings(2, 8, bits=bits)
    with pytest.raises(ValueError, match="seed"):
        compress(vectors, seed=-1)


def test_use_qjl_is_deprecated():
    vectors = gaussian(2, 8)
    with pytest.warns(DeprecationWarning):
        assert compress(vectors, use_qjl=True).data == compress(vectors).data


def test_rejects_damaged_files():
    data = compress(gaussian(5, 64)).data
    flipped = data[:-1] + bytes([data[-1] ^ 1])
    for bad, message in [
        (b"", "not a .tq"),
        (b"hello world", "not a .tq"),
        (b"TQT2" + data[4:], "0.1.2 or older"),
        (data[:20], "truncated"),
        (data[:-1], "truncated"),
        (data + b"x", "extra"),
        (flipped, "checksum"),
        (data[:4] + b"\x07" + data[5:], "unsupported header"),
    ]:
        with pytest.raises(ValueError, match=message):
            CompressedVectors.from_bytes(bad)
        with pytest.raises(ValueError, match=message):
            decompress(CompressedVectors(data=bad, shape=(5, 64), bits=3))


def test_version_matches_the_package():
    from importlib.metadata import version

    import turboquant_tools

    assert turboquant_tools.__version__ == version("turboquant-tools")


def test_any_changed_byte_is_detected():
    data = compress(gaussian(2, 63)).data
    for i in range(len(data)):
        for flip in (1, 128):
            changed = data[:i] + bytes([data[i] ^ flip]) + data[i + 1 :]
            with pytest.raises(ValueError):
                CompressedVectors.from_bytes(changed)
