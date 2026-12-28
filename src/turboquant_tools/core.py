"""
Compression engine: seeded orthogonal rotation + packed scalar quantization.

This is the first (MSE) stage of TurboQuant, in plain numpy:

1. Store each vector's length (norm) as a float32.
2. Rotate the vector with a fixed, seeded orthogonal transform, so that its
   coordinates look normally distributed whatever the embedding model was.
3. Round every coordinate to one of 2**bits levels (the Lloyd-Max levels for a
   normal distribution) and pack the level numbers with no wasted bits.

Nothing is learned from the data, so vectors can be compressed independently.
The byte layout and the exact transform are specified in SPEC.md.
"""

from __future__ import annotations

import math
import struct
import warnings
import zlib
from dataclasses import dataclass

import numpy as np

SUPPORTED_BITS = (2, 3, 4)

MAGIC = b"TQT3"
_LEGACY_MAGIC = b"TQT2"
# magic, bits, flags, reserved, seed, dim, n_vectors, checksum, padding
_HEADER = struct.Struct("<4sBBHIIQII")
_CHECKSUM_OFFSET = 24
HEADER_SIZE = _HEADER.size

_ROTATION_ROUNDS = 4
_CHUNK_VALUES = 1 << 22  # values processed at once; bounds working memory

# Positive half of the Lloyd-Max levels for N(0, 1); the other half mirrors it.
_HALF_LEVELS = {
    2: (0.45278003, 1.51041761),
    3: (0.24509418, 0.75600528, 1.34390928, 2.15194570),
    4: (
        0.12839503, 0.38804830, 0.65675912, 0.94234046,
        1.25623120, 1.61804639, 2.06901723, 2.73258957,
    ),
}


@dataclass
class MemoryBytes:
    """Size of the compressed data next to the same vectors as float32."""

    original: int
    compressed: int
    ratio: float

    @property
    def saved_bytes(self) -> int:
        return self.original - self.compressed

    @property
    def saved_percent(self) -> float:
        if self.original == 0:
            return 0.0
        return (1 - self.compressed / self.original) * 100

    def __str__(self) -> str:
        return (
            f"Original: {self.original / 1e6:.2f} MB → "
            f"Compressed: {self.compressed / 1e6:.2f} MB "
            f"({self.ratio:.2f}x, save {self.saved_percent:.0f}%)"
        )


@dataclass
class CompressedVectors:
    """Compressed vectors. `data` is exactly the content of a .tq file."""

    data: bytes
    shape: tuple[int, int]
    bits: int

    @classmethod
    def from_bytes(cls, data: bytes) -> CompressedVectors:
        """Check .tq content and wrap it. Raises ValueError if it is not valid."""
        bits, _, dim, n = _parse_header(data)
        return cls(data=data, shape=(n, dim), bits=bits)

    @property
    def nbytes(self) -> int:
        return len(self.data)

    @property
    def n_vectors(self) -> int:
        return self.shape[0]

    @property
    def dim(self) -> int:
        return self.shape[1]

    @property
    def memory(self) -> MemoryBytes:
        return _memory(self.n_vectors, self.dim, self.nbytes)


def _memory(n: int, dim: int, compressed: int) -> MemoryBytes:
    original = n * dim * 4
    return MemoryBytes(original, compressed, original / compressed)


def _check_bits(bits: int) -> None:
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS}, got {bits!r}")


def _row_bytes(dim: int, bits: int) -> int:
    return (dim * bits + 7) // 8


def _file_size(n: int, dim: int, bits: int) -> int:
    return HEADER_SIZE + n * (4 + _row_bytes(dim, bits))


def _checksum(header: bytes, payload) -> int:
    """CRC-32 of the header fields before the checksum, then the payload."""
    return zlib.crc32(payload, zlib.crc32(header[:_CHECKSUM_OFFSET]))


def _levels(bits: int) -> np.ndarray:
    half = np.array(_HALF_LEVELS[bits], dtype=np.float32)
    return np.concatenate([-half[::-1], half])


# ── Rotation ───────────────────────────────────────────────────────────────


def _hadamard(x: np.ndarray) -> None:
    """Orthonormal Walsh-Hadamard transform of each row, in place."""
    n, size = x.shape
    h = 1
    while h < size:
        blocks = x.reshape(n, -1, 2, h)
        upper = blocks[:, :, 0].copy()
        blocks[:, :, 0] += blocks[:, :, 1]
        np.subtract(upper, blocks[:, :, 1], out=blocks[:, :, 1])
        h *= 2
    x *= 1 / math.sqrt(size)


def _signs(dim: int, seed: int) -> np.ndarray:
    # RandomState's stream is frozen by numpy, so files stay readable.
    bits = np.random.RandomState(seed).randint(0, 2, (_ROTATION_ROUNDS, dim), dtype=np.int64)
    return (1 - 2 * bits).astype(np.float32)


def _windows(dim: int) -> list[slice]:
    """Power-of-two window of each round: first the head, then the tail, ..."""
    size = 1 << (dim.bit_length() - 1)
    return [slice(0, size) if r % 2 == 0 else slice(dim - size, dim) for r in range(_ROTATION_ROUNDS)]


def _rotate(x: np.ndarray, signs: np.ndarray) -> None:
    for sign, window in zip(signs, _windows(x.shape[1])):
        x *= sign
        part = x[:, window].copy()
        _hadamard(part)
        x[:, window] = part


def _unrotate(x: np.ndarray, signs: np.ndarray) -> None:
    for sign, window in reversed(list(zip(signs, _windows(x.shape[1])))):
        part = x[:, window].copy()
        _hadamard(part)
        x[:, window] = part
        x *= sign


# ── Bit packing ────────────────────────────────────────────────────────────


def _pack(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack (n, dim) codes, most significant bit first, each row byte-aligned."""
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint8)
    planes = (codes[:, :, None] >> shifts) & 1
    return np.packbits(planes.reshape(len(codes), -1), axis=1)


def _unpack(packed: np.ndarray, dim: int, bits: int) -> np.ndarray:
    planes = np.unpackbits(packed, axis=1, count=dim * bits).reshape(len(packed), dim, bits)
    codes = np.zeros((len(packed), dim), dtype=np.uint8)
    for b in range(bits):
        codes = (codes << 1) | planes[:, :, b]
    return codes


# ── Public API ─────────────────────────────────────────────────────────────


def compress(
    vectors: np.ndarray,
    bits: int = 3,
    use_qjl: bool | None = None,
    seed: int = 42,
) -> CompressedVectors:
    """
    Compress embedding vectors.

    Args:
        vectors: Real numbers, shape (n_vectors, dim). Treated as float32.
        bits: Bits per dimension: 2, 3 or 4.
        use_qjl: Deprecated and ignored. There is no QJL stage.
        seed: Seed of the rotation (0 to 2**32 - 1). Stored in the output.

    Raises:
        ValueError: for a wrong shape, no vectors, NaN or infinite values, or
            an unsupported `bits` or `seed`.
    """
    _check_bits(bits)
    if not 0 <= seed < 2**32:
        raise ValueError(f"seed must be between 0 and 2**32 - 1, got {seed}")
    if use_qjl is not None:
        warnings.warn("use_qjl is ignored and will be removed", DeprecationWarning, stacklevel=2)

    vectors = np.asarray(vectors)
    if vectors.ndim != 2:
        raise ValueError(f"expected a 2D array, got {vectors.ndim}D")
    if vectors.dtype.kind not in "fiu":
        raise ValueError(f"expected real numbers, got dtype {vectors.dtype}")
    n, dim = vectors.shape
    if n == 0 or dim == 0:
        raise ValueError(f"nothing to compress: shape is {vectors.shape}")

    signs = _signs(dim, seed)
    levels = _levels(bits)
    boundaries = (levels[1:] + levels[:-1]) / 2
    norms = np.empty(n, dtype="<f4")
    packed = np.empty((n, _row_bytes(dim, bits)), dtype=np.uint8)

    step = max(1, _CHUNK_VALUES // dim)
    for start in range(0, n, step):
        rows = slice(start, start + step)
        with np.errstate(over="ignore"):
            x = np.array(vectors[rows], dtype=np.float32, order="C")
            # float64, so that squaring cannot overflow
            length = np.sqrt(np.einsum("ij,ij->i", x, x, dtype=np.float64))
            norms[rows] = length
        if not np.isfinite(norms[rows]).all():
            raise ValueError("vectors contain NaN, infinite or too large values")
        length[length == 0] = 1
        x = (x / length[:, None]).astype(np.float32)
        _rotate(x, signs)
        x *= math.sqrt(dim)
        packed[rows] = _pack(np.searchsorted(boundaries, x).astype(np.uint8), bits)

    payload = norms.tobytes() + packed.tobytes()
    fields = (MAGIC, bits, 0, 0, seed, dim, n)
    checksum = _checksum(_HEADER.pack(*fields, 0, 0), payload)
    header = _HEADER.pack(*fields, checksum, 0)
    return CompressedVectors(data=header + payload, shape=(n, dim), bits=bits)


def _parse_header(data: bytes) -> tuple[int, int, int, int]:
    """Validate .tq content; return (bits, seed, dim, n_vectors)."""
    if data[:4] == _LEGACY_MAGIC:
        raise ValueError(
            "this .tq file was written by turboquant-tools 0.1.2 or older and can't be read; "
            "compress the original vectors again"
        )
    if data[:4] != MAGIC:
        raise ValueError("not a .tq file")
    if len(data) < HEADER_SIZE:
        raise ValueError(".tq file is truncated")
    _, bits, flags, reserved, seed, dim, n, checksum, padding = _HEADER.unpack_from(data)
    if bits not in SUPPORTED_BITS or flags or reserved or padding or dim == 0 or n == 0:
        raise ValueError(".tq file has an unsupported header")
    if len(data) != _file_size(n, dim, bits):
        raise ValueError(".tq file is truncated or has extra data")
    if _checksum(data, memoryview(data)[HEADER_SIZE:]) != checksum:
        raise ValueError(".tq file is corrupted (checksum mismatch)")
    return bits, seed, dim, n


def decompress(compressed: CompressedVectors) -> np.ndarray:
    """
    Restore approximate vectors as a float32 array of shape (n_vectors, dim).

    Each restored vector has the length of the original. Its direction is
    approximate. Raises ValueError if the data is not valid.
    """
    data = compressed.data
    bits, seed, dim, n = _parse_header(data)
    norms = np.frombuffer(data, dtype="<f4", count=n, offset=HEADER_SIZE)
    packed = np.frombuffer(data, dtype=np.uint8, offset=HEADER_SIZE + 4 * n).reshape(n, -1)

    signs = _signs(dim, seed)
    levels = _levels(bits)
    out = np.empty((n, dim), dtype=np.float32)
    step = max(1, _CHUNK_VALUES // dim)
    for start in range(0, n, step):
        rows = slice(start, start + step)
        x = levels[_unpack(packed[rows], dim, bits)]
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        _unrotate(x, signs)
        out[rows] = x * norms[rows, None]
    return out


def estimate_savings(n_vectors: int, dim: int, bits: int = 3) -> MemoryBytes:
    """Exact size `compress` would produce, without compressing anything."""
    _check_bits(bits)
    if n_vectors < 1 or dim < 1:
        raise ValueError("n_vectors and dim must be at least 1")
    return _memory(n_vectors, dim, _file_size(n_vectors, dim, bits))
