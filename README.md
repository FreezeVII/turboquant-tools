# 🧊 TurboQuant Tools

> **Make embedding files 8–16× smaller, and know what it costs in search quality.**

A small Python library, command line tool and [MCP](https://modelcontextprotocol.io) server that compresses embedding vectors to 2, 3 or 4 bits per dimension. It needs only numpy and click: no GPU, no training step, no model download.

[![PyPI](https://img.shields.io/pypi/v/turboquant-tools)](https://pypi.org/project/turboquant-tools/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org)
[![License](https://img.shields.io/github/license/FreezeVII/turboquant-tools)](LICENSE)
[![Tests](https://github.com/FreezeVII/turboquant-tools/actions/workflows/python-tests.yml/badge.svg)](https://github.com/FreezeVII/turboquant-tools/actions)

**Guides:** [What, why, how and use cases](USECASES.md) · [Specification and roadmap](SPEC.md)

> **Upgrading from 0.1.2 or older?** Those versions either failed after a normal install or damaged the vectors. Their `.tq` files can't be read by 0.1.3, so compress the original vectors again.

## Quick start

```bash
pip install turboquant-tools

turboquant estimate embeddings.npy                                  # exact size, nothing written
turboquant compress embeddings.npy --bits 3 --output compressed.tq
turboquant decompress compressed.tq --output restored.npy
```

The input is a `.npy` file holding a 2D array with one vector per row.

```python
import numpy as np
from turboquant_tools import compress, decompress, CompressedVectors

vectors = np.load("embeddings.npy")
packed = compress(vectors, bits=3)
print(packed.memory)                  # size before and after

with open("compressed.tq", "wb") as f:
    f.write(packed.data)

with open("compressed.tq", "rb") as f:
    restored = decompress(CompressedVectors.from_bytes(f.read()))
```

## What you gain and what you lose

Measured on 20,000 dictionary definitions and 1,000 query sentences embedded with all-MiniLM-L6-v2 (384 dimensions):

| Bits | Smaller by | Similarity to original (cosine) | True top 10 still in the top 10 | True top 10 still in the top 50 |
|---|---|---|---|---|
| 2 | 15.4× | 0.940 | 83.5% | 99.98% |
| **3** (default) | **10.4×** | **0.983** | **90.6%** | **100%** |
| 4 | 7.8× | 0.995 | 94.8% | 100% |

The last column matters if you keep the originals: fetch 50 candidates with the compressed vectors, then re-rank those 50 with the exact ones. Your model and data will give different numbers, so [measure on your own](USECASES.md#check-it-on-your-own-data). [This script](benchmarks/wordnet_minilm.py) reproduces the table.

Compression is lossy. Keep the originals if you need exact values.

## MCP server

```bash
pip install "turboquant-tools[mcp]"
turboquant mcp-server
```

It offers `compress_embeddings`, `decompress_embeddings`, `estimate_savings` and `embed_and_compress`. Vectors pass through the conversation, so it only suits small batches. File-based tools are [planned](SPEC.md#7-roadmap).

`embed_and_compress` sends your texts to OpenAI. Set `OPENAI_API_KEY` for the server rather than passing the key as an argument, which would put it in the conversation.

## How it works

1. Store each vector's length.
2. Rotate the vector with a fixed random rotation. This spreads the information evenly over all dimensions, whichever model made it.
3. Round each coordinate to one of 4, 8 or 16 levels, and pack the results with no wasted bits.

This is the first stage of [TurboQuant](https://arxiv.org/abs/2504.19874) (Google Research). The paper's second stage, a 1-bit correction called QJL, is not included; [the spec says why](SPEC.md#8-decisions). This project is not affiliated with Google.

## License

MIT
