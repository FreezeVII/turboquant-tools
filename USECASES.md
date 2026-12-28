# What, why, how and use cases

- [What it is](#what-it-is)
- [Why use it](#why-use-it)
- [How to use it](#how-to-use-it)
- [Use cases that work today](#use-cases-that-work-today)
- [Planned use cases](#planned-use-cases)
- [When to use something else](#when-to-use-something-else)

## What it is

Search, recommendation and RAG systems turn each text or image into an *embedding*: a list of a few hundred to a few thousand numbers. Those numbers are normally stored as 32-bit floats, which is far more precision than similarity search needs.

TurboQuant Tools stores each number in 2, 3 or 4 bits instead. You get a `.tq` file that is 8 to 16 times smaller, and you can turn it back into ordinary, slightly less precise vectors whenever you need them.

## Why use it

| Vectors | Dimensions | float32 | 4-bit | 3-bit | 2-bit |
|---|---|---|---|---|---|
| 100,000 | 384 | 154 MB | 20 MB | 15 MB | 10 MB |
| 1,000,000 | 768 | 3.1 GB | 388 MB | 292 MB | 196 MB |
| 10,000,000 | 1536 | 61 GB | 7.7 GB | 5.8 GB | 3.9 GB |

- **Smaller than the easy options.** Converting to float16 saves 2× and int8 saves 4×.
- **No training.** Methods such as product quantization first learn from a sample of your data. Here every vector is compressed on its own.
- **Few dependencies.** numpy and click are enough, so it runs wherever Python does.
- **A documented file.** The [format](SPEC.md#4-file-format) is short enough to read from another language, and a checksum catches damaged files.

**What it doesn't save today:** memory during search. `decompress` gives you full-size float32 vectors again, so the savings apply to files, downloads and backups. Searching the compressed form directly is [planned](#planned-use-cases).

## How to use it

### Choose the number of bits

| Choose | When |
|---|---|
| **4 bits** | You search the restored vectors directly and quality matters most. |
| **3 bits** | A good default. |
| **2 bits** | Size matters most, or you re-rank the results with exact vectors. |

### Check it on your own data

Quality depends on your model and content. This measures how many of the true top 10 results survive, using some of your vectors as queries:

```python
import numpy as np
from turboquant_tools import compress, decompress

vectors = np.load("embeddings.npy").astype(np.float32)
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
vectors = np.random.default_rng(0).permutation(vectors)[:21_000]
queries, corpus = vectors[:1_000], vectors[1_000:]

def top10(data):
    return np.argsort(-(queries @ data.T), axis=1)[:, :10]

truth = top10(corpus)
for bits in (2, 3, 4):
    packed = compress(corpus, bits=bits)
    found = top10(decompress(packed))
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(truth, found)])
    print(f"{bits} bits: {packed.memory.ratio:.1f}x smaller, {recall:.1%} of the top 10 kept")
```

You need more than 1,000 vectors, and preferably 10,000 or more.

## Use cases that work today

### Keep embeddings instead of paying for them twice

Embedding a large collection costs money and time, so it's worth keeping the result. At 3 bits, a million 768-dimension vectors take 292 MB instead of 3.1 GB.

```bash
turboquant compress articles.npy --bits 4 --output articles-2026-12.tq
```

Row order is preserved. Store your ids and texts in a separate file in the same order.

### Ship a searchable collection with an app

An offline help centre or a desktop app can include its embeddings in the download. 100,000 vectors with 384 dimensions take 15 MB instead of 154 MB. The app restores them at startup:

```python
from pathlib import Path
import numpy as np
from turboquant_tools import CompressedVectors, decompress

corpus = decompress(CompressedVectors.from_bytes(Path("help.tq").read_bytes()))
corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)

def search(query, k=10):          # query: one embedded question
    return np.argsort(-(corpus @ query))[:k]
```

The device still needs memory for the full-size vectors while it searches.

### Move embeddings between machines

Send a `.tq` file when a batch job on one machine feeds a service on another. The receiver restores the vectors and loads them into any vector database.

### Keep test data in git

A test set of 10,000 vectors with 384 dimensions takes 1.5 MB at 3 bits instead of 15 MB. The same file always restores to the same vectors, up to floating-point rounding, so allow a small tolerance when you compare.

### Compare embedding models

Trying several models on the same content multiplies the storage. Compressed copies let you keep every variant, and any dimension works. Use the same number of bits for all of them, so that the comparison is fair.

### Decide whether compression is safe for you

Before you turn on quantization in a vector database, use [the check above](#check-it-on-your-own-data) to see how sensitive your data is. The result is only a guide, because each database has its own method.

## Planned use cases

These don't work yet. The [roadmap](SPEC.md#7-roadmap) says what each must do before it ships.

- **One command that recommends a setting:** `turboquant evaluate embeddings.npy` would do the check above and suggest the smallest safe size.
- **Search in less memory:** query a `.tq` file directly, without restoring it first. This is what small servers and edge devices need.
- **Local search for AI agents:** MCP tools that take file paths, so an agent can search a collection without vectors filling up its conversation.

## When to use something else

| You need | Use |
|---|---|
| Fast search over compressed vectors now | [turbovec](https://github.com/RyanCodrai/turbovec), a TurboQuant search index |
| A database with filters, updates and compression | [Qdrant](https://qdrant.tech/articles/turboquant-quantization/), which has TurboQuant built in |
| Lower bills from a hosted vector database | That database's own quantization setting; it can't read `.tq` files |
| Exact values back | float32, or float16 if 2× is enough |
| Smaller LLM memory (KV cache) | A KV-cache library; this tool only handles embeddings |
| Vectors with fewer than about 64 dimensions | float16 or int8; the saving is small and errors vary more |
