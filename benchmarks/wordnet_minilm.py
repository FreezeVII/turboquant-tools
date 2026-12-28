"""
Search quality on real text embeddings: the source of the numbers in the docs.

Corpus:  20,000 WordNet 3.0 noun definitions, embedded with all-MiniLM-L6-v2.
Queries: 1,000 WordNet usage sentences for verbs and adjectives.
Truth:   the 10 nearest corpus vectors by cosine similarity on the float32 data.

    pip install -e . onnxruntime "tokenizers<1"
    python benchmarks/wordnet_minilm.py MODEL_DIR WORDNET_DIR

MODEL_DIR holds model.onnx and tokenizer.json, from
https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz
WORDNET_DIR holds data.noun, data.verb and data.adj (Debian and Ubuntu package
wordnet-base, /usr/share/wordnet).
"""

import re
import sys
from pathlib import Path

import numpy as np

from turboquant_tools import compress, decompress

K = 10


def glosses(path):
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("  "):  # licence header
            yield line.split(" | ", 1)[1].strip()


def pick(texts, count, rng):
    texts = sorted(set(texts))
    return [texts[i] for i in rng.choice(len(texts), count, replace=False)]


def embed(texts, model_dir):
    import onnxruntime
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    session = onnxruntime.InferenceSession(str(model_dir / "model.onnx"))
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.empty((len(texts), 384), dtype=np.float32)
    for start in range(0, len(order), 64):
        rows = order[start : start + 64]
        batch = tokenizer.encode_batch([texts[i] for i in rows])
        ids = np.array([e.ids for e in batch], dtype=np.int64)
        mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
        width = mask.sum(1).max()  # drop padding that no text in the batch needs
        ids, mask = ids[:, :width], mask[:, :width]
        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = session.run(None, inputs)[0]
        mean = (hidden * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
        out[rows] = mean / np.linalg.norm(mean, axis=1, keepdims=True)
    return out


def nearest(corpus, queries, k):
    corpus = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
    return np.argsort(-(queries @ corpus.T), axis=1, kind="stable")[:, :k]


def recall(found, truth):
    return np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)])


def main():
    model_dir, wordnet_dir = Path(sys.argv[1]), Path(sys.argv[2])
    rng = np.random.default_rng(0)
    definitions = [g.split('; "')[0] for g in glosses(wordnet_dir / "data.noun")]
    sentences = [
        s for name in ("data.verb", "data.adj")
        for g in glosses(wordnet_dir / name)
        for s in re.findall(r'"([^"]{20,})"', g)
    ]
    corpus = embed(pick(definitions, 20_000, rng), model_dir)
    queries = embed(pick(sentences, 1_000, rng), model_dir)
    truth = nearest(corpus, queries, K)

    print("bits  ratio  cosine  recall@10  recall@10 after re-ranking 50")
    for bits in (2, 3, 4):
        packed = compress(corpus, bits=bits)
        restored = decompress(packed)
        cosine = np.mean(np.einsum("ij,ij->i", corpus, restored))
        candidates = nearest(restored, queries, 50)
        kept = [set(t) & set(c) for t, c in zip(truth, candidates)]
        reranked = np.mean([len(k) / K for k in kept])
        print(
            f"{bits:4}  {packed.memory.ratio:4.1f}x  {cosine:.4f}  "
            f"{recall(candidates[:, :K], truth):.4f}     {reranked:.4f}"
        )


if __name__ == "__main__":
    main()
