# TurboQuant Tools specification

Version 0.1.3 of the package, version 3 of the file format (`TQT3`).

Sections 1 to 6 describe what the package does now. "Must" marks a requirement, and each requirement has an ID that names the test proving it in [section 9](#9-traceability). Section 7 describes what comes next and is not built yet.

## 1. Purpose

**Problem.** Embeddings are stored as 32-bit floats, which is much more precise than similarity search needs. People who want to shrink them have to adopt a whole vector database or search library, and can't easily tell what the shrinking does to their results.

**Goal.** Make embedding files 8 to 16 times smaller with one command or one function call, and tell people honestly what that costs in search quality.

**Success.** Today: a new user can shrink a file with one install and one command. From 0.2: a second command tells them which setting is safe for their data. The `plain-install` CI job runs today's commands on a clean machine.

**Users.**

| User | Needs |
|---|---|
| Python developer with a search or RAG project | Store and move embeddings cheaply, without a GPU or new infrastructure |
| Data scientist comparing models or settings | Know how compression changes search results on their own data |
| AI agent, through MCP (planned) | Search a local collection without vectors filling the conversation |

**Out of scope.** A vector database (updates, filters, replication, network service), the fastest possible search, KV-cache or model-weight compression, creating embeddings beyond the one existing MCP tool, and exact restoration.

## 2. Algorithm

Input: a vector `v` of `d` float32 values, `bits` *b* in {2, 3, 4}, and a `seed`.

**Compress**

1. Store the length `‖v‖` as float32. Let `x = v / ‖v‖`, or all zeros if the length is 0.
2. Rotate `x` in four rounds, `r = 0..3`. In each round:
   1. multiply coordinate `i` by `sign[r][i]`;
   2. apply the orthonormal Walsh-Hadamard transform to a window of `m` coordinates, where `m` is the largest power of two that is at most `d`. Entry `(i, j)` of the transform is `(−1)^popcount(i AND j) / √m`. The window is the first `m` coordinates when `r` is even, and the last `m` when `r` is odd.
3. Multiply by `√d`. The coordinates now follow a standard normal distribution closely when `d` is large.
4. Replace each coordinate with the index of the nearest level. On a tie, use the lower index.

**Decompress**

1. Look up the levels to get `c`, then normalise: `x = c / ‖c‖`.
2. Undo the four rounds in reverse order, `r = 3..0`: transform the window, then multiply by the signs. Both steps are their own inverse.
3. Multiply by the stored length.

**Levels.** The Lloyd-Max levels for a standard normal distribution. These are the positive halves; each has a negative twin. Index 0 is the most negative level.

| Bits | Positive levels |
|---|---|
| 2 | 0.45278003, 1.51041761 |
| 3 | 0.24509418, 0.75600528, 1.34390928, 2.15194570 |
| 4 | 0.12839503, 0.38804830, 0.65675912, 0.94234046, 1.25623120, 1.61804639, 2.06901723, 2.73258957 |

**Signs.** Take the first `4 × d` 32-bit outputs of the MT19937 generator, seeded with `init_genrand(seed)`. They fill `sign[0][0..d−1]`, then `sign[1]`, and so on. An output whose lowest bit is 0 means +1, and 1 means −1. In numpy, draw `4 × d` values with `numpy.random.RandomState(seed).randint(0, 2, (4, d), dtype=int64)`; numpy guarantees that this stream never changes.

## 3. Requirements

### Compression

- **C1** `compress` must accept a 2D array of real numbers with at least one row and one column, and treat it as float32.
- **C2** It must support 2, 3 and 4 bits, and default to 3.
- **C3** The size must be exactly `32 + n × (4 + ⌈d × bits / 8⌉)` bytes, and `estimate_savings` must return the same number.
- **C4** Reported ratios must compare with float32, whatever type the input had.
- **C5** The same input, bits and seed must give the same bytes on the same machine and numpy version.
- **C6** The input must not be modified.
- **C7** Invalid input must raise `ValueError`: wrong shape, no rows or columns, non-numeric or complex values, NaN, infinity, values too large for float32, unsupported bits, or a seed outside 0 to 2³² − 1.

### Restoring

- **D1** `decompress` must return float32 with the original shape and row order.
- **D2** Each restored vector must have the original length, within 0.001%.
- **D3** All-zero vectors must be restored as all zeros.
- **D4** Damaged, truncated, foreign and older `.tq` data must raise `ValueError` with a message saying which it is. Changing any single byte of a file must be detected.

### Quality

- **Q1** For random vectors with at least 64 dimensions, the mean cosine similarity between original and restored vectors must be at least 0.93 at 2 bits, 0.98 at 3 bits and 0.994 at 4 bits.
- **Q2** Q1 must hold at 3 bits for off-centre vectors with a few dominant dimensions.
- **Q3** Published quality numbers must come from a script in `benchmarks/`.
- **Q4** 3-bit compression must keep the true nearest neighbour first for each of 100 noisy queries against 2,000 random 384-dimension vectors.

### Resources and safety

- **R1** Beyond its input, `compress` must need less than four times the compressed size plus 256 MB. `decompress` must need less than its output plus 256 MB.
- **R2** Reading a file must never run code from it. Pickled `.npy` files must be refused.
- **R3** The command line must report invalid files and unwritable outputs in one `Error:` line and exit with code 1, without a traceback.

### Packaging

- **P1** A plain `pip install turboquant-tools` must be enough for every command except `mcp-server`.
- **P2** A release must not be published unless all tests pass and the tag matches the package version.

## 4. File format

A `.tq` file is a 32-byte header followed by the payload. All numbers are little-endian.

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 4 | bytes | `TQT3` |
| 4 | 1 | uint8 | bits: 2, 3 or 4 |
| 5 | 1 | uint8 | flags: 0 |
| 6 | 2 | uint16 | reserved: 0 |
| 8 | 4 | uint32 | seed |
| 12 | 4 | uint32 | dimensions, `d` |
| 16 | 8 | uint64 | vectors, `n` |
| 24 | 4 | uint32 | CRC-32 of bytes 0 to 23 followed by the payload |
| 28 | 4 | | padding: 0 |
| 32 | 4 × n | float32 | vector lengths |
| 32 + 4n | n × ⌈d × bits / 8⌉ | bytes | packed level indices |

**Packing.** Each vector starts on a new byte. Its indices follow each other in coordinate order, most significant bit first, and fill each byte from its most significant bit. Unused bits at the end of the last byte are 0. For example, the 3-bit indices 5, 1, 7 (`101 001 111`) become the bytes `10100111 10000000`.

**Reading.** Check the magic bytes, then that bits, flags, reserved, padding, `d` and `n` are valid, then that the file has exactly the expected size, then the checksum. Allocate memory only after the size check: restored vectors then take at most 16 times the file size.

**Compatibility.**

- The format is independent of the package version. Any change to the layout, levels, signs or rotation needs a new magic value.
- **F1** Every version that reads `TQT3` must restore existing `TQT3` files to the same vectors, within 0.00001 of each vector's length.
- `TQT2` files, written by 0.1.2 and older, are refused. Version 0.1.1 lost the data when compressing, so its files can't be repaired. Files written by 0.1.0 or 0.1.2 with a separately installed engine can only be read by the version and engine that wrote them.
- A file holds vectors only. Ids and metadata belong in a separate file with the same row order.

## 5. Interfaces

### Python

```python
compress(vectors, bits=3, use_qjl=None, seed=42) -> CompressedVectors
decompress(compressed) -> numpy.ndarray            # float32, shape (n, d)
estimate_savings(n_vectors, dim, bits=3) -> MemoryBytes
CompressedVectors.from_bytes(data) -> CompressedVectors
```

- `CompressedVectors` has `data` (the exact content of a `.tq` file), `shape`, `bits`, `n_vectors`, `dim`, `nbytes` and `memory`.
- `MemoryBytes` has `original`, `compressed`, `ratio`, `saved_bytes` and `saved_percent`.
- All invalid input raises `ValueError`.
- `use_qjl` is ignored, gives a `DeprecationWarning` when set, and will be removed in 0.2.

### Command line

| Command | Result |
|---|---|
| `turboquant compress INPUT.npy [-b 2\|3\|4] [-o FILE]` | Writes `FILE`, by default `INPUT_tq<bits>.tq` in the current folder |
| `turboquant decompress INPUT.tq [-o FILE]` | Writes `FILE`, by default `INPUT_restored.npy` in the current folder |
| `turboquant estimate INPUT.npy [-b 2\|3\|4]` | Prints the exact sizes and writes nothing |
| `turboquant mcp-server` | Serves the MCP tools over stdio |

- Results go to standard output; progress and errors go to standard error.
- An existing output file is replaced without asking.
- Exit codes: 0 for success, 1 for an invalid file, an unwritable output or a missing MCP extra, 2 for wrong usage.

### MCP

| Tool | Arguments | Returns |
|---|---|---|
| `compress_embeddings` | `vectors`, `bits=3` | `compressed` (base64 `.tq` content), `shape`, `bits`, `ratio`, `original_bytes`, `compressed_bytes`, `saved_percent` |
| `decompress_embeddings` | `compressed_b64` | list of vectors |
| `estimate_savings` | `n_vectors`, `dim`, `bits=3` | `original_mb`, `compressed_mb`, `ratio`, `saved_percent` |
| `embed_and_compress` | `texts`, `model`, `api_key`, `bits=3` | `n_texts`, `dim`, `compressed`, `ratio`, `saved_percent`, or `error` when there is no key |

Invalid input is reported as an MCP tool error.

**Known weaknesses**, to be fixed in 0.2 and 0.3: vectors pass through the conversation, and `embed_and_compress` accepts an API key as an argument. That tool sends the texts to OpenAI; nothing else in the package uses the network.

## 6. Measured results

**Search quality.** 20,000 WordNet noun definitions as the corpus and 1,000 WordNet usage sentences as queries, embedded with all-MiniLM-L6-v2 (384 dimensions). [benchmarks/wordnet_minilm.py](benchmarks/wordnet_minilm.py) produces this table. *Recall@10* is the share of the true 10 nearest vectors that are still in the top 10. *Within 50* is the share that is still in the top 50, which is the recall@10 after re-ranking 50 candidates with exact vectors.

| Bits | Ratio | Mean cosine | Recall@10 | Within 50 |
|---|---|---|---|---|
| 2 | 15.4× | 0.9398 | 0.8352 | 0.9998 |
| 3 | 10.4× | 0.9827 | 0.9060 | 1.0000 |
| 4 | 7.8× | 0.9953 | 0.9481 | 1.0000 |

This is one model, one kind of text and a small corpus. Recall usually falls as a corpus grows, so these numbers are not a promise for other data.

**Speed and memory.** 100,000 vectors with 768 dimensions at 3 bits, on a 4-core cloud machine with Python 3.13: 7.2 s and 110 MB beyond the input to compress, 5.3 s and 41 MB beyond the output to restore. Speed is not a requirement yet.

## 7. Roadmap

Each version ships only when its acceptance criteria are automated tests.

### 0.2: `evaluate`, a recommendation based on your own data

```
turboquant evaluate CORPUS.npy [--queries QUERIES.npy] [--k 10] [--min-recall 0.90] [--json]
```

Behaviour:

- Prints, for 2, 3 and 4 bits: ratio, mean cosine, recall@k, and recall@k after re-ranking `5 × k` candidates.
- Recommends the fewest bits whose recall@k is at least `--min-recall`. If none qualifies, it says so, and names the fewest bits that qualify with re-ranking, if any.
- Without `--queries`, uses 1,000 rows chosen with a fixed seed as queries and removes them from the corpus. With fewer than 2,000 rows, it uses half of them.
- Uses at most 100,000 corpus rows chosen with a fixed seed, and says when it did.
- Compares by cosine similarity. Equal scores are ordered by lower index, and an all-zero vector scores 0.

Accepted when:

1. On the benchmark data in section 6, it reports the same recall values to within 0.001, recommends 3 bits by default, 4 bits with `--min-recall 0.94`, and nothing with `--min-recall 0.99`.
2. Two runs on the same file print the same result.
3. `--json` prints one JSON object with the same numbers and `recommended_bits`, which is `null` when nothing qualifies.
4. 100,000 × 768 vectors with 1,000 queries finish within 2 minutes on 4 cores.
5. A corpus with fewer than `10 × k` rows left after removing queries, or queries with a different dimension, gives a one-line error and exit code 1.

Also in 0.2: remove `use_qjl` and the `api_key` argument of `embed_and_compress`, which will read the key from the environment only.

### 0.3: search without restoring

```python
search(compressed, queries, k=10) -> (indices, scores)     # cosine similarity
```

```
turboquant search INDEX.tq QUERIES.npy [--k 10] [--output RESULTS.npz]
```

It restores and scores one block of vectors at a time, so that memory stays low. `RESULTS.npz` holds two arrays with one row per query, `indices` (int64) and `scores` (float32). Without `--output`, the command prints one line per result: query row, rank, index and score, separated by tabs.

The MCP server gets file-based tools:

| Tool | Arguments | Returns |
|---|---|---|
| `compress_file` | `path`, `output`, `bits=3` | sizes and ratio |
| `evaluate_file` | `path`, `k=10`, `min_recall=0.9` | the same content as `evaluate --json` |
| `search_file` | `index`, `queries`, `k=10` | `indices` and `scores` for each query |

They only read and write inside a folder given when the server starts (`turboquant mcp-server --root FOLDER`), and are not offered without it. They refuse to replace an existing file. `compress_embeddings`, `decompress_embeddings` and `embed_and_compress` are removed, because vectors should not pass through a conversation.

Accepted when:

1. Indices equal those of a brute-force cosine search on the output of `decompress`, and scores agree within 0.00001. Equal scores are ordered by lower index, and an all-zero vector scores 0.
2. Searching 1,000,000 × 768 vectors at 3 bits needs less than the file size plus 512 MB.
3. `k` larger than `n` returns `n` results. `k` below 1, or queries with a different dimension, raise `ValueError`.
4. MCP requests to read or write outside the root folder are refused, including through `..` and symbolic links.

### Not planned

Approximate indexes, SIMD kernels, updates in place and database features. [turbovec](https://github.com/RyanCodrai/turbovec) and [Qdrant](https://qdrant.tech/articles/turboquant-quantization/) already do these well.

## 8. Decisions

| Decision | Reason | Reconsider when |
|---|---|---|
| Leave out the paper's second stage (QJL) | It spends one bit per dimension on making inner-product *estimates* unbiased. This tool ranks by similarity and restores vectors, so spending that bit on finer levels is the simpler use. | Someone needs unbiased inner products |
| numpy only | 0.1.2 failed after installation because it needed torch and a package that wasn't declared. | Speed becomes a requirement |
| Two overlapping power-of-two windows instead of padding | Padding 768 dimensions to 1,024 would make files a third larger. | Never within `TQT3` |
| Fixed levels, not fitted to the data | Vectors can be compressed one by one, and files need no codebook. | `evaluate` shows a model where this costs much recall |
| Store the length, not a correction factor | Lengths stay exact and cosine ranking needs nothing else. | Someone needs unbiased inner products |
| Stop at 4 bits | More bits save less than 7×, close to plain int8 at 4×. | Users ask for higher recall without re-ranking |

## 9. Traceability

A test checks that every requirement has a row here and that every name exists.

| ID | Proven by |
|---|---|
| C1 | `test_rejects_bad_vectors`, `test_ratio_counts_float64_input_as_float32` |
| C2 | `test_roundtrip_quality`, `test_default_file_names` |
| C3 | `test_estimate_is_exact` |
| C4 | `test_ratio_counts_float64_input_as_float32` |
| C5 | `test_file_format_is_stable`, `test_chunking_does_not_change_the_result` |
| C6 | `test_input_is_not_modified` |
| C7 | `test_rejects_bad_vectors`, `test_rejects_bad_options` |
| D1 | `test_roundtrip_quality`, `test_search_finds_the_same_neighbours` |
| D2 | `test_keeps_vector_lengths` |
| D3 | `test_zero_vectors_stay_zero` |
| D4 | `test_rejects_damaged_files`, `test_any_changed_byte_is_detected` |
| Q1 | `test_roundtrip_quality` |
| Q2 | `test_quality_does_not_depend_on_the_data_distribution` |
| Q3 | `benchmarks/wordnet_minilm.py` |
| Q4 | `test_search_finds_the_same_neighbours` |
| F1 | `test_file_format_is_stable`, `test_decoder_written_from_the_spec_agrees` |
| R1 | `test_working_memory_is_bounded` |
| R2 | `test_pickled_input_is_refused` |
| R3 | `test_bad_file_gives_a_short_error`, `test_output_goes_exactly_where_asked` |
| P1 | `.github/workflows/python-tests.yml` |
| P2 | `.github/workflows/release.yml` |

`test_decoder_written_from_the_spec_agrees` proves sections 2 and 4 are complete: it is a second decoder that uses only this document and Python's standard library.
