# zeteo Design (Current)

This document describes how zeteo works today, with emphasis on practical behavior and user-facing tradeoffs.

## 1) Product Goal

zeteo is a local search CLI for text corpora.

- Input: text file or directory of text files.
- Output: ranked citations with line ranges and excerpts.
- Non-goal: answer generation.

In plain terms, zeteo combines two styles of search:

- **Word search**: finds passages that literally contain your query terms.
- **Semantic search**: finds passages that *mean* something similar (including cross-lingual queries).

## 2) User-Facing Search Modes

`zeteo search` exposes three presets through `--mode`.

- `fast`
  - BM25 only.
  - Late interaction disabled.
  - Base candidate pool: 100.
  - Best for direct quote lookup and interactive speed.
  - Does **not** support cross-lingual retrieval (e.g. German query → English passage).

- `balanced` (default)
  - BM25 + dense retrieval.
  - Late interaction disabled by default, but a small **multilingual fallback**
    rerank may run when BM25 finds no matches for a short query.
  - Base candidate pool: 200.
  - Best default for mixed exact + semantic lookup.
  - Enables multilingual semantic matching.

- `deep`
  - BM25 + dense retrieval + late interaction rerank.
  - Base candidate pool: 300.
  - Best for harder semantic disambiguation, slower per query.

Notes:

- Queries with 4 terms or fewer are automatically boosted to at least 300 candidates to protect recall.
- Manual flags such as `--no-dense` and `--no-li` still apply.

## 3) Retrieval Pipeline

At query time:

1. Build candidate lists
   - BM25 list (if enabled).
   - Dense embedding list (if enabled).
2. Fuse lists with Reciprocal Rank Fusion (RRF).
3. Optionally rerank fused candidates with late interaction.
4. Deduplicate overlapping hits and diversify final output.
5. Render citations and context lines from original files.

The key design goal is to keep the default mode fast and predictable while still
having an “accuracy escape hatch” (`deep`) for trickier queries.

## 4) Chunking and Citation Strategy

zeteo indexes multiple chunk scales:

- `micro` (target ~96 tokens): primary retrieval unit (usually a paragraph / numbered proposition).
- `fine` (target ~512 tokens): broader context windows.
- `coarse` (target ~2048 tokens): grouping and rerank context.

Why `micro` is primary:

- Short factual or quote-like queries perform better when chunks are small.
- Smaller chunks reduce semantic dilution in long, dense texts.

Citation integrity:

- Search output line numbers are derived from original file coordinates.
- Output rendering uses the same newline semantics as indexing, so displayed line numbers align with file tools like `rg`.

Chunking in practice:

- The default chunker is **structural-first**: it tries to respect paragraph/section boundaries
  so semantic embeddings don’t get diluted by unrelated text.
- When a segment is extremely large (OCR weirdness, no blank lines), it falls back to overlapping
  sliding windows so chunks stay bounded.

## 5) Query Handling Decisions

- Stop-word stripping is conservative.
  - It removes common words for BM25 stability.
  - If stripping would collapse a query to one token, a nearby soft stop word can be retained (for example, `love her` instead of just `love`).
- Query expansion currently supports folded forms (`--expand folded`) for better matching across diacritics and related orthography.
  - Folded forms remove accents/diacritics and normalize common variants (ligatures, `ß`).
  - A separate `--expand translit` strategy provides Greek → Latin transliteration for BM25.
- If BM25 returns no hits, zeteo also retries with a conservative **prefix** query (SQLite FTS5 `*`)
  to handle inflected forms (for example `Sprachspiel` → `Sprachspiele`).
- If BM25 still returns no hits, zeteo relaxes from “all terms must match” to **OR**
  semantics so users don’t get “no results” just because they added an extra context word
  (for example `Saint Paul` can still match `Paul's Epistles`).

## 6) Storage and Index Lifecycle

- Index lives beside target path as a sibling dot-directory.
- Core store is SQLite with FTS5 and embedding blobs.
- On-disk DB is compressed when closed (`.sqlite.zst`).
- Index is built automatically on first search.
- Incremental updates detect changed files by mtime and hash checks.

Index compatibility policy:

- zeteo does not maintain read compatibility with legacy index layouts.
- Any outdated index format is deleted and rebuilt in place.

## 7) Why This Architecture

The design is intentionally split into:

- Fast lexical retrieval for precise phrases.
- Optional dense retrieval for semantic recall.
- Optional expensive reranking only when requested (`deep`).

This keeps defaults predictable and fast while preserving a higher-accuracy path for harder searches.

## 8) Current Tradeoffs

- Dense retrieval loads model weights and is the biggest latency cost.
- Late interaction gives uneven gains: strong for some semantic queries, little for exact phrase queries.
- MMR diversification can occasionally suppress near-duplicate but useful passages.

## 9) Near-Term Direction

1. Add benchmark presets and docs examples for common corpus types.
2. Make rerank-on/off impact visible in CLI timing output.
3. Expand evaluation set with more difficult paraphrase queries and multilingual cases.
