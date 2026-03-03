# zeteo

Offline search for text files that works across languages.

Example: a German query can retrieve an English passage (and vice versa) when
semantic search is enabled.

Search pipeline with practical presets:
- `fast`: exact-word search only (no model download)
- `balanced` (default): exact-word + semantic search (multilingual)
- `deep`: `balanced` + a slower reranker for harder queries

## Install

```
uv sync
```

If you use semantic search (`balanced` / `deep`), the first run triggers a
one-time ~1.1GB model download (BGE-M3).

## Usage

```bash
zeteo search "transcendental aesthetic" kant.txt
zeteo search "φύσις" ./corpus/
zeteo search "Do I love her" wittgenstein.txt --mode fast
zeteo search "What does he mean by form of life?" wittgenstein.txt --mode deep
zeteo search "Liebe ich sie" wittgenstein.txt                  # cross-lingual (needs dense)
zeteo index ./corpus           # build index
zeteo status ./corpus          # index info
zeteo rebuild ./corpus         # full re-index
```

First search against a path auto-indexes it.

Output shows `path:start_line-end_line`, scores, and an excerpt with context:

```
corpus/kant.txt:2190-2194
  bm25=-6.77  dense=0.8234  rrf=0.0312

>   2190 | The science of all the principles of sensibility a priori, I call
>   2191 | transcendental aesthetic.* There must, then, be such a science forming
>   2192 | the first part of the transcendental doctrine of elements, in
>   2193 | contradistinction to that part which contains the principles of pure
>   2194 | thought, and which is called transcendental logic.
```

Output notes:

- Lines prefixed with `>` are within a matched line range.
- Lines prefixed with `~` are within a matched range that is **semantic-only**
  (common for cross-lingual queries where the exact query words don’t appear).
- Query word highlighting is only applied when there is literal token overlap;
  semantic-only hit lines are tinted instead.
- When multiple results come from the same file and overlap in what would be
  shown, zeteo prints one merged context block to avoid repeated output.

### Options

```
-k, --top-k N          Number of results (default: 10)
--context-lines N      Lines of context around hits (default: 2)
--json                 JSON output
--mode PRESET          Search preset: fast|balanced|deep (default: balanced)
--candidates N         Candidates per retrieval stage (higher = slower, better recall)
--expand STRATEGIES    Query expansion helpers: folded,translit (default: folded)
--no-bm25              Disable BM25 sparse retrieval
--no-dense             Disable semantic search (also disables cross-lingual retrieval)
--no-li                Disable the slow reranker used by deep mode
--color auto|always|never  Color output (default: auto, on for TTY)
--index-dir PATH       Override index directory location
-v, --verbose          Verbose logging
```

Mode defaults:
- `fast`: `--no-dense --no-li`, base candidates `100`
- `balanced`: `--no-li`, base candidates `200`
- `deep`: full pipeline, base candidates `300`

Short queries (4 terms or fewer) automatically use at least 300 candidates to protect recall.

Practical guidance:

- If you want *exact phrase / quote lookup*, start with `--mode fast`.
- If you want *semantic search* (paraphrase, “same idea”, cross-lingual), use
  the default `balanced`.
- If `balanced` gets “close but not quite”, try `--mode deep` or bump
  `--candidates`.

### How it works

```
query -> BM25 (micro chunks)           ─┐
      -> Dense (micro chunks, optional)┼─ RRF fusion -> (optional LI rerank) -> dedup -> MMR -> results
```

1. **Ingestion**: files are normalized (NFC, whitespace), chunked at three scales (micro ~96 tokens, fine ~512 tokens, coarse ~2048 tokens), and stored in SQLite with FTS5 and embedding BLOBs.
2. **Word search (BM25)**: fast “contains these words?” ranking over both:
   - `raw` text, and
   - a folded variant that strips accents/diacritics and normalizes common orthography
     (so `φύσις` matches `φυσις`, and `groß` matches `gross`).
3. **Semantic search (dense)**: a multilingual embedding model (BGE-M3) that can match by meaning.
4. **Merge**: results from the enabled retrievers are merged by rank (RRF).
5. **Optional deep rerank**: `--mode deep` runs a slower second-pass scorer that can help on ambiguous queries.
6. **Post-processing**: overlapping hits are collapsed; optional MMR reduces near-duplicates.

Notes on scores:

- Different score types aren’t directly comparable; they’re mainly for debugging.
- Only the *ordering* matters for “which result is better”.

Indexes live as sibling dotfiles: `./corpus/` produces `./.corpus.zeteo/index.sqlite.zst` (zstd-compressed, ~50% smaller). Use `--index-dir` to override.

### Incremental indexing

Re-running `zeteo index` or searching a previously-indexed path checks mtimes first (fast), then sha256 for changed files. Only changed files are re-chunked and re-embedded.

zeteo does not preserve legacy index formats. If it detects an outdated layout (for example, missing `micro` chunks or a legacy uncompressed DB), it deletes that index and rebuilds in place.

## Eval

```bash
uv run python eval/spike.py                                         # model characterization
uv run python eval/harness.py /path/to/corpus --mode bm25 --verbose # BM25 baseline
uv run python eval/harness.py /path/to/corpus --mode hybrid         # BM25 + dense
uv run python eval/harness.py /path/to/corpus --mode full           # full pipeline
uv run python eval/harness.py /path/to/corpus --mode hybrid --timings  # per-stage timing breakdown
```

Gold set is in `eval/gold.jsonl`. Metrics: Recall@k, MRR, nDCG.

Roadmap for scaling eval coverage (multilingual + performance): `eval/HARNESS_EXPANSION_PLAN.md`.

## Development

```bash
uv run pytest tests/ -v
```
