# zeteo

Offline, cross-lingual semantic search for text files

Search pipeline with practical presets:
- `fast`: BM25 only
- `balanced` (default): BM25 + dense retrieval
- `deep`: BM25 + dense + late-interaction reranking

## Install

```
uv sync
```

First search triggers a one-time ~1.1GB model download (BGE-M3).

## Usage

```bash
zeteo search "transcendental aesthetic" kant.txt
zeteo search "φύσις" ./corpus/
zeteo search "Do I love her" wittgenstein.txt --mode fast
zeteo search "What does he mean by form of life?" wittgenstein.txt --mode deep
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

### Options

```
-k, --top-k N          Number of results (default: 10)
--context-lines N      Lines of context around hits (default: 2)
--json                 JSON output
--mode PRESET          Search preset: fast|balanced|deep (default: balanced)
--candidates N         Candidates per retrieval list (default by mode)
--expand STRATEGIES    Query expansion: folded,translit (default: folded)
--no-bm25              Disable BM25 sparse retrieval
--no-dense             Disable dense retrieval
--no-li                Disable late-interaction reranking
--color auto|always|never  Color output (default: auto, on for TTY)
--index-dir PATH       Override index directory location
-v, --verbose          Verbose logging
```

Mode defaults:
- `fast`: `--no-dense --no-li`, base candidates `100`
- `balanced`: `--no-li`, base candidates `200`
- `deep`: full pipeline, base candidates `300`

Short queries (4 terms or fewer) automatically use at least 300 candidates to protect recall.

### How it works

```
query -> BM25 (micro chunks)           ─┐
      -> Dense (micro chunks, optional)┼─ RRF fusion -> (optional LI rerank) -> dedup -> MMR -> results
```

1. **Ingestion**: files are normalized (NFC, whitespace), chunked at three scales (micro ~96 tokens, fine ~512 tokens, coarse ~2048 tokens), and stored in SQLite with FTS5 and embedding BLOBs.
2. **BM25**: FTS5 search with stop word removal for multi-word queries, on raw and diacritic-folded text. Greek breathings/accents and Latin macrons are stripped in the folded column, so `φύσις` matches `φυσις`.
3. **Dense**: BGE-M3 cosine similarity over L2-normalized 1024-dim vectors.
4. **RRF fusion**: Reciprocal Rank Fusion across ranked lists (default micro-BM25 + micro-dense).
5. **LI reranking (deep mode)**: ColBERT-style MaxSim scoring with IDF-weighted query tokens, using coarse context.
6. **Post-processing**: overlapping hits are collapsed, then MMR diversifies the final list.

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
```

Gold set is in `eval/gold.jsonl`. Metrics: Recall@k, MRR, nDCG.

Roadmap for scaling eval coverage (multilingual + performance): `eval/HARNESS_EXPANSION_PLAN.md`.

## Development

```bash
uv run pytest tests/ -v
```
