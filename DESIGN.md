# zeteo — offline, cross-lingual search tool for text files

zeteo is a standalone CLI for **high-quality** search across your own text files (notes, books, papers, OCR dumps, documentation, etc.). It is not a RAG tool: the output is **ranked citations + excerpts** for humans to read.

Key features:
- Offline-first (after one-time model downloads).
- Native cross-lingual search (esp. English, French, German, Latin and Greek).
- Quality-first retrieval: **hybrid sparse+dense**, **late-interaction (ColBERT-style) reranking**, and **adaptive chunking**.
- Stable citations: `path:line_start-line_end` + excerpt from the original file.
- Future-proofed for a server/web mode without changing the on-disk index format.

---

## 1) Goals and non-goals

### Goals
- **One command**: `zeteo "query" path/to/file-or-dir` with auto-index on first use.
- **Best possible retrieval quality** (speed is secondary).
- **Cross-lingual**: a query in one language can retrieve relevant passages in another.
- **Citations you can use**: original file line numbers + excerpt with optional surrounding context.
- **Robust to messy inputs**: OCR artifacts, long lines, inconsistent wrapping, mixed Unicode forms.
- **Composable pipeline controls** (normalization, chunking, expansion, scoring can be configured independently).
- A **core library** that powers both CLI today and an HTTP server later.

### Non-goals (v0)
- PDF ingestion/OCR (input is already text).
- DRM-breaking ebook handling.
- Text generation / answer synthesis.
- Perfect philological analysis (lemmatization/morphology is optional and incremental).

---

## 2) User experience

### Primary usage
```bash
zeteo "Do I really love her?" wittgenstein.txt
zeteo "φύσις" ./corpus/
```

### Explicit subcommands (optional)
```bash
zeteo index ./corpus
zeteo search "natura" ./corpus --k 30 --context-lines 10
zeteo status ./corpus
zeteo rebuild ./corpus
```

### Output (human-readable)
Each hit prints:
- `path:line_start-line_end`
- a short score summary (dense/bm25/late-interaction ranks)
- excerpt from the original file, with `--context-lines` around the matched line range

### Output (machine-readable)
```bash
zeteo "..." ./corpus --json
```
Returns a JSON list of hits including file path, line range, scores, and excerpt lines.

---

## 3) Index location and layout

### Index directory convention (dotfile sibling)
For an indexed target path `P`, the index root is:
```
dir(P) / ("." + basename(P) + ".zeteo")
```

Examples:
- `./notes.txt` → `./.notes.txt.zeteo/`
- `./corpus/` → `./.corpus.zeteo/`

Collision handling:
- If two targets would map to the same index dir name (e.g., two different `notes.txt` in different dirs indexed from the same working dir), append a short stable hash:
  - `./.notes.txt.zeteo.a1b2c3/`

### Layout
```
.corpus.zeteo/
  manifest.json
  index.sqlite
  vectors.f16          # bi-encoder chunk vectors (row-major, normalized)
  vectors.meta.json
  li_store/            # optional (late-interaction token vectors cache)
  locks/
```

`manifest.json` stores:
- index version
- canonical target path (absolute, resolved)
- model identifiers + revisions
- chunking and normalization parameters
- build timestamps and tool version

The canonical path is used to detect moves/renames:
- On open, if the current target path differs, zeteo warns and offers a `rebind` flow instead of silently duplicating indexes.

---

## 4) Core concepts

### 4.1 Boundary-invariant retrieval (why chunking matters)
Text files often have arbitrary boundaries (line wrapping, page breaks, OCR noise). zeteo is designed so relevant content is retrievable regardless of those boundaries:
- Treat newlines as whitespace for tokenization (by default).
- Use overlapping windows to avoid “the answer straddles a boundary” failures.
- Prefer natural structure (paragraphs/sections) when present (adaptive chunking).

### 4.2 Multi-stage ranking (why a pipeline is necessary)
No single method wins on every failure mode:
- **BM25 / lexical**: best for rare terms, names, exact forms, OCR quirks.
- **Bi-encoder embeddings**: best for paraphrase and cross-lingual similarity at scale.
- **Late-interaction (ColBERT-style)**: best when relevance is localized inside long passages (avoids “dilution”).
- **Cross-encoder** (optional top few): best for subtle semantic distinctions and tie-breaking.

zeteo is “quality-first” by being an ensemble:
1. High-recall candidate generation (sparse + dense, multi-scale).
2. High-precision reranking (late-interaction; optionally cross-encoder).
3. Human-friendly post-processing (dedup + diversification + context display).

---

## 5) Ingestion pipeline

### 5.1 File discovery
- If target is a file: index that file.
- If target is a directory: index text-like files recursively.
- Default include behavior:
  - include files with known text extensions (configurable) AND/OR files detected as UTF text.
  - exclude obvious binaries (NUL bytes) and extremely large files unless explicitly included.
- Optional ignore file: `.zeteoignore` (gitignore-like patterns).

### 5.2 Decoding and line table
For each file:
- Read bytes, decode into Unicode text (default UTF-8; fallback detection if needed).
- Build an **original line table** for citations:
  - `line_offsets`: start index (byte or char) of each line in the original decoded text.
  - This enables fast mapping from token spans → `start_line/end_line`.

### 5.3 Normalization (composable)
Normalization produces a **shadow text** used for retrieval while preserving line citations for display.

Normalization modes (independently selectable via `--normalize`):
- `minimal` (default):
  - normalize newlines, collapse weird whitespace
  - Unicode normalize to **NFC** (critical for polytonic Greek stability)
  - strip control characters that poison tokenization
- `ocr` (opt-in):
  - dehyphenate across line breaks (`lo-\nve → love`) *in shadow text*
  - optionally suppress boilerplate (headers/footers) based on high-frequency line detection
  - optionally drop extremely noisy lines from *retrieval text* (still displayed if in excerpt range)

Normalization must be **citation-preserving**:
- Tokens retain `start_line/end_line` in original coordinates.
- When dehyphenating across lines, a merged token spans multiple lines (e.g., `start_line=L`, `end_line=L+1`).

### 5.4 Query expansion (first-class)
Latin/Greek quality frequently depends on expansion more than embeddings alone.

Expansion is **independently selectable** via `--expand` and can apply to:
- sparse retrieval (BM25 fields)
- dense retrieval (optional)
- late-interaction rerank inputs (optional)

Initial expansion strategies (offline):
- `folded`: diacritic-folded variant (Greek accents/breathings, Latin macrons/ligatures).
- `translit`: Greek → Latin transliteration (configurable scheme).
- `glossary`: user-provided mappings (YAML/JSON), e.g. `φύσις -> natura, physis`.
- `chargram`: character n-grams (3–5) field to increase recall under inflection and OCR noise.
- `lemma` (future / optional): CLTK-powered lemmatization for Latin/Greek (heavy but valuable).

zeteo stores multiple BM25 fields per chunk (`raw`, `folded`, `translit`, `chargram`) so expansions can target the right field(s) without a profile explosion.

---

## 6) Chunking strategy (adaptive-first)

Chunking is independently selectable via `--chunker`.

### 6.1 Adaptive chunker (default for structured texts)
The adaptive chunker tries to respect natural structure while guaranteeing coverage:
1. Identify structural boundaries:
   - blank lines (paragraphs)
   - Markdown/org headings
   - numbered sections (configurable regexes)
   - code blocks and lists (treated as “do not split” regions where possible)
2. Pack adjacent units into target token ranges (fine/coarse scales).
3. If a unit is too large, fall back to overlapping windows within it.
4. Always apply overlap at the final window level (boundary invariance).

### 6.2 Sliding-window chunker (fallback)
For unstructured or extremely noisy corpora:
- Build a token stream and take fixed-size overlapping windows.

### 6.3 Multi-scale representation
zeteo indexes multiple “scales” for robustness and better UX:
- `fine`: recall-oriented windows (default target to be tuned by evaluation; starting point ~300–700 tokens for dense argument texts).
- `coarse`: context/grouping windows (~1200–3000 tokens).
- Optional `micro`: small windows (~96–160 tokens) for names/rare cues (enabled only if evaluation shows benefit).

Important: defaults are **not committed** until the model/quality spike (see §9). Dense philosophical/theological texts will likely want larger fine windows than modern prose.

Each chunk stores:
- `chunk_id`, `file_id`, `scale`
- `start_line`, `end_line` (original)
- retrieval text (shadow text for BM25 + embeddings)
- link to a `coarse_group_id` for dedup/diversification and display expansion

---

## 7) Retrieval and ranking (strength-first)

### 7.1 Stage A — high-recall candidate generation
Run in parallel and union results:

1) **Sparse retrieval (BM25)**
- SQLite FTS5 over chunk texts, with multiple fields (`raw`, `folded`, `translit`, `chargram`).
- Query uses expansion strategies to hit the appropriate fields.

2) **Dense retrieval (bi-encoder)**
- One normalized vector per chunk (per scale).
- Similarity: cosine (implemented as inner product on L2-normalized vectors).
- Candidate pool is intentionally large (quality-first).

Candidate fusion:
- Use Reciprocal Rank Fusion (RRF) across:
  - BM25 results
  - dense results
  - scales (`fine`, `coarse`, optional `micro`)
- The fused list becomes the shortlist for late-interaction scoring.

### 7.2 Stage B — late-interaction (ColBERT-style) reranking
Late-interaction avoids “chunk dilution” by scoring query token evidence against the best-matching passage tokens.

Canonical scoring:
- Encode query into token vectors `q1..qn`
- Encode passage into token vectors `d1..dm`
- Score: `Σ_i w_i * max_j cos(q_i, d_j)`
  - `w_i` can approximate IDF / downweight stop-tokens (especially important cross-lingually).

Implementation modes:
- **On-the-fly LI rerank (default v0)**:
  - For top `N` candidates, run the LI encoder over the passage text at query time.
  - Stores no token vectors in the index (simpler, slower).
- **Persistent LI store (optional)**:
  - Cache/store token vectors for chunks to speed reranking.
  - Useful for the future server mode.

Late-interaction input text:
- Typically use `coarse` context centered around the matched `fine` chunk, trimmed to the LI model’s max length.

### 7.3 Stage C — optional cross-encoder tie-break
For the top ~10–30 hits after LI rerank, an optional multilingual cross-encoder can provide an additional score for subtle distinctions.

### 7.4 Post-processing for humans
- **Dedup**: collapse overlapping hits (same `coarse_group_id` or high line-range overlap).
- **Diversify**: MMR-like selection so top results cover distinct loci.
- **Context expansion (display-only)**: show `--context-lines` around the cited range.

---

## 8) Storage: SQLite + vector files

### 8.1 SQLite schema (sketch)
- `files(file_id, path, sha256, bytes, mtime_ns, encoding, line_count, added_at, updated_at)`
- `chunks(chunk_id, file_id, scale, coarse_group_id, start_line, end_line, text_len, token_count, embedding_row, created_at)`
- `chunks_fts_raw(chunk_id, text)`
- `chunks_fts_folded(chunk_id, text)`
- `chunks_fts_translit(chunk_id, text)`
- `chunks_fts_chargram(chunk_id, text)`
- `settings(key, value)`

### 8.2 Vector storage
- `vectors.f16`: contiguous float16 matrix (rows = chunks, cols = embedding dims), L2-normalized.
- `vectors.meta.json`: dims, row count, row→chunk_id mapping, checksum.

Rationale:
- mmap-friendly, portable, simple to port from Python to Rust.
- FAISS/ANN can be added later without changing the underlying stored vectors.

### 8.3 Concurrency and locking
Use a lockfile under the index root in `locks/` to ensure:
- safe concurrent searches
- single-writer indexing

---

## 9) Model/tokenization spike (gating requirement)

Before committing to any embedder/LI/reranker model trio, zeteo runs a **model spike** to validate:

### 9.1 Tokenization quality on real corpora
Measure (per language and mixed files):
- token/character ratio
- truncation rate for typical chunk sizes
- sensitivity to Unicode normalization (NFC vs NFD) for polytonic Greek

### 9.2 Semantic sanity checks (curated “gold” set)
Create `gold.jsonl`:
```json
{"id":"gr-physis","query":"φύσις","expect":[".../somefile.txt:123-140"]}
{"id":"lat-natura","query":"natura","expect":["..."]}
{"id":"xling-1","query":"nature","expect":["...latin locus...","...greek locus..."]}
```

Compute:
- Recall@k, MRR, nDCG (overall and per-language)
- Cross-lingual success cases (EN→LAT/GR, GR→EN, etc.)

---

## 10) Configuration

### 10.1 Explicit knobs (preferred)
- `--normalize minimal|ocr`
- `--chunker adaptive|sliding`
- `--expand folded,translit,glossary,chargram,lemma`
- `--k`, `--candidates`, `--context-lines`
- `--no-bm25`, `--no-dense`, `--no-li`, `--cross-encoder`

### 10.2 Presets (convenience, not coupling)
Presets are named bundles that set defaults but can be overridden:
- `--preset plain-adaptive`
- `--preset ocr-adaptive`
- `--preset ocr-sliding`

---

## 11) Implementation plan (opinionated)

### 11.1 Python first (validate retrieval)
Reason: quality risk is in model choice, chunking, expansion, and ranking behavior.

Prototype components:
- ingestion + line citation mapping
- adaptive chunker
- BM25 via SQLite FTS5
- dense bi-encoder vectors stored in `vectors.f16`
- late-interaction rerank on shortlist (on-the-fly encoding)
- `gold.jsonl` eval harness

### 11.2 Rust port (after validation)
Once the pipeline is validated:
- keep on-disk index format identical
- implement core in Rust for a slick binary + future server robustness
- inference via a pluggable backend (ONNX Runtime / Candle / etc.)

---

## 12) Security and privacy
- All indexing/search is local.
- Model downloads are the only network step and can be pinned/hashed.
