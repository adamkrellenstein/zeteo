# Harness Expansion Plan (Multilingual + At-Scale Confidence)

This is a concrete roadmap for turning `eval/harness.py` into something we can trust for:

- real queries (exact, fuzzy, paraphrase, translation),
- diverse corpora (single huge books, directories, mixed languages),
- and scale (index build time, query latency, memory/disk behavior).

The goal is not to chase perfect metrics. The goal is to **catch regressions** and to **make improvements measurable**.

## Status (as of 2026-03-03)

- ✅ Shared pipeline entry point (`zeteo.pipeline.run_search`) used by both CLI and harness.
- ✅ Per-query timing + counters recorded (and saved when using `--save`).
- ✅ Gold validator supports `anchors` for translation / paraphrase style entries.
- ✅ Gold queries tightened to be corpus-level unambiguous (avoid “broad” queries that have many valid answers).
- ⏳ Expand multilingual + orthography suites in `eval/gold.jsonl`.
- ⏳ Add synthetic corpora generators for scale and edge cases.

## 0) Current State (What We Have)

`eval/harness.py` today:

- Runs `eval/gold.jsonl` queries against a corpus (and can build/rebuild the index automatically).
- Computes Recall@k, MRR, nDCG and basic per-tag averages.
- Supports `--mode bm25|hybrid|full` and saving/comparing results.
- Can run with `--no-ensure-index` if you want to require a pre-built index.
- Can print per-stage timing summaries via `--timings`.

Related tooling:

- `eval/sweep.py` runs multiple profiles (model + chunking + mode) and prints a comparison table.
- `eval/inspect_gold.py` prints merged-context output for a single gold query under a chosen profile.

This is useful, but it is not enough to validate multilingual search behavior or performance at scale.

## 1) What “Multilingual Works” Means (Operational Definition)

We should define success in observable terms:

1. **Same-language retrieval works** (English query → English passage).
2. **Cross-script normalization works** (Greek diacritics, macrons, ligatures; “groß” vs “gross” style cases).
3. **Cross-lingual semantic retrieval works** (German query → English passage).
4. **Mixed-language corpora don’t break ranking** (results from the right file and right region still surface).
5. **It doesn’t silently fall back** (e.g., dense retrieval missing because embeddings weren’t created).

The harness should make those cases visible and automatically testable.

## 2) Data: Gold Set Schema and Quality Controls

### 2.1 Gold schema (proposed)

Current fields (`id`, `query`, `file`, `expect_lines`, `tags`) are good. Add these as first-class fields:

- `query_lang`: ISO-ish tag like `en`, `de`, `el`, `fr` (best-effort, not strict).
- `doc_lang`: same idea, for the target doc (or `mixed`).
- `kind`: `exact|lexical|semantic|paraphrase|translation|broad|rare-term`.
- `difficulty`: `easy|medium|hard` (human-assigned).
- `anchors`: strings expected to appear inside `expect_lines` (already supported by validator).
- `notes`: free text for “why this query exists”.

The harness doesn’t need all of these to run, but they enable *useful* breakdowns.

### 2.2 Validator upgrades

`eval/validate_gold.py` should evolve from “string containment” into a small quality gate:

- If `anchors` present: require at least one anchor match inside expected region.
- If no `anchors`: allow language-specific tokenization rules later (don’t assume English stop words).
- Detect “expected range too wide” (e.g., 500 lines) and warn.
- Enforce `expect_lines` order and bounds.
- Optional: warn if query terms appear in *many* places (likely a weak gold entry).

### 2.3 Gold set growth strategy

Add gold entries by *category*, not randomly. Every new feature should land with:

- at least one new gold query that would have failed before,
- and a tag/kind that makes the improvement measurable.

## 3) Corpora: Diversity Without Endless Downloading

We want coverage but also a repo that stays usable.

### 3.1 Keep `eval/corpus/` small but representative

Maintain a curated set of small-to-medium texts that cover:

- English (modern + older prose),
- German (umlauts + ß),
- Greek (polytonic),
- mixed-language documents,
- noisy text (OCR-like punctuation/line breaks).

### 3.2 Add synthetic corpora generators (critical for scale)

Add `eval/synth/` scripts that generate deterministic corpora with known ground truth:

- repeated paragraphs (dedup stress),
- many near-duplicates (MMR stress),
- multi-file corpora (file filtering correctness),
- injected “needles” in huge haystacks (recall at scale).

This is how we test “works at scale” without checking in gigabytes of text.

## 4) Harness Features Roadmap (Concrete Work Items)

### Phase A — Make the harness run the *real* pipeline

Problem: the CLI and harness currently duplicate pipeline logic.

Plan:

- Create a library entry point (e.g. `zeteo.pipeline.search()`):
  - takes `query`, `db`, `mode/preset`, and returns structured results + timing stats.
  - both CLI and harness call this.

Acceptance:

- CLI output remains the same.
- Harness and CLI return identical ranked chunk IDs for the same inputs (when configured equivalently).

Status: ✅ Completed (shared pipeline extracted and wired up).

### Phase B — Add performance + stage timing

Add timing and counters per query:

- BM25 time
- dense query embed time
- dense retrieval time
- fusion time
- rerank time (if enabled)
- post-processing time

Collect p50/p95 per stage and overall.

Acceptance:

- Harness prints a short performance summary and can save detailed timing JSON.

Status: ✅ Mostly complete (per-query timing is recorded; stage summary is available via `--timings`).

### Phase C — Multilingual / cross-lingual suites

Expand `eval/gold.jsonl` with suites:

- **Translation suite**: `(de|fr|es|it|…) query` → known English passage.
- **Orthography suite**: diacritics removed, ligatures expanded, ß↔ss, etc.
- **Cross-script suite**: Greek query with diacritics vs without; transliteration variants.
- **Code-switch suite**: query mixes languages; doc mixes languages.

Acceptance:

- Harness reports per-kind metrics (`translation`, `orthography`, etc.).
- “Dense missing” failures are surfaced explicitly (not hidden as “no results”).

### Phase D — Index lifecycle + incremental update tests

Add harness modes to validate behavior across:

- initial index build,
- incremental updates after file edits,
- rebuild behavior when index format changes,
- correctness after compression/decompression cycles.

Acceptance:

- A scripted scenario mutates a corpus and checks that:
  - stale detection triggers,
  - new content becomes searchable,
  - removed files stop producing hits.

### Phase E — Scale tests (nightly / local, not per-PR)

Add a “scale run” that generates large synthetic corpora:

- N files, M total tokens, controlled duplicate rate.
- Measures:
  - index build time
  - disk size
  - query latency vs corpus size
  - memory high-water mark (best-effort)

Acceptance:

- Harness produces a comparable JSON report so we can track regressions.

## 5) CI Strategy (Don’t Make Every PR Download 1.1GB)

Split evaluation into tiers:

1. **PR smoke (fast, always on):**
   - BM25-only on small corpus.
   - No model downloads.
2. **PR hybrid (optional / gated):**
   - Hybrid on small corpus.
   - Can be run manually or behind a label.
3. **Nightly / local heavy run:**
   - Full multilingual suites + scale tests.

If we want hybrid in CI, consider a smaller multilingual embedding model specifically for CI (and keep BGE-M3 for “real” runs).

## 6) Near-Term Next Steps (Recommended Order)

1. Extract a shared search pipeline function used by CLI + harness.
2. Add stage timing + structured results output in the harness.
3. Add translation + orthography suites to gold (start with 10–20 high-signal queries).
4. Add synthetic corpus generators and a scale run command.
5. Integrate tiers into CI.
