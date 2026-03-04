"""Search pipeline: BM25, dense retrieval, RRF fusion, LI reranking."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from zeteo.db import ZeteoDB
from zeteo.expansion import expand_query, fold_diacritics

log = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A single search result with scores and metadata."""

    chunk_id: int
    file_path: str
    start_line: int
    end_line: int
    text: str
    scale: str
    coarse_group_id: int | None = None

    # Scores from different stages
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    li_score: float = 0.0
    final_score: float = 0.0

    # Display
    excerpt: str = ""
    context_lines: list[str] = field(default_factory=list)


def search_bm25(
    db: ZeteoDB,
    query: str,
    strategies: list[str] | None = None,
    limit: int = 100,
    scale: str | None = None,
) -> list[SearchResult]:
    """Run BM25 search with optional query expansion.

    Returns results ranked by BM25 score (lower = better in FTS5).
    """
    if strategies is None:
        strategies = ["folded"]

    expanded = expand_query(query, strategies)

    # Collect results from each expansion
    seen: dict[int, SearchResult] = {}

    def _add_hits(hits: list[tuple[int, float]]) -> None:
        for chunk_id, score in hits:
            if chunk_id not in seen:
                chunk = db.get_chunk_by_id(chunk_id)
                if chunk is None:
                    continue
                file_rec = db.get_file_by_id(chunk["file_id"])
                seen[chunk_id] = SearchResult(
                    chunk_id=chunk_id,
                    file_path=file_rec.path if file_rec else "",
                    start_line=chunk["start_line"],
                    end_line=chunk["end_line"],
                    text=chunk["text"],
                    scale=chunk["scale"],
                    coarse_group_id=chunk["coarse_group_id"],
                    bm25_score=score,
                    final_score=score,
                )
            else:
                # Take best (most negative) score
                if score < seen[chunk_id].bm25_score:
                    seen[chunk_id].bm25_score = score
                    seen[chunk_id].final_score = score

    for strategy, expanded_query in expanded.items():
        column = "folded" if strategy == "folded" else "raw"
        hits = db.search_bm25(expanded_query, column=column, limit=limit, scale=scale)
        _add_hits(hits)

    # If BM25 found nothing, retry with a conservative prefix query (FTS5 '*').
    # This helps with inflected/compound forms (e.g. Sprachspiel -> Sprachspiele)
    # without enabling broad wildcard behavior for short/common words.
    if not seen:
        tokens = re.findall(r"\w+", query, flags=re.UNICODE)
        if any(len(t) >= 6 for t in tokens):
            for strategy, expanded_query in expanded.items():
                column = "folded" if strategy == "folded" else "raw"
                hits = db.search_bm25(
                    expanded_query,
                    column=column,
                    limit=limit,
                    scale=scale,
                    prefix=True,
                )
                _add_hits(hits)

    # If BM25 still found nothing, relax the query to OR semantics.
    #
    # Motivation: users often type extra context words that don't literally appear
    # in the corpus (e.g. "Saint Paul" when the text says "Paul's Epistles").
    # Returning "no results" is worse than returning strong single-term matches.
    if not seen:
        for strategy, expanded_query in expanded.items():
            column = "folded" if strategy == "folded" else "raw"
            hits = db.search_bm25(
                expanded_query,
                column=column,
                limit=limit,
                scale=scale,
                operator="OR",
            )
            _add_hits(hits)

    # Sort by score (FTS5 bm25 is negative, more negative = better match)
    results = sorted(seen.values(), key=lambda r: r.bm25_score)
    return results[:limit]


def search_dense(
    db: ZeteoDB,
    query_embedding: np.ndarray,
    limit: int = 100,
    scale: str | None = None,
) -> list[SearchResult]:
    """Brute-force dense retrieval via cosine similarity.

    query_embedding should be L2-normalized.
    """
    chunk_ids, embeddings = db.load_embeddings(scale=scale)

    if len(chunk_ids) == 0:
        return []

    # Cosine similarity (embeddings are L2-normalized, so dot product = cosine)
    query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
    scores = embeddings @ query_norm

    def _len_factor(tok: int, pivot: int = 16) -> float:
        """Downweight extremely short chunks (which often score spuriously high).

        The embedding model is quite good cross-lingually, but very short/generic
        chunks like "I", "PREFACE", or "Page 2" can dominate the top-k purely by
        vector-space accidents. This gently penalizes those without harming
        sentence-length quotes.
        """
        if tok <= 0:
            return 0.0
        if tok >= pivot:
            return 1.0
        return (tok / pivot) ** 0.5

    # Overfetch, apply a short-chunk penalty, then rerank.
    cand_k = min(len(chunk_ids), max(limit * 20, 200))
    top_indices = np.argsort(scores)[::-1][:cand_k]

    scored: list[tuple[float, int, dict]] = []  # (adjusted_score, idx, chunk_row)
    for idx in top_indices:
        chunk_id = chunk_ids[idx]
        chunk = db.get_chunk_by_id(chunk_id)
        if chunk is None:
            continue
        tok = int(chunk.get("token_count") or 0)
        adj = float(scores[idx]) * _len_factor(tok)
        scored.append((adj, idx, chunk))

    scored.sort(key=lambda t: t[0], reverse=True)
    keep = scored[:limit]

    results: list[SearchResult] = []
    for _adj, idx, chunk in keep:
        file_rec = db.get_file_by_id(chunk["file_id"])
        results.append(
            SearchResult(
                chunk_id=chunk["chunk_id"],
                file_path=file_rec.path if file_rec else "",
                start_line=chunk["start_line"],
                end_line=chunk["end_line"],
                text=chunk["text"],
                scale=chunk["scale"],
                coarse_group_id=chunk["coarse_group_id"],
                dense_score=float(scores[idx]),
                final_score=float(scores[idx]),
            )
        )

    return results


def reciprocal_rank_fusion(
    *ranked_lists: list[SearchResult],
    k: int = 60,
) -> list[SearchResult]:
    """Reciprocal Rank Fusion across multiple ranked lists.

    RRF score = Σ 1/(k + rank_i) for each list where the item appears.
    k=60 is the standard default from Cormack et al.
    """
    fused: dict[int, SearchResult] = {}
    rrf_scores: dict[int, float] = {}

    def _merge_scores(dst: SearchResult, src: SearchResult) -> None:
        if src.bm25_score:
            if not dst.bm25_score or src.bm25_score < dst.bm25_score:
                dst.bm25_score = src.bm25_score
        if src.dense_score:
            if not dst.dense_score or src.dense_score > dst.dense_score:
                dst.dense_score = src.dense_score
        if src.li_score:
            if not dst.li_score or src.li_score > dst.li_score:
                dst.li_score = src.li_score

    for ranked_list in ranked_lists:
        for rank, result in enumerate(ranked_list):
            rrf_score = 1.0 / (k + rank + 1)  # rank is 0-indexed
            if result.chunk_id not in fused:
                fused[result.chunk_id] = result
                rrf_scores[result.chunk_id] = 0.0
            else:
                _merge_scores(fused[result.chunk_id], result)
            rrf_scores[result.chunk_id] += rrf_score

    # Update scores and sort
    for chunk_id, result in fused.items():
        result.rrf_score = rrf_scores[chunk_id]
        result.final_score = rrf_scores[chunk_id]

    return sorted(fused.values(), key=lambda r: r.rrf_score, reverse=True)


def deduplicate_results(
    results: list[SearchResult],
    overlap_threshold: float = 0.5,
) -> list[SearchResult]:
    """Remove results with high line-range overlap.

    Keeps the higher-scoring result when two results from the same file
    have > overlap_threshold fraction of overlapping lines.
    """
    kept: list[SearchResult] = []
    for r in results:
        dominated = False
        for existing in kept:
            if r.file_path != existing.file_path:
                continue
            # Compute line overlap
            overlap_start = max(r.start_line, existing.start_line)
            overlap_end = min(r.end_line, existing.end_line)
            if overlap_start > overlap_end:
                continue
            overlap_lines = overlap_end - overlap_start + 1
            r_lines = r.end_line - r.start_line + 1
            if r_lines > 0 and overlap_lines / r_lines > overlap_threshold:
                dominated = True
                break
        if not dominated:
            kept.append(r)
    return kept


def mmr_diversify(
    results: list[SearchResult],
    lambda_param: float = 0.7,
    limit: int = 10,
) -> list[SearchResult]:
    """Maximal Marginal Relevance diversification.

    Balances relevance (final_score) with diversity (line-range distance
    from already-selected results).
    """
    if len(results) <= limit:
        return results

    selected: list[SearchResult] = []
    candidates = list(results)

    while len(selected) < limit and candidates:
        if not selected:
            # First pick: highest score
            best_idx = 0
        else:
            best_score = -float("inf")
            best_idx = 0
            for i, cand in enumerate(candidates):
                relevance = cand.final_score
                # Max similarity to any selected (based on line proximity)
                max_sim = 0.0
                for sel in selected:
                    if cand.file_path == sel.file_path:
                        overlap_start = max(cand.start_line, sel.start_line)
                        overlap_end = min(cand.end_line, sel.end_line)
                        if overlap_start <= overlap_end:
                            cand_lines = cand.end_line - cand.start_line + 1
                            sim = (overlap_end - overlap_start + 1) / max(cand_lines, 1)
                            max_sim = max(max_sim, sim)
                mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

        selected.append(candidates.pop(best_idx))

    return selected


def populate_fts_folded(db: ZeteoDB) -> int:
    """Populate the folded column in FTS for all chunks."""
    conn = db.connect()
    rows = conn.execute("SELECT chunk_id, text FROM chunks").fetchall()
    count = 0
    for row in rows:
        folded = fold_diacritics(row["text"])
        db.update_fts_folded(row["chunk_id"], folded)
        count += 1
    return count


def populate_fts_folded_missing(db: ZeteoDB) -> int:
    """Populate the folded column in FTS only for chunks that still have folded=''."""
    conn = db.connect()
    rows = conn.execute(
        """
        SELECT chunks.chunk_id, chunks.text
        FROM chunks
        JOIN chunks_fts ON chunks_fts.rowid = chunks.chunk_id
        WHERE chunks_fts.folded = ''
        """
    ).fetchall()
    count = 0
    for row in rows:
        folded = fold_diacritics(row["text"])
        db.update_fts_folded(row["chunk_id"], folded)
        count += 1
    return count
