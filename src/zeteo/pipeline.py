"""Shared search pipeline used by the CLI and eval harness."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from zeteo.db import ZeteoDB
from zeteo.search import (
    SearchResult,
    deduplicate_results,
    mmr_diversify,
    populate_fts_folded_missing,
    reciprocal_rank_fusion,
    search_bm25,
    search_dense,
)

log = logging.getLogger(__name__)


def candidate_budget(query: str, base: int, short_query_terms: int = 4, min_budget: int = 300) -> int:
    """Expand candidate pool for short queries to protect recall."""
    terms = re.findall(r"\w+", query, flags=re.UNICODE)
    if len(terms) <= short_query_terms:
        return max(base, min_budget)
    return base


def mode_defaults(mode: str) -> tuple[bool, bool, bool, int]:
    """Return default (no_bm25, no_dense, no_li, base_candidates) for a mode."""
    if mode == "fast":
        return False, True, True, 100
    if mode == "deep":
        return False, False, False, 300
    # balanced
    return False, False, True, 200


@dataclass(frozen=True)
class SearchConfig:
    strategies: Sequence[str] = ("folded",)
    bm25_scales: Sequence[str] = ("micro",)
    dense_scales: Sequence[str] = ("micro",)

    base_candidates: int = 200
    short_query_terms: int = 4
    min_candidates_short_query: int = 300

    use_bm25: bool = True
    use_dense: bool = True
    use_li: bool = False

    # Lightweight multilingual helper: when BM25 finds nothing (often because the
    # query language doesn't match the corpus language), rerank a small number of
    # dense candidates with the slow LI scorer.
    li_fallback: bool = False
    li_fallback_candidates: int = 30
    li_fallback_max_tokens: int = 256

    ensure_folded: bool = False
    ensure_embeddings: bool = True

    dedup: bool = True
    dedup_overlap_threshold: float = 0.5

    diversify: bool = True
    mmr_lambda: float = 0.7

    # Final trimming: if None, return full ranked list.
    limit: int | None = 10


@dataclass
class SearchRunInfo:
    candidate_limit: int
    timings_sec: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    backfills: dict[str, int] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def run_search(db: ZeteoDB, query: str, config: SearchConfig) -> tuple[list[SearchResult], SearchRunInfo]:
    t_total0 = time.perf_counter()

    cand_limit = candidate_budget(
        query,
        base=config.base_candidates,
        short_query_terms=config.short_query_terms,
        min_budget=config.min_candidates_short_query,
    )
    info = SearchRunInfo(candidate_limit=cand_limit)

    strategies = [s for s in config.strategies if s]
    bm25_scales = tuple(config.bm25_scales)
    dense_scales = tuple(config.dense_scales)

    if config.ensure_folded and "folded" in strategies:
        t0 = time.perf_counter()
        updated = populate_fts_folded_missing(db)
        info.timings_sec["fts_folded_backfill"] = time.perf_counter() - t0
        info.backfills["fts_folded_chunks"] = int(updated)

    ranked_lists: list[list[SearchResult]] = []
    ranked_kinds: list[str] = []

    # BM25 retrieval
    if config.use_bm25:
        t0 = time.perf_counter()
        bm25_total = 0
        for scale in bm25_scales:
            hits = search_bm25(db, query, strategies=strategies, limit=cand_limit, scale=scale)
            if hits:
                ranked_lists.append(hits)
                ranked_kinds.append("bm25")
                bm25_total += len(hits)
        info.timings_sec["bm25"] = time.perf_counter() - t0
        info.counts["bm25_hits"] = bm25_total

    # Dense retrieval (multilingual)
    dense_error: Exception | None = None
    if config.use_dense:
        try:
            from zeteo.embed import embed_missing_chunks, get_query_embedding

            t0 = time.perf_counter()
            q_emb = get_query_embedding(query)
            info.timings_sec["dense_query_embed"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            dense_total = 0
            embedded_total = 0
            for scale in dense_scales:
                hits = search_dense(db, q_emb, limit=cand_limit, scale=scale)
                if not hits and config.ensure_embeddings:
                    embedded = embed_missing_chunks(db, scales=(scale,))
                    embedded_total += int(embedded)
                    if embedded:
                        hits = search_dense(db, q_emb, limit=cand_limit, scale=scale)
                if hits:
                    ranked_lists.append(hits)
                    ranked_kinds.append("dense")
                    dense_total += len(hits)
            info.timings_sec["dense_retrieve"] = time.perf_counter() - t0
            info.counts["dense_hits"] = dense_total
            if embedded_total:
                info.backfills["embedded_chunks"] = embedded_total
        except (ImportError, Exception) as e:
            dense_error = e
            info.errors["dense"] = str(e)
            log.debug("Dense retrieval unavailable: %s", e)

    if not ranked_lists:
        if dense_error is not None:
            info.errors.setdefault("no_results", "dense_failed")
        else:
            info.errors.setdefault("no_results", "empty")
        info.timings_sec["total"] = time.perf_counter() - t_total0
        return [], info

    # Fusion
    if len(ranked_lists) > 1:
        t0 = time.perf_counter()
        fused = reciprocal_rank_fusion(*ranked_lists)
        info.timings_sec["fusion_rrf"] = time.perf_counter() - t0
    else:
        fused = ranked_lists[0]
        kind = ranked_kinds[0] if ranked_kinds else ""
        if kind == "bm25":
            for r in fused:
                r.final_score = -float(r.bm25_score)
        elif kind == "dense":
            for r in fused:
                r.final_score = float(r.dense_score)

    info.counts["fused"] = len(fused)

    # Late interaction reranking (explicit or fallback)
    terms = re.findall(r"\w+", query, flags=re.UNICODE)
    is_short_query = len(terms) <= int(config.short_query_terms)
    li_fallback = (
        (not config.use_li)
        and config.li_fallback
        and bool(fused)
        and bool(config.use_dense)
        and is_short_query
        and info.counts.get("bm25_hits", 0) == 0
    )
    if (config.use_li or li_fallback) and fused:
        try:
            from zeteo.rerank import rerank_late_interaction

            t0 = time.perf_counter()
            if li_fallback:
                n = max(1, min(int(config.li_fallback_candidates), cand_limit, len(fused)))
                fused = rerank_late_interaction(
                    fused[:n],
                    query,
                    db,
                    context_max_tokens=int(config.li_fallback_max_tokens),
                ) + fused[n:]
            else:
                fused = rerank_late_interaction(fused[:cand_limit], query, db) + fused[cand_limit:]
            info.timings_sec["rerank_li"] = time.perf_counter() - t0
        except (ImportError, Exception) as e:
            info.errors["li"] = str(e)
            log.debug("LI reranking unavailable: %s", e)

    # Post-processing
    if config.dedup:
        t0 = time.perf_counter()
        fused = deduplicate_results(fused, overlap_threshold=config.dedup_overlap_threshold)
        info.timings_sec["dedup"] = time.perf_counter() - t0
        info.counts["deduped"] = len(fused)

    if config.diversify:
        t0 = time.perf_counter()
        limit = config.limit if config.limit is not None else 10
        fused = mmr_diversify(fused, lambda_param=config.mmr_lambda, limit=limit)
        info.timings_sec["mmr"] = time.perf_counter() - t0
    elif config.limit is not None:
        fused = fused[: config.limit]

    info.counts["final"] = len(fused)
    info.timings_sec["total"] = time.perf_counter() - t_total0
    return fused, info
