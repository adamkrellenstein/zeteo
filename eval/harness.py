#!/usr/bin/env python3
"""Evaluation harness: runs gold.jsonl queries through the search pipeline
and computes Recall@k, MRR, and nDCG.

Usage:
    uv run python eval/harness.py path/to/corpus [--mode bm25|hybrid|full] [--k 10]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import click


def recall_at_k(expected_ranges: list[tuple[int, int]], results: list[dict], k: int) -> float:
    """Compute Recall@k: fraction of expected line ranges hit by top-k results."""
    if not expected_ranges:
        return 0.0

    hits = 0
    top_k = results[:k]
    for exp_start, exp_end in expected_ranges:
        for r in top_k:
            r_start = r["start_line"]
            r_end = r["end_line"]
            # Check for overlap
            if r_start <= exp_end and r_end >= exp_start:
                hits += 1
                break
    return hits / len(expected_ranges)


def mrr(expected_ranges: list[tuple[int, int]], results: list[dict]) -> float:
    """Mean Reciprocal Rank: 1/rank of first relevant result."""
    for rank, r in enumerate(results, 1):
        r_start = r["start_line"]
        r_end = r["end_line"]
        for exp_start, exp_end in expected_ranges:
            if r_start <= exp_end and r_end >= exp_start:
                return 1.0 / rank
    return 0.0


def ndcg_at_k(expected_ranges: list[tuple[int, int]], results: list[dict], k: int) -> float:
    """Normalized Discounted Cumulative Gain @ k."""
    def dcg(relevances: list[float]) -> float:
        return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))

    top_k = results[:k]
    gains = []
    for r in top_k:
        r_start = r["start_line"]
        r_end = r["end_line"]
        relevant = any(
            r_start <= exp_end and r_end >= exp_start
            for exp_start, exp_end in expected_ranges
        )
        gains.append(1.0 if relevant else 0.0)

    actual_dcg = dcg(gains)
    ideal_gains = sorted(gains, reverse=True)
    # Ideal: all expected ranges found first
    n_relevant = len(expected_ranges)
    ideal_gains = [1.0] * min(n_relevant, k) + [0.0] * max(0, k - n_relevant)
    ideal_dcg = dcg(ideal_gains)

    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


@click.command()
@click.argument("corpus_path", type=click.Path(exists=True))
@click.option("--gold", default="eval/gold.jsonl", help="Path to gold.jsonl")
@click.option("--mode", default="bm25", type=click.Choice(["bm25", "hybrid", "full"]))
@click.option("-k", "--top-k", default=10)
@click.option("--candidates", default=100)
@click.option("--verbose", is_flag=True)
def main(corpus_path, gold, mode, top_k, candidates, verbose):
    """Run evaluation harness against the gold set."""
    from zeteo.db import ZeteoDB
    from zeteo.index import IndexManager
    from zeteo.search import (
        search_bm25,
        search_dense,
        reciprocal_rank_fusion,
        deduplicate_results,
    )

    corpus = Path(corpus_path).resolve()
    mgr = IndexManager(corpus)

    if not mgr.index_dir.exists():
        click.echo("Index not found. Run `zeteo index` first.", err=True)
        sys.exit(1)

    # Load gold set
    gold_path = Path(gold)
    entries = []
    for line in gold_path.read_text().strip().split("\n"):
        entries.append(json.loads(line))

    click.echo(f"Evaluating {len(entries)} queries (mode={mode}, k={top_k})")
    click.echo(f"Index: {mgr.index_dir}\n")

    # Track metrics
    all_recall = []
    all_mrr = []
    all_ndcg = []
    per_tag: dict[str, list[float]] = {}

    for entry in entries:
        query = entry["query"]
        expected = [tuple(r) for r in entry["expect_lines"]]
        tags = entry.get("tags", [])

        # Run search based on mode
        ranked_lists = []

        if mode in ("bm25", "hybrid", "full"):
            for scale in ("fine", "coarse"):
                bm25_results = search_bm25(
                    mgr.db, query, strategies=["folded"], limit=candidates, scale=scale
                )
                if bm25_results:
                    ranked_lists.append(bm25_results)

        if mode in ("hybrid", "full"):
            try:
                from zeteo.embed import get_query_embedding

                q_emb = get_query_embedding(query)
                for scale in ("fine", "coarse"):
                    dense_results = search_dense(
                        mgr.db, q_emb, limit=candidates, scale=scale
                    )
                    if dense_results:
                        ranked_lists.append(dense_results)
            except Exception as e:
                if verbose:
                    click.echo(f"  Dense unavailable: {e}", err=True)

        if not ranked_lists:
            results_dicts = []
        elif len(ranked_lists) > 1:
            fused = reciprocal_rank_fusion(*ranked_lists)
            fused = deduplicate_results(fused)
            results_dicts = [
                {"start_line": r.start_line, "end_line": r.end_line} for r in fused
            ]
        else:
            fused = deduplicate_results(ranked_lists[0])
            results_dicts = [
                {"start_line": r.start_line, "end_line": r.end_line} for r in fused
            ]

        # Full mode: LI reranking
        if mode == "full" and ranked_lists:
            try:
                from zeteo.rerank import rerank_late_interaction

                all_fused = reciprocal_rank_fusion(*ranked_lists) if len(ranked_lists) > 1 else ranked_lists[0]
                reranked = rerank_late_interaction(all_fused[:candidates], query, mgr.db)
                results_dicts = [
                    {"start_line": r.start_line, "end_line": r.end_line} for r in reranked
                ]
            except Exception as e:
                if verbose:
                    click.echo(f"  LI unavailable: {e}", err=True)

        r_at_k = recall_at_k(expected, results_dicts, top_k)
        mrr_val = mrr(expected, results_dicts)
        ndcg_val = ndcg_at_k(expected, results_dicts, top_k)

        all_recall.append(r_at_k)
        all_mrr.append(mrr_val)
        all_ndcg.append(ndcg_val)

        for tag in tags:
            per_tag.setdefault(tag, []).append(r_at_k)

        if verbose:
            status = "HIT" if r_at_k > 0 else "MISS"
            click.echo(f"  [{status}] {entry['id']}: R@{top_k}={r_at_k:.2f}  MRR={mrr_val:.2f}  nDCG={ndcg_val:.2f}")

    # Summary
    n = len(entries)
    click.echo(f"\n{'='*50}")
    click.echo(f"Results ({n} queries, mode={mode}, k={top_k}):")
    click.echo(f"  Recall@{top_k}: {sum(all_recall)/n:.3f}")
    click.echo(f"  MRR:           {sum(all_mrr)/n:.3f}")
    click.echo(f"  nDCG@{top_k}:  {sum(all_ndcg)/n:.3f}")

    if per_tag:
        click.echo(f"\nPer-tag Recall@{top_k}:")
        for tag, vals in sorted(per_tag.items()):
            click.echo(f"  {tag}: {sum(vals)/len(vals):.3f} ({len(vals)} queries)")

    mgr.db.close()


if __name__ == "__main__":
    main()
