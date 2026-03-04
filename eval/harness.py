#!/usr/bin/env python3
"""Evaluation harness: runs gold.jsonl queries through the search pipeline
and computes Recall@k, MRR, and nDCG.

Usage:
    uv run python eval/harness.py path/to/corpus [--mode bm25|hybrid|full] [--k 10]
    uv run python eval/harness.py path/to/corpus --ensure-index
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import click


def _is_hit(r_start: int, r_end: int, exp_start: int, exp_end: int,
            min_overlap: float = 0.3) -> bool:
    """Check whether a result range meaningfully overlaps an expected range.

    Requires the overlap to cover at least min_overlap of the expected range.
    This prevents coarse chunks spanning hundreds of lines from counting as
    hits on a small expected range with just 1-line overlap.
    """
    overlap_start = max(r_start, exp_start)
    overlap_end = min(r_end, exp_end)
    if overlap_start > overlap_end:
        return False
    overlap = overlap_end - overlap_start + 1
    exp_size = exp_end - exp_start + 1
    res_size = r_end - r_start + 1
    # Use the smaller range as the denominator so micro-chunks that capture the
    # exact anchor line(s) count as hits even when the gold range includes extra
    # surrounding context. Still blocks huge chunks matching by accident.
    denom = min(exp_size, res_size)
    return overlap / denom >= min_overlap


def recall_at_k(expected_ranges: list[tuple[int, int]], results: list[dict], k: int) -> float:
    """Compute Recall@k: fraction of expected line ranges hit by top-k results."""
    if not expected_ranges:
        return 0.0

    hits = 0
    top_k = results[:k]
    for exp_start, exp_end in expected_ranges:
        for r in top_k:
            if _is_hit(r["start_line"], r["end_line"], exp_start, exp_end):
                hits += 1
                break
    return hits / len(expected_ranges)


def mrr(expected_ranges: list[tuple[int, int]], results: list[dict]) -> float:
    """Mean Reciprocal Rank: 1/rank of first relevant result."""
    for rank, r in enumerate(results, 1):
        for exp_start, exp_end in expected_ranges:
            if _is_hit(r["start_line"], r["end_line"], exp_start, exp_end):
                return 1.0 / rank
    return 0.0


def ndcg_at_k(expected_ranges: list[tuple[int, int]], results: list[dict], k: int) -> float:
    """Normalized Discounted Cumulative Gain @ k."""
    def dcg(relevances: list[float]) -> float:
        return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))

    top_k = results[:k]
    # Treat each expected range as a single "relevant item". Multiple retrieved
    # chunks can overlap the same expected range (especially with overlapping
    # chunking), but we only want to award credit once per expected range.
    remaining = list(expected_ranges)
    gains: list[float] = []
    for r in top_k:
        hit_idx = None
        for i, (exp_start, exp_end) in enumerate(remaining):
            if _is_hit(r["start_line"], r["end_line"], exp_start, exp_end):
                hit_idx = i
                break
        if hit_idx is None:
            gains.append(0.0)
        else:
            gains.append(1.0)
            remaining.pop(hit_idx)

    actual_dcg = dcg(gains)
    n_relevant = len(expected_ranges)
    ideal_gains = [1.0] * min(n_relevant, k) + [0.0] * max(0, k - n_relevant)
    ideal_dcg = dcg(ideal_gains)

    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


def load_gold(gold_path: Path) -> list[dict]:
    entries: list[dict] = []
    for line in gold_path.read_text().strip().split("\n"):
        if not line.strip():
            continue
        entries.append(json.loads(line))
    return entries


def filter_gold_to_index(entries: list[dict], indexed_files: set[str]) -> tuple[list[dict], set[str]]:
    applicable: list[dict] = []
    skipped_files: set[str] = set()
    for entry in entries:
        entry_file = entry.get("file", "")
        if entry_file and entry_file not in indexed_files:
            skipped_files.add(entry_file)
            continue
        applicable.append(entry)
    return applicable, skipped_files


def evaluate_gold(
    db,
    entries: list[dict],
    *,
    mode: str,
    top_k: int,
    candidates: int,
    ensure_embeddings: bool,
    bm25_scales: tuple[str, ...] = ("micro",),
    dense_scales: tuple[str, ...] = ("micro",),
    prev_results: dict | None = None,
    verbose: bool = False,
    printer=None,
) -> tuple[dict, dict[str, list[float]], list[float], list[float], list[float], dict[str, dict[str, list[float]]]]:
    """Evaluate the gold queries against an already-open DB.

    Returns:
      - per_query_results: dict keyed by entry id
      - timings_by_stage: dict[str, list[float]]
      - all_recall, all_mrr, all_ndcg: dicts with a single key "all" mapping to lists
      - per_tag: dict[tag -> {"recall": [...], "mrr": [...], "ndcg": [...]}]
    """
    from zeteo.pipeline import SearchConfig, run_search

    if printer is None:
        printer = lambda *_args, **_kwargs: None  # noqa: E731

    prev_results = prev_results or {}

    all_recall: list[float] = []
    all_mrr: list[float] = []
    all_ndcg: list[float] = []
    per_tag: dict[str, dict[str, list[float]]] = {}
    per_query_results: dict = {}
    timings_by_stage: dict[str, list[float]] = {}

    def _add_timing(stage: str, value: float) -> None:
        timings_by_stage.setdefault(stage, []).append(float(value))

    for entry in entries:
        query = entry["query"]
        expected = [tuple(r) for r in entry["expect_lines"]]
        tags = entry.get("tags", [])
        entry_file = entry.get("file", "")

        def _to_dicts(result_list):
            dicts = []
            for r in result_list:
                d = {"start_line": r.start_line, "end_line": r.end_line, "file": Path(r.file_path).name}
                dicts.append(d)
            # Filter to correct file if specified in gold entry
            if entry_file:
                dicts = [d for d in dicts if d["file"] == entry_file]
            return dicts

        config = SearchConfig(
            strategies=("folded",),
            bm25_scales=bm25_scales,
            dense_scales=dense_scales,
            base_candidates=candidates,
            use_bm25=True,
            use_dense=mode in ("hybrid", "full"),
            use_li=mode == "full",
            li_fallback=mode == "hybrid",
            ensure_folded=False,
            ensure_embeddings=ensure_embeddings,
            dedup=True,
            diversify=False,
            limit=None,
        )
        results, info = run_search(db, query, config)
        results_dicts = _to_dicts(results)
        for stage, value in info.timings_sec.items():
            _add_timing(stage, float(value))

        r_at_k = recall_at_k(expected, results_dicts, top_k)
        mrr_val = mrr(expected, results_dicts)
        ndcg_val = ndcg_at_k(expected, results_dicts, top_k)

        all_recall.append(r_at_k)
        all_mrr.append(mrr_val)
        all_ndcg.append(ndcg_val)

        for tag in tags:
            tag_metrics = per_tag.setdefault(tag, {"recall": [], "mrr": [], "ndcg": []})
            tag_metrics["recall"].append(r_at_k)
            tag_metrics["mrr"].append(mrr_val)
            tag_metrics["ndcg"].append(ndcg_val)

        entry_id = entry["id"]
        per_query_results[entry_id] = {
            "recall": r_at_k, "mrr": mrr_val, "ndcg": ndcg_val,
            "candidate_limit": info.candidate_limit,
            "timings_sec": info.timings_sec,
            "counts": info.counts,
            "backfills": info.backfills,
            "errors": info.errors,
        }

        if verbose:
            status = "HIT" if r_at_k > 0 else "MISS"
            delta = ""
            if entry_id in prev_results:
                prev_r = prev_results[entry_id].get("recall", 0)
                diff = r_at_k - prev_r
                if diff != 0:
                    delta = f"  ({'+' if diff > 0 else ''}{diff:.2f})"
            printer(f"  [{status}] {entry_id}: R@{top_k}={r_at_k:.2f}  MRR={mrr_val:.2f}  nDCG={ndcg_val:.2f}{delta}")

    return per_query_results, timings_by_stage, all_recall, all_mrr, all_ndcg, per_tag


@click.command()
@click.argument("corpus_path", type=click.Path(exists=True))
@click.option("--index-dir", default=None, type=click.Path(), help="Override where the index is stored.")
@click.option("--ensure-index/--no-ensure-index", default=True, help="Build/rebuild the index as needed before eval.")
@click.option("--rebuild-index", is_flag=True, help="Delete and rebuild the index before eval.")
@click.option("--gold", default="eval/gold.jsonl", help="Path to gold.jsonl")
@click.option("--mode", default="bm25", type=click.Choice(["bm25", "hybrid", "full"]))
@click.option("-k", "--top-k", default=10)
@click.option("--candidates", default=200)
@click.option("--no-ensure-embeddings", is_flag=True, help="Disable embedding backfill during eval (hybrid/full).")
@click.option("--timings", "show_timings", is_flag=True, help="Print per-stage timing summary.")
@click.option("--min-recall", default=0.0, type=float, help="Exit with code 1 if avg Recall@k < this.")
@click.option("--save", "save_path", default=None, type=click.Path(), help="Save per-query results to JSON.")
@click.option("--compare", "compare_path", default=None, type=click.Path(exists=True), help="Compare against a previous results file.")
@click.option("--verbose", is_flag=True)
def main(corpus_path, index_dir, ensure_index, rebuild_index, gold, mode, top_k, candidates, no_ensure_embeddings, show_timings, min_recall, save_path, compare_path, verbose):
    """Run evaluation harness against the gold set."""
    import shutil

    from zeteo.index import IndexManager
    from zeteo.indexing import expected_dense_model_id, ensure_index as ensure_index_fn, index_issue

    corpus = Path(corpus_path).resolve()
    idx_dir = Path(index_dir).resolve() if index_dir else None

    if rebuild_index:
        tmp = IndexManager(corpus, index_dir=idx_dir)
        tmp.db.close()
        shutil.rmtree(tmp.index_dir, ignore_errors=True)

    embeddings = mode in ("hybrid", "full")

    def _report(msg: str, err: bool = False) -> None:
        if verbose or err:
            click.echo(msg, err=err)

    if ensure_index:
        mgr = ensure_index_fn(
            corpus,
            index_dir=idx_dir,
            embeddings=embeddings,
            embed_scales=("micro",),
            allow_incremental=True,
            reporter=_report,
        )
    else:
        mgr = IndexManager(corpus, index_dir=idx_dir)
        if not mgr.index_dir.exists():
            click.echo("Index not found. Use --ensure-index or run `zeteo index` first.", err=True)
            sys.exit(1)
        issue = index_issue(
            mgr,
            dense_model_id=expected_dense_model_id() if embeddings else None,
            # When the user explicitly opts out of ensure_index, don't reject a
            # perfectly usable index just because it was built with different
            # chunking parameters or a different chunker (this harness is used
            # for comparing those designs).
            chunking_config=None,
            chunker=None,
            require_micro=True,
        )
        if issue is not None:
            click.echo(f"Index format is outdated ({issue}). Use --ensure-index or run `zeteo rebuild` first.", err=True)
            sys.exit(1)

    # Load gold set
    gold_path = Path(gold)
    entries = load_gold(gold_path)

    # Determine which files are in the index and filter gold accordingly.
    indexed_files = {Path(f.path).name for f in mgr.db.list_files()}
    applicable, skipped_files = filter_gold_to_index(entries, indexed_files)

    if skipped_files:
        click.echo(f"Skipping {len(entries) - len(applicable)} entries (files not indexed: {', '.join(sorted(skipped_files))})")

    click.echo(f"Evaluating {len(applicable)} queries (mode={mode}, k={top_k})")
    click.echo(f"Index: {mgr.index_dir}\n")

    # Load previous results for comparison
    prev_results = {}
    if compare_path:
        prev_results = json.loads(Path(compare_path).read_text())

    per_query_results, timings_by_stage, all_recall, all_mrr, all_ndcg, per_tag = evaluate_gold(
        mgr.db,
        applicable,
        mode=mode,
        top_k=top_k,
        candidates=candidates,
        ensure_embeddings=not no_ensure_embeddings,
        prev_results=prev_results,
        verbose=verbose,
        printer=click.echo,
    )

    # Summary
    n = len(applicable)
    avg_recall = sum(all_recall) / n if n else 0
    avg_mrr = sum(all_mrr) / n if n else 0
    avg_ndcg = sum(all_ndcg) / n if n else 0

    click.echo(f"\n{'='*50}")
    click.echo(f"Results ({n} queries, mode={mode}, k={top_k}):")
    click.echo(f"  Recall@{top_k}: {avg_recall:.3f}")
    click.echo(f"  MRR:           {avg_mrr:.3f}")
    click.echo(f"  nDCG@{top_k}:  {avg_ndcg:.3f}")
    if "total" in timings_by_stage:
        totals = sorted(timings_by_stage["total"])
        p50 = totals[int(0.50 * (len(totals) - 1))]
        p95 = totals[int(0.95 * (len(totals) - 1))]
        avg_t = sum(totals) / len(totals)
        click.echo(f"  Query time:    avg={avg_t:.3f}s  p50={p50:.3f}s  p95={p95:.3f}s")

    if show_timings and timings_by_stage:
        def _pct(values: list[float], pct: float) -> float:
            if not values:
                return 0.0
            vs = sorted(values)
            idx = int(pct * (len(vs) - 1))
            return float(vs[idx])

        stage_order = [
            "bm25",
            "dense_query_embed",
            "dense_retrieve",
            "fusion_rrf",
            "rerank_li",
            "dedup",
            "mmr",
            "total",
        ]
        stages = stage_order + sorted(set(timings_by_stage) - set(stage_order))
        click.echo("\nTiming by stage (seconds):")
        for stage in stages:
            vals = timings_by_stage.get(stage, [])
            if not vals:
                continue
            avg_s = sum(vals) / len(vals)
            p50_s = _pct(vals, 0.50)
            p95_s = _pct(vals, 0.95)
            click.echo(f"  {stage:<16} avg={avg_s:.4f}  p50={p50_s:.4f}  p95={p95_s:.4f}  n={len(vals)}")

    if per_tag:
        click.echo(f"\nPer-tag metrics:")
        for tag, metrics in sorted(per_tag.items()):
            n_tag = len(metrics["recall"])
            r = sum(metrics["recall"]) / n_tag
            m = sum(metrics["mrr"]) / n_tag
            nd = sum(metrics["ndcg"]) / n_tag
            click.echo(f"  {tag} ({n_tag}q): R@{top_k}={r:.3f}  MRR={m:.3f}  nDCG={nd:.3f}")

    # Save results
    if save_path:
        Path(save_path).write_text(json.dumps(per_query_results, indent=2) + "\n")
        click.echo(f"\nSaved per-query results to {save_path}")

    # Compare with previous
    if compare_path and prev_results:
        click.echo(f"\nDelta vs {compare_path}:")
        for qid in sorted(set(per_query_results) | set(prev_results)):
            cur = per_query_results.get(qid, {})
            prev = prev_results.get(qid, {})
            cur_r = cur.get("recall", 0)
            prev_r = prev.get("recall", 0)
            diff = cur_r - prev_r
            if diff != 0:
                click.echo(f"  {qid}: {prev_r:.2f} -> {cur_r:.2f} ({'+' if diff > 0 else ''}{diff:.2f})")

    mgr.db.close()

    if min_recall > 0 and avg_recall < min_recall:
        click.echo(f"\nFAIL: avg Recall@{top_k} ({avg_recall:.3f}) < threshold ({min_recall:.3f})", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
