#!/usr/bin/env python3
"""Profile-based evaluation sweeps.

This runs the same gold set across multiple "profiles" (dense model + chunking
config + retrieval mode) and prints a compact comparison table.

Usage:
  .venv/bin/python eval/sweep.py eval/corpus/ --profiles eval/profiles.json
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import click

from harness import evaluate_gold, filter_gold_to_index, load_gold


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_") or "profile"


def _profile_index_dir(index_root: Path, corpus: Path, profile_name: str) -> Path:
    index_root.mkdir(parents=True, exist_ok=True)
    return index_root / f".{_slug(corpus.name)}.{_slug(profile_name)}.zeteo"


def _apply_chunking_overrides(cfg, overrides: dict) -> None:
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f"Unknown chunking config field: {key}")
        setattr(cfg, key, value)


@click.command()
@click.argument("corpus_path", type=click.Path(exists=True))
@click.option("--profiles", "profiles_path", default="eval/profiles.json", type=click.Path(exists=True))
@click.option("--gold", "gold_path", default="eval/gold.jsonl", type=click.Path(exists=True))
@click.option("--index-root", default="eval/.indexes", type=click.Path())
@click.option("--rebuild-index", is_flag=True, help="Force rebuild (delete) profile indexes before running.")
@click.option("--only", default=None, help="Comma-separated profile names to run.")
@click.option("--save", "save_path", default=None, type=click.Path(), help="Write a JSON summary to this path.")
@click.option("--verbose", is_flag=True)
def main(corpus_path: str, profiles_path: str, gold_path: str, index_root: str, rebuild_index: bool, only: str | None, save_path: str | None, verbose: bool) -> None:
    from zeteo.chunker import ChunkingConfig
    from zeteo.indexing import ensure_index

    import shutil

    corpus = Path(corpus_path).resolve()
    index_root_path = Path(index_root).resolve()

    profiles = json.loads(Path(profiles_path).read_text())
    if not isinstance(profiles, list):
        raise click.ClickException("profiles must be a JSON array")

    only_set = None
    if only:
        only_set = {p.strip() for p in only.split(",") if p.strip()}

    entries = load_gold(Path(gold_path))

    summaries: dict[str, dict] = {}

    click.echo(f"Corpus: {corpus}")
    click.echo(f"Gold:   {gold_path}")
    click.echo(f"Index:  {index_root_path}\n")

    header = f"{'profile':<14}  {'mode':<6}  {'R@k':>6}  {'MRR':>6}  {'nDCG':>6}  {'t(avg)':>7}  {'xling R@k':>9}"
    click.echo(header)
    click.echo("-" * len(header))

    for profile in profiles:
        name = str(profile.get("name", "")).strip()
        if not name:
            raise click.ClickException("Each profile must have a non-empty 'name'")
        if only_set is not None and name not in only_set:
            continue

        mode = str(profile.get("mode", "hybrid"))
        if mode not in ("bm25", "hybrid", "full"):
            raise click.ClickException(f"Profile {name!r}: invalid mode {mode!r}")

        candidates = int(profile.get("candidates", 200))
        top_k = int(profile.get("top_k", 10))
        chunker = str(profile.get("chunker", "adaptive"))

        bm25_scales = tuple(profile.get("bm25_scales") or ("micro",))
        dense_scales = tuple(profile.get("dense_scales") or ("micro",))

        dense_model = profile.get("dense_model")
        if dense_model:
            os.environ["ZETEO_DENSE_MODEL"] = str(dense_model)
        else:
            os.environ.pop("ZETEO_DENSE_MODEL", None)

        chunking_cfg = ChunkingConfig()
        overrides = profile.get("chunking") or {}
        if not isinstance(overrides, dict):
            raise click.ClickException(f"Profile {name!r}: chunking must be an object")
        _apply_chunking_overrides(chunking_cfg, overrides)

        idx_dir = _profile_index_dir(index_root_path, corpus, name)
        if rebuild_index and idx_dir.exists():
            shutil.rmtree(idx_dir, ignore_errors=True)

        def _report(msg: str, err: bool = False) -> None:
            if verbose or err:
                click.echo(msg, err=err)

        embeddings = mode in ("hybrid", "full")
        mgr = ensure_index(
            corpus,
            index_dir=idx_dir,
            chunking_config=chunking_cfg,
            chunker=chunker,
            embeddings=embeddings,
            embed_scales=dense_scales if embeddings else ("micro",),
            allow_incremental=True,
            reporter=_report,
        )

        indexed_files = {Path(f.path).name for f in mgr.db.list_files()}
        applicable, _skipped = filter_gold_to_index(entries, indexed_files)

        per_query_results, timings_by_stage, all_recall, all_mrr, all_ndcg, per_tag = evaluate_gold(
            mgr.db,
            applicable,
            mode=mode,
            top_k=top_k,
            candidates=candidates,
            ensure_embeddings=False,
            bm25_scales=bm25_scales,
            dense_scales=dense_scales,
        )

        n = len(applicable)
        avg_r = sum(all_recall) / n if n else 0.0
        avg_mrr = sum(all_mrr) / n if n else 0.0
        avg_ndcg = sum(all_ndcg) / n if n else 0.0

        avg_t = None
        if "total" in timings_by_stage and timings_by_stage["total"]:
            ts = timings_by_stage["total"]
            avg_t = sum(ts) / len(ts)

        xling = per_tag.get("cross-lingual") or {}
        xling_r = None
        if xling.get("recall"):
            xling_r = sum(xling["recall"]) / len(xling["recall"])

        summaries[name] = {
            "mode": mode,
            "dense_model": os.environ.get("ZETEO_DENSE_MODEL"),
            "bm25_scales": list(bm25_scales),
            "dense_scales": list(dense_scales),
            "chunking": overrides,
            "n_queries": n,
            "recall_at_k": avg_r,
            "mrr": avg_mrr,
            "ndcg_at_k": avg_ndcg,
            "avg_query_time_sec": avg_t,
            "xling_recall_at_k": xling_r,
            "per_query": per_query_results,
        }

        t_str = f"{avg_t:.3f}s" if avg_t is not None else "   n/a"
        x_str = f"{xling_r:.3f}" if xling_r is not None else "   n/a"
        click.echo(f"{name:<14}  {mode:<6}  {avg_r:6.3f}  {avg_mrr:6.3f}  {avg_ndcg:6.3f}  {t_str:>7}  {x_str:>9}")

        mgr.db.close()

    if save_path:
        Path(save_path).write_text(json.dumps(summaries, indent=2) + "\n")
        click.echo(f"\nSaved sweep summary to {save_path}")


if __name__ == "__main__":
    main()
