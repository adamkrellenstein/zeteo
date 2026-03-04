#!/usr/bin/env python3
"""Inspect a single gold query under a given profile.

This is the qualitative companion to `eval/sweep.py`: it prints the ranked
results with merged context (including `>` vs `~` markers) so you can see why a
profile is succeeding or failing.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import click

from harness import load_gold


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


def _is_hit(r_start: int, r_end: int, exp_start: int, exp_end: int, min_overlap: float = 0.3) -> bool:
    overlap_start = max(r_start, exp_start)
    overlap_end = min(r_end, exp_end)
    if overlap_start > overlap_end:
        return False
    overlap = overlap_end - overlap_start + 1
    exp_size = exp_end - exp_start + 1
    res_size = r_end - r_start + 1
    denom = min(exp_size, res_size)
    return overlap / denom >= min_overlap


@click.command()
@click.argument("corpus_path", type=click.Path(exists=True))
@click.argument("gold_id")
@click.option("--gold", "gold_path", default="eval/gold.jsonl", type=click.Path(exists=True))
@click.option("--profiles", "profiles_path", default="eval/profiles.json", type=click.Path(exists=True))
@click.option("--profile", "profile_name", default="bge-m3", help="Profile name from the profiles JSON.")
@click.option("--index-root", default="eval/.indexes", type=click.Path())
@click.option("--rebuild-index", is_flag=True, help="Force rebuild (delete) the profile index before running.")
@click.option("-k", "--top-k", default=None, type=int, help="Override profile top_k.")
@click.option("--candidates", default=None, type=int, help="Override profile candidate count.")
@click.option("--context-lines", default=5, type=int)
@click.option("--color", type=click.Choice(["auto", "always", "never"]), default="auto")
@click.option("-v", "--verbose", is_flag=True)
def main(
    corpus_path: str,
    gold_id: str,
    gold_path: str,
    profiles_path: str,
    profile_name: str,
    index_root: str,
    rebuild_index: bool,
    top_k: int | None,
    candidates: int | None,
    context_lines: int,
    color: str,
    verbose: bool,
) -> None:
    from zeteo.chunker import ChunkingConfig
    from zeteo.indexing import ensure_index
    from zeteo.pipeline import SearchConfig, run_search
    from zeteo.cli import _cluster_overlapping_display_windows, _format_cluster_context, _format_result

    corpus = Path(corpus_path).resolve()
    entries = load_gold(Path(gold_path))
    entry = next((e for e in entries if e.get("id") == gold_id), None)
    if entry is None:
        raise click.ClickException(f"gold id not found: {gold_id}")

    profiles = json.loads(Path(profiles_path).read_text())
    if not isinstance(profiles, list):
        raise click.ClickException("profiles must be a JSON array")
    profile = next((p for p in profiles if p.get("name") == profile_name), None)
    if profile is None:
        raise click.ClickException(f"profile not found: {profile_name}")

    mode = str(profile.get("mode", "hybrid"))
    if mode not in ("bm25", "hybrid", "full"):
        raise click.ClickException(f"Profile {profile_name!r}: invalid mode {mode!r}")
    chunker = str(profile.get("chunker", "adaptive"))
    bm25_scales = tuple(profile.get("bm25_scales") or ("micro",))
    dense_scales = tuple(profile.get("dense_scales") or ("micro",))

    base_candidates = int(profile.get("candidates", 200))
    if candidates is not None:
        base_candidates = int(candidates)
    k = int(profile.get("top_k", 10))
    if top_k is not None:
        k = int(top_k)

    dense_model = profile.get("dense_model")
    if dense_model:
        os.environ["ZETEO_DENSE_MODEL"] = str(dense_model)
    else:
        os.environ.pop("ZETEO_DENSE_MODEL", None)

    chunking_cfg = ChunkingConfig()
    overrides = profile.get("chunking") or {}
    if not isinstance(overrides, dict):
        raise click.ClickException(f"Profile {profile_name!r}: chunking must be an object")
    _apply_chunking_overrides(chunking_cfg, overrides)

    idx_dir = _profile_index_dir(Path(index_root).resolve(), corpus, profile_name)
    if rebuild_index and idx_dir.exists():
        import shutil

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

    query = entry["query"]
    expected = [tuple(r) for r in entry.get("expect_lines", [])]

    click.echo(f"Profile: {profile_name}  mode={mode}  dense_model={os.environ.get('ZETEO_DENSE_MODEL')!r}")
    click.echo(f"Query:   {query!r}")
    if expected:
        click.echo(f"Expect:  {expected}")
    click.echo(f"Index:   {mgr.index_dir}\n")

    config = SearchConfig(
        strategies=("folded",),
        bm25_scales=bm25_scales,
        dense_scales=dense_scales,
        base_candidates=base_candidates,
        use_bm25=True,
        use_dense=mode in ("hybrid", "full"),
        use_li=mode == "full",
        li_fallback=mode == "hybrid",
        ensure_folded=True,
        ensure_embeddings=True,
        dedup=True,
        diversify=True,
        limit=k,
    )
    results, info = run_search(mgr.db, query, config)
    if not results:
        click.echo("No results.")
        if info.errors:
            click.echo(f"Errors: {info.errors}")
        mgr.db.close()
        return

    # Quick hit check for expected ranges (top-k only).
    if expected:
        top = results[:k]
        found = 0
        for exp_start, exp_end in expected:
            if any(_is_hit(r.start_line, r.end_line, exp_start, exp_end) for r in top):
                found += 1
        click.echo(f"Hit expected ranges in top-{k}: {found}/{len(expected)}\n")

    use_color = color == "always" or (color == "auto" and sys.stdout.isatty())
    clusters = _cluster_overlapping_display_windows(results, context=context_lines) if context_lines > 0 else []
    if context_lines <= 0:
        for i, r in enumerate(results):
            if i > 0:
                click.echo("")
            click.echo(_format_result(r, context=0, query=query, color=use_color))
    else:
        for i, c in enumerate(clusters):
            if i > 0:
                click.echo("")
            for r in c["results"]:
                click.echo(_format_result(r, context=0, query=query, color=use_color))
            ctx_lines = _format_cluster_context(
                c["file_path"],
                c["results"],
                c["win_start"],
                c["win_end"],
                query=query,
                color=use_color,
            )
            if ctx_lines:
                click.echo("")
                click.echo("\n".join(ctx_lines))

    if verbose:
        click.echo(f"\nTimings: {info.timings_sec}")
        click.echo(f"Counts:  {info.counts}")
        click.echo(f"Backfill:{info.backfills}")
        click.echo(f"Errors:  {info.errors}")

    mgr.db.close()


if __name__ == "__main__":
    main()
