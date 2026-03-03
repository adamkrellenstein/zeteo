"""CLI entry point for zeteo."""

from __future__ import annotations

import json as json_mod
import logging
import sys
from pathlib import Path

import click

from zeteo import __version__

log = logging.getLogger(__name__)

SUBCOMMANDS = {"search", "index", "status", "rebuild"}


class ZeteoGroup(click.Group):
    """Custom group that treats unrecognized first args as implicit search."""

    def parse_args(self, ctx, args):
        # If first arg isn't a known subcommand or flag, treat as implicit search
        if args and args[0] not in SUBCOMMANDS and not args[0].startswith("-"):
            args = ["search"] + args
        return super().parse_args(ctx, args)


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def _get_context_lines(file_path: str, start_line: int, end_line: int, context: int) -> list[str]:
    """Read original file lines with context around a hit."""
    try:
        lines = Path(file_path).read_text().splitlines()
    except OSError:
        return []
    ctx_start = max(0, start_line - 1 - context)
    ctx_end = min(len(lines), end_line + context)
    result = []
    for i in range(ctx_start, ctx_end):
        prefix = ">" if start_line - 1 <= i < end_line else " "
        result.append(f"{prefix} {i + 1:>6} | {lines[i]}")
    return result


def _format_result(r, context: int = 2) -> str:
    """Format a single search result for human display."""
    rel_path = r.file_path
    try:
        rel_path = str(Path(r.file_path).relative_to(Path.cwd()))
    except ValueError:
        pass

    parts = [f"{rel_path}:{r.start_line}-{r.end_line}"]

    scores = []
    if r.bm25_score:
        scores.append(f"bm25={r.bm25_score:.2f}")
    if r.dense_score:
        scores.append(f"dense={r.dense_score:.4f}")
    if r.rrf_score:
        scores.append(f"rrf={r.rrf_score:.4f}")
    if r.li_score:
        scores.append(f"li={r.li_score:.4f}")
    if scores:
        parts.append("  " + "  ".join(scores))

    if context > 0:
        ctx_lines = _get_context_lines(r.file_path, r.start_line, r.end_line, context)
        if ctx_lines:
            parts.append("")
            parts.extend(ctx_lines)

    return "\n".join(parts)


def _result_to_dict(r) -> dict:
    """Convert a search result to a JSON-serializable dict."""
    return {
        "file": r.file_path,
        "start_line": r.start_line,
        "end_line": r.end_line,
        "scale": r.scale,
        "scores": {
            "bm25": r.bm25_score,
            "dense": r.dense_score,
            "rrf": r.rrf_score,
            "li": r.li_score,
            "final": r.final_score,
        },
        "text": r.text[:500],
    }


@click.group(cls=ZeteoGroup)
@click.version_option(version=__version__)
def main():
    """zeteo — offline, cross-lingual search for text files.

    \b
    Usage:
      zeteo "query" path/to/file-or-dir
      zeteo search "query" path --k 30
      zeteo index path
      zeteo status path
      zeteo rebuild path
    """


@main.command()
@click.argument("query")
@click.argument("path", type=click.Path(exists=True))
@click.option("-k", "--top-k", default=10, help="Number of results to return.")
@click.option("--context-lines", default=2, help="Lines of context around each hit.")
@click.option("--json", "json_output", is_flag=True, help="Machine-readable JSON output.")
@click.option("--candidates", default=100, help="Candidates for LI reranking.")
@click.option("--expand", "strategies", default="folded", help="Comma-separated expansion strategies.")
@click.option("--no-bm25", is_flag=True, help="Disable BM25.")
@click.option("--no-dense", is_flag=True, help="Disable dense retrieval.")
@click.option("--no-li", is_flag=True, help="Disable late-interaction reranking.")
@click.option("--index-dir", type=click.Path(), default=None, help="Override index directory location.")
@click.option("-v", "--verbose", is_flag=True, help="Verbose logging.")
def search(query, path, top_k, context_lines, json_output, candidates, strategies, no_bm25, no_dense, no_li, index_dir, verbose):
    """Search indexed files for a query."""
    _setup_logging(verbose)
    from zeteo.index import IndexManager
    from zeteo.search import (
        search_bm25,
        search_dense,
        reciprocal_rank_fusion,
        deduplicate_results,
        mmr_diversify,
    )

    target = Path(path).resolve()
    idx_dir = Path(index_dir) if index_dir else None
    mgr = IndexManager(target, index_dir=idx_dir)

    if not mgr.index_dir.exists():
        click.echo("No index found. Building index...", err=True)
        _do_index(mgr)
    elif mgr.is_stale():
        click.echo("Index is stale. Updating...", err=True)
        mgr.ingest_incremental(
            progress_callback=lambda i, t, n: click.echo(f"  [{i+1}/{t}] {n}", err=True)
        )

    strategy_list = [s.strip() for s in strategies.split(",") if s.strip()]

    ranked_lists = []

    # BM25 across both scales
    if not no_bm25:
        for scale in ("fine", "coarse"):
            bm25_results = search_bm25(
                mgr.db, query, strategies=strategy_list, limit=candidates, scale=scale,
            )
            if bm25_results:
                ranked_lists.append(bm25_results)

    # Dense retrieval across both scales
    if not no_dense:
        try:
            from zeteo.embed import get_query_embedding

            q_emb = get_query_embedding(query)
            for scale in ("fine", "coarse"):
                dense_results = search_dense(mgr.db, q_emb, limit=candidates, scale=scale)
                if dense_results:
                    ranked_lists.append(dense_results)
        except (ImportError, Exception) as e:
            log.debug("Dense retrieval unavailable: %s", e)

    if not ranked_lists:
        click.echo("No results found.", err=True)
        mgr.db.close()
        return

    # RRF fusion
    if len(ranked_lists) > 1:
        fused = reciprocal_rank_fusion(*ranked_lists)
    else:
        fused = ranked_lists[0]

    # Late-interaction reranking
    if not no_li and len(fused) > 0:
        try:
            from zeteo.rerank import rerank_late_interaction

            fused = rerank_late_interaction(fused[:candidates], query, mgr.db)
        except (ImportError, Exception) as e:
            log.debug("LI reranking unavailable: %s", e)

    # Post-processing
    deduped = deduplicate_results(fused)
    diversified = mmr_diversify(deduped, limit=top_k)

    if json_output:
        output = [_result_to_dict(r) for r in diversified]
        click.echo(json_mod.dumps(output, indent=2))
    else:
        for i, r in enumerate(diversified):
            if i > 0:
                click.echo("")
            click.echo(_format_result(r, context=context_lines))

    mgr.db.close()


@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--index-dir", type=click.Path(), default=None, help="Override index directory location.")
@click.option("-v", "--verbose", is_flag=True)
def index(path, index_dir, verbose):
    """Build or update the index for a path."""
    _setup_logging(verbose)
    from zeteo.index import IndexManager

    target = Path(path).resolve()
    idx_dir = Path(index_dir) if index_dir else None
    mgr = IndexManager(target, index_dir=idx_dir)
    _do_index(mgr)
    mgr.db.close()


def _do_index(mgr: IndexManager) -> None:
    """Run the full indexing pipeline with progress output."""
    from tqdm import tqdm

    click.echo(f"Indexing {mgr.target}...")

    with tqdm(desc="Ingesting", unit="file") as pbar:
        def progress(i, total, name):
            pbar.total = total
            pbar.update(1)
            pbar.set_postfix_str(name[:40])

        result = mgr.ingest(progress_callback=progress)

    click.echo(f"  Files: {result['files']}")
    click.echo(f"  Fine chunks: {result['fine_chunks']}")
    click.echo(f"  Coarse chunks: {result['coarse_chunks']}")

    if result["errors"]:
        click.echo(f"  Errors: {len(result['errors'])}", err=True)
        for fpath, err in result["errors"]:
            click.echo(f"    {fpath}: {err}", err=True)

    # Populate FTS folded column
    from zeteo.search import populate_fts_folded

    click.echo("  Populating FTS folded index...")
    count = populate_fts_folded(mgr.db)
    click.echo(f"  Folded: {count} chunks")

    # Generate embeddings if available
    try:
        from zeteo.embed import embed_all_chunks

        click.echo("  Generating embeddings...")
        embedded = embed_all_chunks(mgr.db)
        click.echo(f"  Embedded: {embedded} chunks")
    except (ImportError, Exception) as e:
        click.echo(f"  Embeddings skipped: {e}", err=True)

    click.echo("Done.")


@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--index-dir", type=click.Path(), default=None, help="Override index directory location.")
def status(path, index_dir):
    """Show index status for a path."""
    from zeteo.index import IndexManager

    target = Path(path).resolve()
    idx_dir = Path(index_dir) if index_dir else None
    mgr = IndexManager(target, index_dir=idx_dir)

    if not mgr.index_dir.exists():
        click.echo("No index found.")
        return

    stats = mgr.db.stats()
    stale = mgr.is_stale()

    click.echo(f"Index: {mgr.index_dir}")
    click.echo(f"Target: {mgr.target}")
    click.echo(f"Files: {stats['files']}")
    click.echo(f"Chunks: {stats['chunks']} (fine={stats['fine_chunks']}, coarse={stats['coarse_chunks']})")
    click.echo(f"Embedded: {stats['embedded_chunks']}")
    click.echo(f"Stale: {'yes' if stale else 'no'}")
    mgr.db.close()


@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--index-dir", type=click.Path(), default=None, help="Override index directory location.")
def rebuild(path, index_dir):
    """Rebuild the index from scratch."""
    import shutil

    from zeteo.index import IndexManager

    target = Path(path).resolve()
    idx_dir = Path(index_dir) if index_dir else None
    mgr = IndexManager(target, index_dir=idx_dir)

    if mgr.index_dir.exists():
        shutil.rmtree(mgr.index_dir)
        click.echo(f"Removed old index: {mgr.index_dir}")

    _do_index(mgr)
    mgr.db.close()
