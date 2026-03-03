"""CLI entry point for zeteo."""

from __future__ import annotations

import json as json_mod
import logging
import re
import shutil
import sys
from pathlib import Path

import click

from zeteo import __version__

log = logging.getLogger(__name__)

# ANSI escape codes
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_RED = "\033[31m"
_GREEN = "\033[32m"
_MAGENTA = "\033[35m"
_BOLD_RED = "\033[1;31m"


def _c(text: str, code: str, color: bool) -> str:
    if not color:
        return text
    return f"{code}{text}{_RESET}"


def _build_highlight_re(query: str) -> re.Pattern | None:
    """Build a regex matching query terms (plus folded variants) for highlighting."""
    from zeteo.expansion import fold_diacritics

    words = []
    for w in query.split():
        core = re.sub(r"^\W+|\W+$", "", w, flags=re.UNICODE)
        if core:
            words.append(w)
    if not words:
        return None
    terms: set[str] = set()
    for w in words:
        candidates = {w}
        folded = fold_diacritics(w)
        if folded != w:
            candidates.add(folded)
        for term in candidates:
            esc = re.escape(term)
            if re.fullmatch(r"\w+", term, flags=re.UNICODE):
                terms.add(rf"\b{esc}\b")
            else:
                terms.add(esc)
    # Longest-first so longer tokens win when overlaps exist.
    pattern = "|".join(sorted(terms, key=len, reverse=True))
    return re.compile(f"({pattern})", re.IGNORECASE)


def _highlight(line: str, pat: re.Pattern | None, color: bool) -> str:
    if not color or pat is None:
        return line
    return pat.sub(lambda m: _c(m.group(), _BOLD_RED, True), line)


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def _has_micro_scale(mgr: "IndexManager") -> bool:
    return "micro" in set(mgr.db.list_scales())


def _has_legacy_uncompressed_db(mgr: "IndexManager") -> bool:
    db_path = mgr.db.db_path
    zst_path = db_path.with_suffix(".sqlite.zst")
    return db_path.exists() and not zst_path.exists()


def _has_legacy_fts_schema(mgr: "IndexManager") -> bool:
    """Detect older FTS schemas that used an external content table."""
    try:
        conn = mgr.db.connect()
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='chunks_fts'"
        ).fetchone()
        if not row or not row["sql"]:
            return False
        sql = str(row["sql"])
        return (
            "content='chunks'" in sql
            or 'content="chunks"' in sql
            or "content=chunks" in sql
        )
    except Exception:
        return False


def _candidate_budget(query: str, base: int) -> int:
    """Expand candidate pool for short queries to protect recall."""
    terms = re.findall(r"\w+", query, flags=re.UNICODE)
    if len(terms) <= 4:
        return max(base, 300)
    return base


def _mode_defaults(mode: str) -> tuple[bool, bool, bool, int]:
    """Return default (no_bm25, no_dense, no_li, candidates) for a mode."""
    if mode == "fast":
        return False, True, True, 100
    if mode == "deep":
        return False, False, False, 300
    # balanced
    return False, False, True, 200


def _get_context_lines(
    file_path: str, start_line: int, end_line: int, context: int,
    pat: re.Pattern | None = None, color: bool = False,
) -> list[str]:
    """Read original file lines with context around a hit."""
    try:
        from zeteo.encoding import decode_file

        text, _ = decode_file(Path(file_path))
        # Keep line semantics consistent with indexing, which is based on '\n'.
        lines = text.split("\n")
    except OSError:
        return []
    chunk_size = end_line - start_line + 1
    max_excerpt = 2 * context + 1  # e.g. 5 lines with default context=2
    ctx_start = max(0, start_line - 1 - context)
    if chunk_size <= max_excerpt:
        ctx_end = min(len(lines), end_line + context)
    else:
        ctx_end = min(len(lines), start_line - 1 + max_excerpt)
    result = []
    for i in range(ctx_start, ctx_end):
        is_match = start_line - 1 <= i < end_line
        prefix = _c(">", _BOLD, color) if is_match else " "
        lineno = _c(f"{i + 1:>6}", _GREEN, color)
        sep = _c("|", _DIM, color)
        content = _highlight(lines[i], pat, color) if is_match else lines[i]
        result.append(f"{prefix} {lineno} {sep} {content}")
    if chunk_size > max_excerpt:
        omitted = chunk_size - max_excerpt
        result.append(_c(f"         ... ({omitted} more lines)", _DIM, color))
    return result


def _format_result(r, context: int = 2, query: str = "", color: bool = False) -> str:
    """Format a single search result for human display."""
    rel_path = r.file_path
    try:
        rel_path = str(Path(r.file_path).relative_to(Path.cwd()))
    except ValueError:
        pass

    loc = f"{rel_path}:{r.start_line}-{r.end_line}"
    parts = [_c(loc, _MAGENTA, color)]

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
        parts.append(_c("  " + "  ".join(scores), _DIM, color))

    pat = _build_highlight_re(query) if query else None
    if context > 0:
        ctx_lines = _get_context_lines(
            r.file_path, r.start_line, r.end_line, context, pat=pat, color=color,
        )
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


@click.group()
@click.version_option(version=__version__)
def main():
    """zeteo — offline, cross-lingual search for text files.

    \b
    Usage:
      zeteo search "query" path/to/file-or-dir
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
@click.option("--mode", type=click.Choice(["fast", "balanced", "deep"]), default="balanced", help="Search preset.")
@click.option("--candidates", default=None, type=int, help="Candidates per retrieval list.")
@click.option("--expand", "strategies", default="folded", help="Comma-separated expansion strategies.")
@click.option("--no-bm25", is_flag=True, help="Disable BM25.")
@click.option("--no-dense", is_flag=True, help="Disable dense retrieval.")
@click.option("--no-li", is_flag=True, help="Disable late-interaction reranking.")
@click.option("--color", type=click.Choice(["auto", "always", "never"]), default="auto", help="Color output.")
@click.option("--index-dir", type=click.Path(), default=None, help="Override index directory location.")
@click.option("-v", "--verbose", is_flag=True, help="Verbose logging.")
def search(query, path, top_k, context_lines, json_output, mode, candidates, strategies, no_bm25, no_dense, no_li, color, index_dir, verbose):
    """Search indexed files for a query."""
    _setup_logging(verbose)
    from zeteo.index import IndexManager
    from zeteo.search import (
        search_bm25,
        search_dense,
        reciprocal_rank_fusion,
        deduplicate_results,
        mmr_diversify,
        populate_fts_folded_missing,
    )

    strategy_list = [s.strip() for s in strategies.split(",") if s.strip()]
    mode_no_bm25, mode_no_dense, mode_no_li, mode_candidates = _mode_defaults(mode)
    no_bm25 = no_bm25 or mode_no_bm25
    no_dense = no_dense or mode_no_dense
    no_li = no_li or mode_no_li
    base_candidates = candidates if candidates is not None else mode_candidates
    candidate_limit = _candidate_budget(query, base_candidates)
    retrieval_scales = ("micro",)

    target = Path(path).resolve()
    idx_dir = Path(index_dir) if index_dir else None
    mgr = IndexManager(target, index_dir=idx_dir)

    if not mgr.index_dir.exists():
        click.echo("No index found. Building index...", err=True)
        _do_index(mgr, embeddings=not no_dense)
    elif _has_legacy_uncompressed_db(mgr):
        click.echo("Index format is outdated (legacy uncompressed DB). Rebuilding...", err=True)
        mgr.db.close()
        shutil.rmtree(mgr.index_dir, ignore_errors=True)
        mgr = IndexManager(target, index_dir=idx_dir)
        _do_index(mgr, embeddings=not no_dense)
    elif _has_legacy_fts_schema(mgr):
        click.echo("Index format is outdated (legacy FTS schema). Rebuilding...", err=True)
        mgr.db.close()
        shutil.rmtree(mgr.index_dir, ignore_errors=True)
        mgr = IndexManager(target, index_dir=idx_dir)
        _do_index(mgr, embeddings=not no_dense)
    elif not _has_micro_scale(mgr):
        click.echo("Index format is outdated (missing micro chunks). Rebuilding...", err=True)
        mgr.db.close()
        shutil.rmtree(mgr.index_dir, ignore_errors=True)
        mgr = IndexManager(target, index_dir=idx_dir)
        _do_index(mgr, embeddings=not no_dense)
    elif mgr.is_stale():
        click.echo("Index is stale. Updating...", err=True)
        mgr.ingest_incremental(
            progress_callback=lambda i, t, n: click.echo(f"  [{i+1}/{t}] {n}", err=True)
        )
        # New chunks start with folded='' and embedding=NULL. Backfill both.
        folded = populate_fts_folded_missing(mgr.db)
        if folded:
            click.echo(f"  Folded: +{folded} chunks", err=True)
        if not no_dense:
            try:
                from zeteo.embed import embed_missing_chunks

                embedded = embed_missing_chunks(mgr.db, scales=retrieval_scales)
                if embedded:
                    click.echo(f"  Embedded: +{embedded} chunks", err=True)
            except (ImportError, Exception) as e:
                log.debug("Embedding backfill unavailable: %s", e)

    ranked_lists = []

    # BM25 across selected scales
    if not no_bm25:
        for scale in retrieval_scales:
            bm25_results = search_bm25(
                mgr.db, query, strategies=strategy_list, limit=candidate_limit, scale=scale,
            )
            if bm25_results:
                ranked_lists.append(bm25_results)

    # Dense retrieval across selected scales
    dense_error: Exception | None = None
    if not no_dense:
        try:
            from zeteo.embed import embed_missing_chunks, get_query_embedding

            q_emb = get_query_embedding(query)
            for scale in retrieval_scales:
                dense_results = search_dense(mgr.db, q_emb, limit=candidate_limit, scale=scale)
                if not dense_results:
                    embedded = embed_missing_chunks(mgr.db, scales=(scale,))
                    if embedded:
                        dense_results = search_dense(mgr.db, q_emb, limit=candidate_limit, scale=scale)
                if dense_results:
                    ranked_lists.append(dense_results)
        except (ImportError, Exception) as e:
            dense_error = e
            log.debug("Dense retrieval unavailable: %s", e)

    if not ranked_lists:
        if dense_error is not None:
            click.echo(
                "No results found (dense retrieval failed; run with -v for details).",
                err=True,
            )
        else:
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

            fused = rerank_late_interaction(fused[:candidate_limit], query, mgr.db)
        except (ImportError, Exception) as e:
            log.debug("LI reranking unavailable: %s", e)

    # Post-processing
    deduped = deduplicate_results(fused)
    diversified = mmr_diversify(deduped, limit=top_k)

    use_color = color == "always" or (color == "auto" and sys.stdout.isatty())

    if json_output:
        output = [_result_to_dict(r) for r in diversified]
        click.echo(json_mod.dumps(output, indent=2))
    else:
        for i, r in enumerate(diversified):
            if i > 0:
                click.echo("")
            click.echo(_format_result(r, context=context_lines, query=query, color=use_color))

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
    if mgr.index_dir.exists():
        if _has_legacy_uncompressed_db(mgr):
            click.echo("Index format is outdated (legacy uncompressed DB). Rebuilding...", err=True)
            mgr.db.close()
            shutil.rmtree(mgr.index_dir, ignore_errors=True)
            mgr = IndexManager(target, index_dir=idx_dir)
        elif _has_legacy_fts_schema(mgr):
            click.echo("Index format is outdated (legacy FTS schema). Rebuilding...", err=True)
            mgr.db.close()
            shutil.rmtree(mgr.index_dir, ignore_errors=True)
            mgr = IndexManager(target, index_dir=idx_dir)
        elif not _has_micro_scale(mgr):
            click.echo("Index format is outdated (missing micro chunks). Rebuilding...", err=True)
            mgr.db.close()
            shutil.rmtree(mgr.index_dir, ignore_errors=True)
            mgr = IndexManager(target, index_dir=idx_dir)
    _do_index(mgr)
    mgr.db.close()


def _do_index(mgr: IndexManager, embeddings: bool = True) -> None:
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
    click.echo(f"  Micro chunks: {result['micro_chunks']}")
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

    # Generate embeddings (micro scale) if available/enabled.
    if embeddings:
        try:
            from zeteo.embed import embed_missing_chunks

            click.echo("  Generating embeddings (micro)...")
            embedded = embed_missing_chunks(mgr.db, scales=("micro",))
            click.echo(f"  Embedded: {embedded} chunks")
        except (ImportError, Exception) as e:
            click.echo(f"  Embeddings skipped: {e}", err=True)
    else:
        click.echo("  Embeddings skipped (disabled).")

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

    if _has_legacy_uncompressed_db(mgr):
        click.echo(f"Index: {mgr.index_dir}")
        click.echo(f"Target: {mgr.target}")
        click.echo("Format: outdated (legacy uncompressed DB; run rebuild)")
        return
    if _has_legacy_fts_schema(mgr):
        click.echo(f"Index: {mgr.index_dir}")
        click.echo(f"Target: {mgr.target}")
        click.echo("Format: outdated (legacy FTS schema; run rebuild)")
        return

    stats = mgr.db.stats()
    stale = mgr.is_stale()
    has_micro = _has_micro_scale(mgr)

    click.echo(f"Index: {mgr.index_dir}")
    click.echo(f"Target: {mgr.target}")
    click.echo(f"Files: {stats['files']}")
    click.echo(
        f"Chunks: {stats['chunks']} "
        f"(micro={stats['micro_chunks']}, fine={stats['fine_chunks']}, coarse={stats['coarse_chunks']})"
    )
    click.echo(f"Embedded: {stats['embedded_chunks']}")
    click.echo(f"Stale: {'yes' if stale else 'no'}")
    click.echo(f"Format: {'micro' if has_micro else 'outdated (run rebuild)'}")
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
