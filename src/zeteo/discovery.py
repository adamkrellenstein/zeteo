"""File discovery: find text files to index."""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)

# Extensions treated as text by default
TEXT_EXTENSIONS = frozenset({
    ".txt", ".md", ".markdown", ".rst", ".org", ".tex", ".ltx",
    ".csv", ".tsv", ".json", ".jsonl", ".xml", ".html", ".htm",
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
    ".py", ".js", ".ts", ".rs", ".go", ".c", ".h", ".cpp", ".hpp",
    ".java", ".kt", ".rb", ".pl", ".sh", ".bash", ".zsh", ".fish",
    ".el", ".lisp", ".clj", ".hs", ".ml", ".mli", ".scm",
    ".sql", ".r", ".R", ".jl", ".lua", ".vim",
    ".log", ".adoc", ".asciidoc", ".textile",
})

# Max file size (50MB default) — configurable
MAX_FILE_BYTES = 50 * 1024 * 1024


def is_binary(path: Path, sample_size: int = 8192) -> bool:
    """Heuristic: file is binary if it contains NUL bytes in the first sample_size bytes."""
    try:
        with open(path, "rb") as f:
            chunk = f.read(sample_size)
        return b"\x00" in chunk
    except OSError:
        return True


def load_ignore_patterns(root: Path) -> list[str]:
    """Load .zeteoignore patterns from a directory."""
    ignore_file = root / ".zeteoignore"
    if not ignore_file.exists():
        return []
    patterns = []
    for line in ignore_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            patterns.append(line)
    return patterns


def _matches_ignore(path: Path, root: Path, patterns: list[str]) -> bool:
    """Check if a path matches any ignore pattern (simple glob matching)."""
    rel = path.relative_to(root)
    rel_str = str(rel)
    name = path.name
    for pattern in patterns:
        if "/" in pattern:
            if rel.match(pattern):
                return True
        else:
            if Path(name).match(pattern):
                return True
            # Also try matching the relative path
            if rel_str == pattern:
                return True
    return False


def discover_files(
    target: Path,
    extensions: frozenset[str] | None = None,
    max_bytes: int = MAX_FILE_BYTES,
) -> list[Path]:
    """Discover text files to index under a target path.

    If target is a file, returns [target] if it's indexable.
    If target is a directory, recursively finds text files.
    """
    target = target.resolve()
    if extensions is None:
        extensions = TEXT_EXTENSIONS

    if target.is_file():
        if _should_index_file(target, extensions, max_bytes, [], target.parent):
            return [target]
        return []

    if not target.is_dir():
        log.warning("Target is neither file nor directory: %s", target)
        return []

    ignore_patterns = load_ignore_patterns(target)
    results = []

    for path in sorted(target.rglob("*")):
        if not path.is_file():
            continue
        # Skip hidden directories and files
        if any(part.startswith(".") for part in path.relative_to(target).parts):
            continue
        if _should_index_file(path, extensions, max_bytes, ignore_patterns, target):
            results.append(path)

    log.info("Discovered %d files under %s", len(results), target)
    return results


def _should_index_file(
    path: Path,
    extensions: frozenset[str],
    max_bytes: int,
    ignore_patterns: list[str],
    root: Path,
) -> bool:
    """Determine if a file should be indexed."""
    if ignore_patterns and _matches_ignore(path, root, ignore_patterns):
        return False

    # Check extension
    if path.suffix.lower() not in extensions:
        return False

    # Check size
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size > max_bytes or size == 0:
        return False

    # Check for binary content
    if is_binary(path):
        return False

    return True
