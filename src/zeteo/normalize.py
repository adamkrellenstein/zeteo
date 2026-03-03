"""Text normalization with citation-preserving span mapping.

Produces "shadow text" for retrieval while maintaining mappings back to
original line numbers for display.
"""

from __future__ import annotations

import re
import unicodedata


class SpanMap:
    """Maps character positions in normalized text back to original line numbers.

    Each entry is (norm_start, norm_end, orig_start_line, orig_end_line).
    """

    __slots__ = ("_entries",)

    def __init__(self) -> None:
        self._entries: list[tuple[int, int, int, int]] = []

    def add(self, norm_start: int, norm_end: int, orig_start_line: int, orig_end_line: int) -> None:
        self._entries.append((norm_start, norm_end, orig_start_line, orig_end_line))

    def lookup(self, norm_start: int, norm_end: int) -> tuple[int, int]:
        """Find the original line range for a span in normalized text."""
        start_line = None
        end_line = None
        for ns, ne, osl, oel in self._entries:
            if ne <= norm_start:
                continue
            if ns >= norm_end:
                break
            if start_line is None or osl < start_line:
                start_line = osl
            if end_line is None or oel > end_line:
                end_line = oel
        if start_line is None:
            return (1, 1)
        return (start_line, end_line)

    def __len__(self) -> int:
        return len(self._entries)


# Control characters to strip (keep \n and \t)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
# Collapse runs of whitespace (not newlines) into single space
_WHITESPACE_RE = re.compile(r"[^\S\n]+")
# Normalize various line endings
_LINE_ENDING_RE = re.compile(r"\r\n|\r")


def normalize_minimal(text: str) -> tuple[str, SpanMap]:
    """Apply minimal normalization: NFC, whitespace collapse, control char removal.

    Returns (normalized_text, span_map) where span_map maps positions in the
    normalized text back to original line numbers.
    """
    span_map = SpanMap()

    # Split into original lines for tracking
    orig_lines = text.split("\n")

    # Build normalized text line by line, tracking positions
    norm_parts: list[str] = []
    norm_pos = 0

    for line_idx, orig_line in enumerate(orig_lines):
        line_num = line_idx + 1  # 1-based

        # Apply NFC normalization
        line = unicodedata.normalize("NFC", orig_line)
        # Strip control characters
        line = _CONTROL_RE.sub("", line)
        # Collapse whitespace within the line
        line = _WHITESPACE_RE.sub(" ", line).strip()

        if norm_parts:
            # Add newline separator
            norm_parts.append("\n")
            norm_pos += 1

        start = norm_pos
        norm_parts.append(line)
        norm_pos += len(line)

        # Record span mapping
        span_map.add(start, norm_pos, line_num, line_num)

    normalized = "".join(norm_parts)
    return normalized, span_map


def build_line_table(text: str) -> list[int]:
    """Build a table of byte offsets for each line start.

    Returns a list where index i is the character offset of line i+1 (0-based index, 1-based line).
    """
    offsets = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            offsets.append(i + 1)
    return offsets


def chars_to_lines(char_start: int, char_end: int, line_offsets: list[int]) -> tuple[int, int]:
    """Convert character offsets to line numbers (1-based).

    Uses binary search on the line offset table.
    """
    import bisect

    start_line = bisect.bisect_right(line_offsets, char_start)
    end_line = bisect.bisect_right(line_offsets, max(char_start, char_end - 1))
    return start_line, end_line
