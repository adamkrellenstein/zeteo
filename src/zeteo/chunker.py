"""Adaptive and sliding-window chunkers with multi-scale support.

Produces micro/fine/coarse chunks with coarse_group_id linkage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

# Structural boundary patterns (blank line, heading, numbered section)
_BLANK_LINE_RE = re.compile(r"\n\s*\n")
_HEADING_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_SECTION_RE = re.compile(r"^(?:\d+[\.\)]\s+|[IVXLC]+[\.\)]\s+|[A-Z][\.\)]\s+)", re.MULTILINE)


@dataclass
class Chunk:
    """A chunk of text with citation information."""

    text: str
    start_line: int  # 1-based, in original file
    end_line: int  # 1-based, in original file
    scale: Literal["micro", "fine", "coarse"]
    coarse_group_id: int | None = None
    token_count: int = 0

    # Set during indexing
    chunk_id: int | None = None
    file_id: int | None = None


@dataclass
class ChunkingConfig:
    """Configuration for the chunking pipeline."""

    micro_target: int = 96  # target tokens for retrieval-first chunks
    micro_overlap: int = 24

    fine_target: int = 512  # target tokens for fine chunks
    fine_min: int = 128  # minimum tokens before merging with neighbor
    fine_max: int = 768  # maximum tokens before splitting
    fine_overlap: int = 64  # overlap tokens between fine chunks

    coarse_target: int = 2048  # target tokens for coarse chunks
    coarse_min: int = 512
    coarse_max: int = 3000
    coarse_overlap: int = 128

    # For token counting without a real tokenizer, approximate ratio
    chars_per_token: float = 4.0


def estimate_tokens(text: str, chars_per_token: float = 4.0) -> int:
    """Rough token count estimate. Replace with real tokenizer later."""
    return max(1, int(len(text) / chars_per_token))


def _find_paragraph_boundaries(text: str) -> list[int]:
    """Find character positions where paragraphs start (after blank lines)."""
    boundaries = [0]
    for m in _BLANK_LINE_RE.finditer(text):
        boundaries.append(m.end())
    return boundaries


def _find_structural_boundaries(text: str) -> list[int]:
    """Find all structural boundary positions (paragraphs + headings + sections)."""
    positions = set(_find_paragraph_boundaries(text))
    for m in _HEADING_RE.finditer(text):
        positions.add(m.start())
    for m in _SECTION_RE.finditer(text):
        positions.add(m.start())
    return sorted(positions)


def _split_at_boundaries(text: str, boundaries: list[int]) -> list[tuple[str, int, int]]:
    """Split text at the given character positions.

    Returns list of (segment_text, start_char, end_char) with positions in the
    original text so we never need text.find() for line-range computation.
    """
    segments = []
    for i in range(len(boundaries)):
        start = boundaries[i]
        end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
        seg = text[start:end]
        if seg.strip():
            segments.append((seg, start, end))
    return segments


def chunk_adaptive(
    text: str,
    start_line: int,
    line_offsets: list[int],
    config: ChunkingConfig,
    scale: Literal["micro", "fine", "coarse"],
) -> list[Chunk]:
    """Adaptive chunker: respects paragraph boundaries, packs to target token range.

    Falls back to sliding window for segments that exceed max tokens.
    """
    if scale == "micro":
        target, min_tok, max_tok, overlap = (
            config.micro_target, max(16, config.micro_target // 4),
            max(config.micro_target * 2, config.micro_target + 32), config.micro_overlap,
        )
    elif scale == "fine":
        target, min_tok, max_tok, overlap = (
            config.fine_target, config.fine_min, config.fine_max, config.fine_overlap,
        )
    else:
        target, min_tok, max_tok, overlap = (
            config.coarse_target, config.coarse_min, config.coarse_max, config.coarse_overlap,
        )
    cpt = config.chars_per_token

    boundaries = _find_structural_boundaries(text)
    segments = _split_at_boundaries(text, boundaries)

    if not segments:
        return []

    chunks: list[Chunk] = []

    # Pack segments into chunks, tracking char offsets for accurate line mapping
    current_parts: list[str] = []
    current_offsets: list[tuple[int, int]] = []  # (start_char, end_char) in original text
    current_tokens = 0

    def _flush():
        nonlocal current_parts, current_offsets, current_tokens
        if not current_parts:
            return
        chunk_text = "\n\n".join(current_parts)
        tok_count = estimate_tokens(chunk_text, cpt)

        chunk_start_char = current_offsets[0][0]
        chunk_end_char = current_offsets[-1][1]
        sl = _char_to_line(chunk_start_char, line_offsets, start_line)
        el = _char_to_line(chunk_end_char - 1, line_offsets, start_line)

        chunks.append(Chunk(
            text=chunk_text,
            start_line=sl,
            end_line=el,
            scale=scale,
            token_count=tok_count,
        ))
        current_parts = []
        current_offsets = []
        current_tokens = 0

    for seg_text, seg_start, seg_end in segments:
        seg_tokens = estimate_tokens(seg_text, cpt)

        # If single segment exceeds max, split it with sliding window
        if seg_tokens > max_tok:
            _flush()
            sub_chunks = chunk_sliding_window(
                seg_text,
                start_line,
                line_offsets,
                window_tokens=target,
                overlap_tokens=overlap,
                chars_per_token=cpt,
                scale=scale,
                char_offset=seg_start,
            )
            chunks.extend(sub_chunks)
            continue

        # Would adding this segment exceed target?
        if current_tokens + seg_tokens > target and current_tokens >= min_tok:
            _flush()

        current_parts.append(seg_text.strip())
        current_offsets.append((seg_start, seg_end))
        current_tokens += seg_tokens

    _flush()
    return chunks


def chunk_sliding_window(
    text: str,
    start_line: int,
    line_offsets: list[int],
    window_tokens: int = 512,
    overlap_tokens: int = 64,
    chars_per_token: float = 4.0,
    scale: Literal["micro", "fine", "coarse"] = "fine",
    char_offset: int = 0,
) -> list[Chunk]:
    """Sliding-window chunker: fixed-size overlapping windows.

    char_offset: offset of text[0] in the full document (non-zero when
    called on a sub-segment from the adaptive chunker).
    """
    window_chars = int(window_tokens * chars_per_token)
    overlap_chars = int(overlap_tokens * chars_per_token)
    stride = max(1, window_chars - overlap_chars)

    chunks: list[Chunk] = []
    pos = 0

    while pos < len(text):
        end = min(pos + window_chars, len(text))
        chunk_text = text[pos:end].strip()

        if chunk_text:
            sl = _char_to_line(char_offset + pos, line_offsets, start_line)
            el = _char_to_line(char_offset + end - 1, line_offsets, start_line)
            tok_count = estimate_tokens(chunk_text, chars_per_token)

            chunks.append(Chunk(
                text=chunk_text,
                start_line=sl,
                end_line=el,
                scale=scale,
                token_count=tok_count,
            ))

        pos += stride
        if end >= len(text):
            break

    return chunks


def _char_to_line(char_pos: int, line_offsets: list[int], base_line: int) -> int:
    """Convert a character position to a line number."""
    import bisect

    idx = bisect.bisect_right(line_offsets, char_pos) - 1
    return max(base_line, base_line + idx)


def assign_coarse_groups(
    chunks: list[Chunk], coarse_chunks: list[Chunk]
) -> None:
    """Assign each chunk a coarse_group_id based on which coarse chunk
    contains its midpoint line."""
    for chunk in chunks:
        mid_line = (chunk.start_line + chunk.end_line) // 2
        best_id = 0
        best_dist = float("inf")
        for i, cc in enumerate(coarse_chunks):
            if cc.start_line <= mid_line <= cc.end_line:
                chunk.coarse_group_id = i
                break
            # Track closest if none contains the midpoint
            dist = min(abs(cc.start_line - mid_line), abs(cc.end_line - mid_line))
            if dist < best_dist:
                best_dist = dist
                best_id = i
        else:
            chunk.coarse_group_id = best_id

    # Also set coarse chunks' own group IDs
    for i, cc in enumerate(coarse_chunks):
        cc.coarse_group_id = i


def chunk_file_multiscale(
    text: str,
    config: ChunkingConfig | None = None,
    chunker: str = "adaptive",
) -> tuple[list[Chunk], list[Chunk], list[Chunk]]:
    """Chunk a file at micro/fine/coarse scales.

    Returns (micro_chunks, fine_chunks, coarse_chunks).
    """
    if config is None:
        config = ChunkingConfig()

    from zeteo.normalize import build_line_table

    line_offsets = build_line_table(text)

    if chunker == "adaptive":
        chunk_fn = chunk_adaptive
    else:
        def chunk_fn(text, start_line, line_offsets, config, scale):
            if scale == "micro":
                return chunk_sliding_window(
                    text, start_line, line_offsets,
                    window_tokens=config.micro_target,
                    overlap_tokens=config.micro_overlap,
                    chars_per_token=config.chars_per_token,
                    scale=scale,
                )
            elif scale == "fine":
                return chunk_sliding_window(
                    text, start_line, line_offsets,
                    window_tokens=config.fine_target,
                    overlap_tokens=config.fine_overlap,
                    chars_per_token=config.chars_per_token,
                    scale=scale,
                )
            else:
                return chunk_sliding_window(
                    text, start_line, line_offsets,
                    window_tokens=config.coarse_target,
                    overlap_tokens=config.coarse_overlap,
                    chars_per_token=config.chars_per_token,
                    scale=scale,
                )

    micro_chunks = chunk_fn(text, 1, line_offsets, config, "micro")
    fine_chunks = chunk_fn(text, 1, line_offsets, config, "fine")
    coarse_chunks = chunk_fn(text, 1, line_offsets, config, "coarse")

    assign_coarse_groups(micro_chunks, coarse_chunks)
    assign_coarse_groups(fine_chunks, coarse_chunks)

    return micro_chunks, fine_chunks, coarse_chunks


def chunk_file(
    text: str,
    config: ChunkingConfig | None = None,
    chunker: str = "adaptive",
) -> tuple[list[Chunk], list[Chunk]]:
    """Backward-compatible helper returning fine/coarse chunks."""
    _, fine_chunks, coarse_chunks = chunk_file_multiscale(text, config=config, chunker=chunker)
    return fine_chunks, coarse_chunks
