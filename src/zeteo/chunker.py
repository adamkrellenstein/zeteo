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

# Boilerplate often present in OCR'd / exported plaintext.
_PAGE_MARKER_RE = re.compile(
    r"^\s*Page(?:\s+Break)?\s+[0-9ivxlcdm]+(?:\s+Page(?:\s+Break)?\s+[0-9ivxlcdm]+)?\s*$",
    re.IGNORECASE,
)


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
        seg_raw = text[start:end]
        seg = seg_raw.strip()
        if seg:
            # Keep offsets aligned with the stripped segment so line ranges map to
            # the actual indexed text, not surrounding blank lines / whitespace.
            lead = len(seg_raw) - len(seg_raw.lstrip())
            trail = len(seg_raw) - len(seg_raw.rstrip())
            seg_start = start + lead
            seg_end = end - trail
            segments.append((seg, seg_start, seg_end))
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
    min_tokens: int | None = None,
) -> list[Chunk]:
    """Sliding-window chunker: fixed-size overlapping windows.

    char_offset: offset of text[0] in the full document (non-zero when
    called on a sub-segment from the adaptive chunker).
    """
    if min_tokens is None:
        # Avoid indexing degenerate windows dominated by whitespace / page markers.
        # This especially matters for dense retrieval where tiny chunks can get
        # spuriously high similarity for short queries.
        min_tokens = max(8, window_tokens // 8)

    window_chars = int(window_tokens * chars_per_token)
    overlap_chars = int(overlap_tokens * chars_per_token)
    stride = max(1, window_chars - overlap_chars)

    chunks: list[Chunk] = []
    pos = 0

    while pos < len(text):
        end = min(pos + window_chars, len(text))
        raw = text[pos:end]
        if not raw:
            break

        # Strip while preserving offset mapping.
        lead = len(raw) - len(raw.lstrip())
        trail = len(raw) - len(raw.rstrip())
        start_pos = pos + lead
        end_pos = end - trail
        if end_pos <= start_pos:
            pos += stride
            if end >= len(text):
                break
            continue

        chunk_text = text[start_pos:end_pos]

        if chunk_text:
            tok_count = estimate_tokens(chunk_text, chars_per_token)
            # Keep the final tail window even if it's short, so we don't drop
            # meaningful end-of-file content.
            if tok_count >= min_tokens or end >= len(text):
                sl = _char_to_line(char_offset + start_pos, line_offsets, start_line)
                el = _char_to_line(char_offset + end_pos - 1, line_offsets, start_line)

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


def chunk_sliding_window_lines(
    text: str,
    start_line: int,
    config: ChunkingConfig,
    *,
    window_tokens: int,
    overlap_tokens: int,
    scale: Literal["micro", "fine", "coarse"] = "micro",
    min_tokens: int | None = None,
) -> list[Chunk]:
    """Sliding-window chunker over *non-empty lines* instead of raw characters.

    Why:
      - Messy plaintext corpora often have lots of blank lines / page-break noise.
      - Character-window sliding can produce degenerate chunks like "Page 37" or
        a single "I" that end up with surprisingly high dense similarity.

    This variant anchors windows on non-empty lines, then expands forward until
    reaching ~window_tokens (estimated). Windows overlap by ~overlap_tokens.
    """
    cpt = config.chars_per_token
    if min_tokens is None:
        # Guardrail: avoid indexing ultra-tiny windows created by sparse text regions.
        min_tokens = max(8, window_tokens // 8)

    # Keep exact line numbering intact: we only *select* which lines to include,
    # but start/end_line always refer to the original file line numbers.
    lines = text.split("\n")
    non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
    if not non_empty:
        return []

    # Token estimates per non-empty line (cheap, but good enough for window sizing).
    line_tokens = [estimate_tokens(lines[i], cpt) for i in non_empty]

    stride_target = max(1, window_tokens - overlap_tokens)
    chunks: list[Chunk] = []

    start_idx = 0  # index into non_empty
    while start_idx < len(non_empty):
        # Grow a window forward until we hit the target token budget.
        tok = 0
        end_idx = start_idx
        while end_idx < len(non_empty) and tok < window_tokens:
            tok += line_tokens[end_idx]
            end_idx += 1

        # Convert non-empty-line indices back to real line indices.
        first_line_i = non_empty[start_idx]
        last_line_i = non_empty[end_idx - 1] if end_idx > start_idx else non_empty[start_idx]

        chunk_text = "\n".join(lines[first_line_i : last_line_i + 1]).strip()
        if chunk_text:
            tok_count = estimate_tokens(chunk_text, cpt)
            if tok_count >= min_tokens:
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        start_line=start_line + first_line_i,
                        end_line=start_line + last_line_i,
                        scale=scale,
                        token_count=tok_count,
                    )
                )

        # Advance by ~stride_target tokens to produce overlap.
        adv = 0
        while start_idx < end_idx and adv < stride_target:
            adv += line_tokens[start_idx]
            start_idx += 1

        if end_idx >= len(non_empty):
            break

    return chunks


def chunk_micro_structural_atomic(
    text: str,
    start_line: int,
    line_offsets: list[int],
    config: ChunkingConfig,
) -> list[Chunk]:
    """Micro chunker: keep structural segments as *atomic* units when possible.

    This is designed for messy plaintext corpora where:
      - Important hits may be a single sentence/paragraph (e.g. aphorisms, numbered propositions).
      - Packing many unrelated short segments into one micro chunk dilutes embeddings.
      - Boilerplate like "Page 49" should not become its own semantic unit.

    Strategy:
      1) Split into structural segments (paragraphs/headings/sections).
      2) Skip pure page-marker segments entirely.
      3) Emit each segment as its own chunk, but merge *tiny* segments forward
         until they reach a small minimum size (so we don't index "I" or "PREFACE"
         as standalone chunks).
      4) If a segment is very large, fall back to the character-window slider to
         keep chunk sizes bounded and add overlap.
    """
    cpt = config.chars_per_token
    boundaries = _find_structural_boundaries(text)
    segments = _split_at_boundaries(text, boundaries)
    if not segments:
        return []

    # Conservative minimum: small enough to keep single-sentence paragraphs intact,
    # but large enough to avoid degenerate 1-2 token chunks.
    min_tokens = 8

    # If a segment is huge, split it rather than embedding a blob.
    max_seg_tokens = max(config.micro_target * 2, config.micro_target + 32)

    chunks: list[Chunk] = []

    buf_parts: list[str] = []
    buf_offsets: list[tuple[int, int]] = []
    buf_tokens = 0

    def _flush_buf() -> None:
        nonlocal buf_parts, buf_offsets, buf_tokens
        if not buf_parts:
            return
        chunk_text = "\n\n".join(buf_parts).strip()
        if chunk_text:
            tok_count = estimate_tokens(chunk_text, cpt)
            sl = _char_to_line(buf_offsets[0][0], line_offsets, start_line)
            el = _char_to_line(buf_offsets[-1][1] - 1, line_offsets, start_line)
            chunks.append(
                Chunk(
                    text=chunk_text,
                    start_line=sl,
                    end_line=el,
                    scale="micro",
                    token_count=tok_count,
                )
            )
        buf_parts = []
        buf_offsets = []
        buf_tokens = 0

    for seg_text, seg_start, seg_end in segments:
        if _PAGE_MARKER_RE.match(seg_text):
            continue

        seg_tokens = estimate_tokens(seg_text, cpt)
        if seg_tokens > max_seg_tokens:
            sub = chunk_sliding_window(
                seg_text,
                start_line,
                line_offsets,
                window_tokens=config.micro_target,
                overlap_tokens=config.micro_overlap,
                chars_per_token=cpt,
                scale="micro",
                char_offset=seg_start,
            )

            # If we have a tiny buffered prefix (like a heading), attach it to the
            # first window rather than emitting a degenerate standalone chunk.
            if buf_parts:
                prefix = "\n\n".join(buf_parts).strip()
                if prefix and sub:
                    sl = _char_to_line(buf_offsets[0][0], line_offsets, start_line)
                    sub[0].text = prefix + "\n\n" + sub[0].text
                    sub[0].start_line = sl
                    sub[0].token_count = estimate_tokens(sub[0].text, cpt)
                buf_parts = []
                buf_offsets = []
                buf_tokens = 0

            chunks.extend(sub)
            continue

        if not buf_parts:
            buf_parts = [seg_text]
            buf_offsets = [(seg_start, seg_end)]
            buf_tokens = seg_tokens
        else:
            buf_parts.append(seg_text)
            buf_offsets.append((seg_start, seg_end))
            buf_tokens += seg_tokens

        if buf_tokens >= min_tokens:
            _flush_buf()

    _flush_buf()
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
    chunker: str = "hybrid_atomic",
) -> tuple[list[Chunk], list[Chunk], list[Chunk]]:
    """Chunk a file at micro/fine/coarse scales.

    Returns (micro_chunks, fine_chunks, coarse_chunks).

    chunker:
      - "adaptive" (default): packs structural segments (paragraphs/headings).
      - "sliding": fixed-size overlapping windows for all scales.
      - "hybrid": sliding windows for micro, adaptive for fine/coarse.
      - "hybrid_lines": micro windows slide over non-empty lines, fine/coarse adaptive.
      - "hybrid_atomic": micro emits mostly-atomic structural segments (merging tiny ones),
        fine/coarse adaptive.
    """
    if config is None:
        config = ChunkingConfig()

    from zeteo.normalize import build_line_table

    line_offsets = build_line_table(text)

    def _sliding(text, start_line, line_offsets, config, scale):
        if scale == "micro":
            return chunk_sliding_window(
                text,
                start_line,
                line_offsets,
                window_tokens=config.micro_target,
                overlap_tokens=config.micro_overlap,
                chars_per_token=config.chars_per_token,
                scale=scale,
            )
        if scale == "fine":
            return chunk_sliding_window(
                text,
                start_line,
                line_offsets,
                window_tokens=config.fine_target,
                overlap_tokens=config.fine_overlap,
                chars_per_token=config.chars_per_token,
                scale=scale,
            )
        return chunk_sliding_window(
            text,
            start_line,
            line_offsets,
            window_tokens=config.coarse_target,
            overlap_tokens=config.coarse_overlap,
            chars_per_token=config.chars_per_token,
            scale=scale,
        )

    def _sliding_lines(text, start_line, config, scale):
        if scale == "micro":
            return chunk_sliding_window_lines(
                text,
                start_line,
                config,
                window_tokens=config.micro_target,
                overlap_tokens=config.micro_overlap,
                scale=scale,
            )
        if scale == "fine":
            return chunk_sliding_window_lines(
                text,
                start_line,
                config,
                window_tokens=config.fine_target,
                overlap_tokens=config.fine_overlap,
                scale=scale,
                min_tokens=max(32, config.fine_target // 8),
            )
        return chunk_sliding_window_lines(
            text,
            start_line,
            config,
            window_tokens=config.coarse_target,
            overlap_tokens=config.coarse_overlap,
            scale=scale,
            min_tokens=max(64, config.coarse_target // 16),
        )

    def _chunk_fn(text, start_line, line_offsets, config, scale):
        if chunker == "adaptive":
            return chunk_adaptive(text, start_line, line_offsets, config, scale)
        if chunker == "hybrid":
            if scale == "micro":
                return _sliding(text, start_line, line_offsets, config, scale)
            return chunk_adaptive(text, start_line, line_offsets, config, scale)
        if chunker == "hybrid_atomic":
            if scale == "micro":
                return chunk_micro_structural_atomic(text, start_line, line_offsets, config)
            return chunk_adaptive(text, start_line, line_offsets, config, scale)
        if chunker == "hybrid_lines":
            if scale == "micro":
                return _sliding_lines(text, start_line, config, scale)
            return chunk_adaptive(text, start_line, line_offsets, config, scale)
        # sliding
        return _sliding(text, start_line, line_offsets, config, scale)

    micro_chunks = _chunk_fn(text, 1, line_offsets, config, "micro")
    fine_chunks = _chunk_fn(text, 1, line_offsets, config, "fine")
    coarse_chunks = _chunk_fn(text, 1, line_offsets, config, "coarse")

    assign_coarse_groups(micro_chunks, coarse_chunks)
    assign_coarse_groups(fine_chunks, coarse_chunks)

    return micro_chunks, fine_chunks, coarse_chunks
