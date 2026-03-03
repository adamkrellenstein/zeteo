"""Encoding detection and text decoding."""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


def decode_file(path: Path) -> tuple[str, str]:
    """Decode a file to text, returning (text, encoding_used).

    Tries UTF-8 first, falls back to charset-normalizer detection.
    """
    raw = path.read_bytes()

    # Fast path: try UTF-8 (handles UTF-8-BOM too)
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        text = raw.decode("utf-8")
        return text, "utf-8"
    except UnicodeDecodeError:
        pass

    # Fallback: charset-normalizer
    from charset_normalizer import from_bytes

    result = from_bytes(raw).best()
    if result is None:
        log.warning("Could not detect encoding for %s, forcing latin-1", path)
        return raw.decode("latin-1", errors="replace"), "latin-1"

    encoding = result.encoding
    text = str(result)
    log.info("Detected encoding %s for %s", encoding, path)
    return text, encoding
