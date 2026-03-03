"""Query and document expansion: diacritic folding, transliteration.

Provides offline expansion strategies for cross-lingual retrieval,
especially Latin/Greek.
"""

from __future__ import annotations

import re
import unicodedata


def fold_diacritics(text: str) -> str:
    """Fold text for matching across common orthography differences.

    This is intentionally small and offline:

    - Strip combining marks (Greek breathings/accents, Latin macrons, etc.).
    - Normalize compatibility ligatures (e.g. ﬁ -> fi).
    - Normalize a few common single-character variants (e.g. ß -> ss).
    """
    # Normalize to NFKD (decomposed + compatibility)
    nfkd = unicodedata.normalize("NFKD", text)
    # Remove combining marks (category M)
    stripped = "".join(c for c in nfkd if unicodedata.category(c)[0] != "M")
    # Normalize ß/ẞ explicitly (casefold would be broader than we want here).
    stripped = stripped.replace("ß", "ss").replace("ẞ", "SS")
    # Re-normalize to NFC
    return unicodedata.normalize("NFC", stripped)


# Greek to Latin transliteration table
_GREEK_TRANSLIT = {
    "α": "a", "β": "b", "γ": "g", "δ": "d", "ε": "e",
    "ζ": "z", "η": "e", "θ": "th", "ι": "i", "κ": "k",
    "λ": "l", "μ": "m", "ν": "n", "ξ": "x", "ο": "o",
    "π": "p", "ρ": "r", "σ": "s", "ς": "s", "τ": "t",
    "υ": "u", "φ": "ph", "χ": "ch", "ψ": "ps", "ω": "o",
    "Α": "A", "Β": "B", "Γ": "G", "Δ": "D", "Ε": "E",
    "Ζ": "Z", "Η": "E", "Θ": "Th", "Ι": "I", "Κ": "K",
    "Λ": "L", "Μ": "M", "Ν": "N", "Ξ": "X", "Ο": "O",
    "Π": "P", "Ρ": "R", "Σ": "S", "Τ": "T", "Υ": "U",
    "Φ": "Ph", "Χ": "Ch", "Ψ": "Ps", "Ω": "O",
}


def transliterate_greek(text: str) -> str:
    """Transliterate Greek characters to Latin equivalents.

    First folds diacritics, then maps base Greek chars.
    """
    folded = fold_diacritics(text)
    result = []
    for ch in folded:
        result.append(_GREEK_TRANSLIT.get(ch, ch))
    return "".join(result)


def expand_query(query: str, strategies: list[str]) -> dict[str, str]:
    """Expand a query using the given strategies.

    Returns a dict mapping strategy name to expanded query.
    Always includes 'raw' as the original.
    """
    expanded = {"raw": query}

    if "folded" in strategies:
        expanded["folded"] = fold_diacritics(query)

    if "translit" in strategies:
        expanded["translit"] = transliterate_greek(query)

    return expanded
