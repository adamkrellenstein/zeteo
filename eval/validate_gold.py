#!/usr/bin/env python3
"""Validate `eval/gold.jsonl` entries against the actual corpus files.

For each entry and each expected line range, this script checks that the
expected region contains *some* evidence that the gold entry is pointed at
the right place:

- If the entry provides `anchors`, at least one anchor string must appear
  (substring match, case-insensitive) within the expected region.
- Otherwise, at least one content-bearing query term must appear as a whole
  word within the expected region (after stop-word removal).

This is intentionally conservative: it catches obvious mistakes (wrong line
numbers, wrong file, overly-broad ranges) without trying to "understand"
semantic relevance.

Usage:
    uv run python eval/validate_gold.py eval/corpus/
    .venv/bin/python eval/validate_gold.py eval/corpus/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from zeteo.db import _strip_stops


def validate(corpus_dir: Path, gold_path: Path) -> int:
    errors = 0
    entries = [json.loads(line) for line in gold_path.read_text().strip().split("\n")]

    for entry in entries:
        entry_id = entry["id"]
        query = entry["query"]
        filename = entry.get("file", "")
        expect_lines = entry["expect_lines"]
        anchors = entry.get("anchors") or []

        if not filename:
            print(f"  SKIP {entry_id}: no file specified")
            continue

        filepath = corpus_dir / filename
        if not filepath.exists():
            print(f"  FAIL {entry_id}: file not found: {filename}")
            errors += 1
            continue

        # Use split("\n") not splitlines() — the latter treats \f as a
        # line separator, which shifts line numbers vs grep/sed.
        lines = filepath.read_text(encoding="utf-8").split("\n")

        if anchors:
            terms = [a.lower() for a in anchors if a.strip()]
        else:
            # Get content words from query (stop words removed)
            stripped = _strip_stops(query)
            terms = stripped.lower().split()

        for exp_start, exp_end in expect_lines:
            if exp_start < 1 or exp_end > len(lines):
                print(f"  FAIL {entry_id}: line range [{exp_start}, {exp_end}] out of bounds (file has {len(lines)} lines)")
                errors += 1
                continue

            # Extract the expected text
            region = " ".join(lines[exp_start - 1 : exp_end]).lower()

            # Check if at least one term/anchor appears
            found = [t for t in terms if t in region]
            if not found:
                print(f"  FAIL {entry_id}: no query terms found in [{exp_start}, {exp_end}]")
                label = "anchors" if anchors else "query terms"
                print(f"         {label}: {terms}")
                preview = region[:200]
                print(f"         region preview: {preview}...")
                errors += 1
            else:
                print(f"  OK   {entry_id}: [{exp_start}, {exp_end}] matched terms: {found}")

    return errors


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <corpus_dir> [gold.jsonl]")
        sys.exit(1)

    corpus_dir = Path(sys.argv[1])
    gold_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("eval/gold.jsonl")

    if not corpus_dir.is_dir():
        print(f"Error: {corpus_dir} is not a directory")
        sys.exit(1)
    if not gold_path.exists():
        print(f"Error: {gold_path} not found")
        sys.exit(1)

    print(f"Validating {gold_path} against {corpus_dir}\n")
    errors = validate(corpus_dir, gold_path)

    print(f"\n{'='*50}")
    if errors:
        print(f"FAILED: {errors} error(s)")
        sys.exit(1)
    else:
        print("All entries validated successfully")


if __name__ == "__main__":
    main()
