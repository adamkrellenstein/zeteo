#!/usr/bin/env python3
"""Convert simple ebooks (EPUB, best-effort MOBI) to plaintext for zeteo indexing.

This is intentionally dependency-free (stdlib only) so it can run in minimal envs.

Usage:
  uv run python eval/ebook_to_txt.py input.epub output.txt
  uv run python eval/ebook_to_txt.py input.mobi output.txt
"""

from __future__ import annotations

import html
import re
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET


_WS_RE = re.compile(r"[ \t]+")


class _HTMLToText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._lines: list[str] = []
        self._buf: list[str] = []
        self._need_nl = False
        self._pre = False

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: ANN001
        tag = tag.lower()
        if tag in {"br"}:
            self._flush_line(force=True)
        elif tag in {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "h5", "h6", "li"}:
            self._flush_line(force=True)
        elif tag == "pre":
            self._flush_line(force=True)
            self._pre = True

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"p", "div", "section", "article", "li"}:
            self._flush_line(force=True)
        elif tag == "pre":
            self._flush_line(force=True)
            self._pre = False

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self._pre:
            # Preserve whitespace inside <pre>.
            for part in data.splitlines():
                self._buf.append(part)
                self._flush_line(force=True)
            return
        data = html.unescape(data)
        data = data.replace("\xa0", " ")
        data = _WS_RE.sub(" ", data)
        if data.strip():
            self._buf.append(data.strip())

    def _flush_line(self, force: bool = False) -> None:
        if not self._buf:
            if force and (self._lines and self._lines[-1] != ""):
                self._lines.append("")
            return
        line = " ".join(self._buf).strip()
        self._buf = []
        if line:
            self._lines.append(line)
        elif force and (self._lines and self._lines[-1] != ""):
            self._lines.append("")

    def text(self) -> str:
        self._flush_line(force=False)
        # Collapse runs of blank lines.
        out: list[str] = []
        blank = 0
        for ln in self._lines:
            if ln.strip() == "":
                blank += 1
                if blank <= 1:
                    out.append("")
                continue
            blank = 0
            out.append(ln)
        return "\n".join(out).strip() + "\n"


def _read_zip_text(zf: zipfile.ZipFile, name: str) -> str:
    raw = zf.read(name)
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _epub_rootfile(zf: zipfile.ZipFile) -> str:
    container = _read_zip_text(zf, "META-INF/container.xml")
    root = ET.fromstring(container)
    # Default namespace is common; ignore it by matching localnames.
    for elem in root.iter():
        if elem.tag.endswith("rootfile"):
            full_path = elem.attrib.get("full-path")
            if full_path:
                return full_path
    raise ValueError("EPUB: could not locate rootfile (META-INF/container.xml)")


@dataclass(frozen=True)
class _SpineItem:
    href: str
    media_type: str


def _epub_spine(zf: zipfile.ZipFile, opf_path: str) -> list[_SpineItem]:
    opf = _read_zip_text(zf, opf_path)
    pkg = ET.fromstring(opf)
    base = str(Path(opf_path).parent).strip(".")
    if base and not base.endswith("/"):
        base += "/"

    manifest: dict[str, tuple[str, str]] = {}
    for item in pkg.iter():
        if item.tag.endswith("item"):
            item_id = item.attrib.get("id")
            href = item.attrib.get("href")
            media_type = item.attrib.get("media-type", "")
            if item_id and href:
                manifest[item_id] = (href, media_type)

    spine: list[_SpineItem] = []
    for itemref in pkg.iter():
        if not itemref.tag.endswith("itemref"):
            continue
        ref = itemref.attrib.get("idref")
        if not ref or ref not in manifest:
            continue
        href, media_type = manifest[ref]
        spine.append(_SpineItem(href=base + href, media_type=media_type))

    if not spine:
        raise ValueError("EPUB: empty spine (no readable content)")
    return spine


def epub_to_txt(src: Path, dst: Path) -> None:
    with zipfile.ZipFile(src, "r") as zf:
        opf_path = _epub_rootfile(zf)
        spine = _epub_spine(zf, opf_path)

        out_parts: list[str] = []
        for item in spine:
            if item.media_type and ("html" not in item.media_type and "xml" not in item.media_type):
                continue
            if item.href not in zf.namelist():
                continue
            html_text = _read_zip_text(zf, item.href)
            parser = _HTMLToText()
            parser.feed(html_text)
            text = parser.text().strip()
            if text:
                out_parts.append(text)

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n\n".join(out_parts).strip() + "\n", encoding="utf-8")


def mobi_to_txt_best_effort(src: Path, dst: Path) -> None:
    # Preferred: use calibre if present.
    for tool in ("ebook-convert", "pandoc"):
        if subprocess.call(["/usr/bin/which", tool], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
            if tool == "ebook-convert":
                subprocess.check_call([tool, str(src), str(dst)])
                return
            if tool == "pandoc":
                subprocess.check_call([tool, str(src), "-t", "plain", "-o", str(dst)])
                return

    # Fallback: naive HTML extraction. Works for some MOBI variants, not all.
    data = src.read_bytes()
    start = data.find(b"<html")
    if start == -1:
        start = data.find(b"<HTML")
    end = data.rfind(b"</html>")
    if end == -1:
        end = data.rfind(b"</HTML>")
    if start != -1 and end != -1 and end > start:
        raw = data[start : end + len(b"</html>")]
        text = raw.decode("utf-8", errors="ignore")
        parser = _HTMLToText()
        parser.feed(text)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(parser.text(), encoding="utf-8")
        return

    raise RuntimeError(
        "MOBI conversion unavailable (no ebook-convert/pandoc found, and naive HTML extraction failed)."
    )


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("Usage: ebook_to_txt.py input.(epub|mobi) output.txt", file=sys.stderr)
        return 2

    src = Path(argv[1]).expanduser().resolve()
    dst = Path(argv[2]).expanduser().resolve()
    if not src.exists():
        print(f"Input not found: {src}", file=sys.stderr)
        return 2

    suf = src.suffix.lower()
    if suf == ".epub":
        epub_to_txt(src, dst)
        return 0
    if suf == ".mobi":
        mobi_to_txt_best_effort(src, dst)
        return 0

    print(f"Unsupported input type: {src.suffix}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

