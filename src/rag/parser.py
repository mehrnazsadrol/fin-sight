from __future__ import annotations

import collections
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from bs4 import BeautifulSoup, NavigableString

PARSE_PATH_HTML = "html"
PARSE_PATH_PDF_TEXT = "pdf_text"

HTML_SUFFIXES = (".htm", ".html")
TEXT_SUFFIXES = (".txt",)

DROPPED_TAGS = ("script", "style", "noscript")
DROPPED_XBRL_TAGS = ("ix:header", "ix:hidden")
XBRL_TAG_PREFIXES = ("ix:", "xbrli:", "xbrldi:", "link:", "xlink:")

MIN_SECTIONS = 3
MIN_SECTION_CHARS = 100
FALLBACK_WINDOW_CHARS = 8000
FALLBACK_OVERLAP_CHARS = 800
REPEATED_LINE_THRESHOLD = 5
REPEATED_LINE_MAX_CHARS = 80

_ITEM_PATTERN = re.compile(
    r"^[ \t]*\|?[ \t]*(?:PART\s+[IVX]+\s*[-–—.:]?\s*)?"
    r"Item\s+(\d{1,2}[A-Za-z]?)\s*[.:\-–—|]",
    re.IGNORECASE | re.MULTILINE,
)
_PAGE_NUMBER_LINE = re.compile(r"^\s*(?:page\s*)?\d{1,4}\s*$", re.IGNORECASE)
_DIGIT = re.compile(r"\d")
_BLANK_RUN = re.compile(r"\n{3,}")
_SPACE_RUN = re.compile(r"[ \t]{2,}")


@dataclass(frozen=True)
class ParsedDocument:
    path: str
    parse_path: str
    sections: dict[str, str]
    fallback_used: bool

    @property
    def sections_found(self) -> int:
        return 0 if self.fallback_used else len(self.sections)


class UnsupportedDocumentError(ValueError):
    pass


def table_to_markdown(table_tag: Any) -> str:
    rows: list[list[str]] = []
    for row_tag in table_tag.find_all("tr"):
        cells = [
            _SPACE_RUN.sub(" ", cell.get_text(" ", strip=True))
            for cell in row_tag.find_all(["th", "td"])
        ]
        if any(cell for cell in cells):
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    lines = ["| " + " | ".join(padded[0]) + " |"]
    lines.append("| " + " | ".join(["---"] * width) + " |")
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _strip_markup(soup: BeautifulSoup) -> None:
    for name in DROPPED_TAGS:
        for tag in soup.find_all(name):
            tag.decompose()
    for tag in soup.find_all(True):
        if tag.name and tag.name.lower() in DROPPED_XBRL_TAGS:
            tag.decompose()
    for tag in soup.find_all(True):
        name = tag.name.lower() if tag.name else ""
        if name.startswith(XBRL_TAG_PREFIXES):
            tag.unwrap()


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    _strip_markup(soup)
    for table_tag in soup.find_all("table"):
        markdown = table_to_markdown(table_tag)
        table_tag.replace_with(NavigableString(f"\n{markdown}\n" if markdown else "\n"))
    return _normalize_lines(soup.get_text("\n"))


def _normalize_lines(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [_SPACE_RUN.sub(" ", line).strip() for line in text.split("\n")]
    return _BLANK_RUN.sub("\n\n", "\n".join(lines)).strip()


def repeated_boilerplate_lines(lines: Sequence[str]) -> set[str]:
    counts = collections.Counter(
        line for line in lines if line and len(line) <= REPEATED_LINE_MAX_CHARS
    )
    return {
        line
        for line, count in counts.items()
        if count >= REPEATED_LINE_THRESHOLD and not _DIGIT.search(line)
    }


def clean_pdf_text(text: str) -> str:
    text = text.replace("\f", "\n")
    lines = [
        _SPACE_RUN.sub(" ", line).strip()
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    boilerplate = repeated_boilerplate_lines(lines)
    kept = [
        line
        for line in lines
        if line not in boilerplate and not _PAGE_NUMBER_LINE.match(line)
    ]
    return _BLANK_RUN.sub("\n\n", "\n".join(kept)).strip()


def _section_label(item: str) -> str:
    return f"item_{item.lower()}"


def _best_item_matches(text: str) -> list[re.Match[str]]:
    matches = list(_ITEM_PATTERN.finditer(text))
    if not matches:
        return []
    starts = [match.start() for match in matches]
    best: dict[str, tuple[int, int]] = {}
    for index, match in enumerate(matches):
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        span = end - match.start()
        label = _section_label(match.group(1))
        if label not in best or span > best[label][1]:
            best[label] = (index, span)
    return [matches[index] for index, _ in sorted(best.values())]


def sliding_window_sections(
    text: str,
    window_chars: int = FALLBACK_WINDOW_CHARS,
    overlap_chars: int = FALLBACK_OVERLAP_CHARS,
) -> dict[str, str]:
    if not text:
        return {}
    step = max(1, window_chars - overlap_chars)
    windows: dict[str, str] = {}
    for index, start in enumerate(range(0, len(text), step)):
        chunk = text[start : start + window_chars].strip()
        if chunk:
            windows[f"window_{index}"] = chunk
        if start + window_chars >= len(text):
            break
    return windows


def extract_sections(text: str) -> dict[str, str]:
    selected = _best_item_matches(text)
    if not selected:
        return {}
    starts = [match.start() for match in selected]
    sections: dict[str, str] = {}
    for index, match in enumerate(selected):
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        body = text[match.start() : end].strip()
        if len(body) >= MIN_SECTION_CHARS:
            sections[_section_label(match.group(1))] = body
    return sections


def sections_or_fallback(text: str) -> tuple[dict[str, str], bool]:
    sections = extract_sections(text)
    if len(sections) >= MIN_SECTIONS:
        return sections, False
    return sliding_window_sections(text), True


def parse_path_for_suffix(suffix: str) -> str:
    lowered = suffix.lower()
    if lowered in HTML_SUFFIXES:
        return PARSE_PATH_HTML
    if lowered in TEXT_SUFFIXES:
        return PARSE_PATH_PDF_TEXT
    raise UnsupportedDocumentError(
        f"Unsupported document extension {suffix!r}. "
        f"Expected one of {HTML_SUFFIXES + TEXT_SUFFIXES}."
    )


def document_text(raw: str, parse_path: str) -> str:
    if parse_path == PARSE_PATH_HTML:
        return html_to_text(raw)
    return clean_pdf_text(raw)


def parse_document(path: str | Path) -> ParsedDocument:
    file_path = Path(path)
    parse_path = parse_path_for_suffix(file_path.suffix)
    raw = file_path.read_text(encoding="utf-8", errors="ignore")
    text = document_text(raw, parse_path)
    sections, fallback_used = sections_or_fallback(text)
    return ParsedDocument(
        path=str(file_path),
        parse_path=parse_path,
        sections=sections,
        fallback_used=fallback_used,
    )


def section_detection_rates(
    documents: Iterable[ParsedDocument],
) -> dict[str, dict[str, float]]:
    totals: dict[str, list[int]] = {}
    for document in documents:
        counts = totals.setdefault(document.parse_path, [0, 0])
        counts[0] += 1
        counts[1] += 0 if document.fallback_used else 1
    return {
        parse_path: {
            "documents": float(total),
            "detected": float(detected),
            "rate": 100.0 * detected / total if total else 0.0,
        }
        for parse_path, (total, detected) in totals.items()
    }
