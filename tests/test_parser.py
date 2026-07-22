from __future__ import annotations

import pytest
from bs4 import BeautifulSoup

from src.rag.parser import (
    MIN_SECTIONS,
    PARSE_PATH_HTML,
    PARSE_PATH_PDF_TEXT,
    ParsedDocument,
    UnsupportedDocumentError,
    clean_pdf_text,
    extract_sections,
    html_to_text,
    parse_document,
    parse_path_for_suffix,
    section_detection_rates,
    sections_or_fallback,
    sliding_window_sections,
    table_to_markdown,
)

BODY = (
    "This section discusses the operations of the registrant across all "
    "reportable segments, including products, distribution channels, seasonality "
    "and competitive conditions that management believes are material to an "
    "understanding of the business taken as a whole during the period covered."
)

SYNTHETIC_HTML = f"""
<html>
  <head>
    <style>.hidden {{ display: none; }}</style>
    <script>var xbrl = 1;</script>
  </head>
  <body>
    <ix:header><ix:hidden>SECRETXBRLPAYLOAD</ix:hidden></ix:header>
    <p>Item 1. Business</p>
    <p><ix:nonNumeric name="dei:Name">Acme Corporation</ix:nonNumeric></p>
    <p>{BODY}</p>
    <p>Item 7. Management's Discussion and Analysis</p>
    <p>{BODY}</p>
    <table>
      <tr><th>Metric</th><th>2023</th><th>2022</th></tr>
      <tr><td>Net revenue</td><td>1,234.5</td><td>1,101.2</td></tr>
    </table>
    <p>Item 8. Financial Statements</p>
    <p>{BODY}</p>
  </body>
</html>
"""

SYNTHETIC_TEXT = "\n".join(
    [
        "Item 1. Business",
        BODY,
        "Item 7. Management's Discussion and Analysis",
        BODY,
        "Item 8. Financial Statements and Supplementary Data",
        BODY,
    ]
)

NO_ITEMS_TEXT = " ".join(["Narrative paragraph without any structured headings."] * 400)


def test_parse_path_dispatch_by_extension():
    assert parse_path_for_suffix(".htm") == PARSE_PATH_HTML
    assert parse_path_for_suffix(".HTML") == PARSE_PATH_HTML
    assert parse_path_for_suffix(".txt") == PARSE_PATH_PDF_TEXT


def test_unsupported_extension_raises():
    with pytest.raises(UnsupportedDocumentError):
        parse_path_for_suffix(".pdf")


def test_html_strips_script_style_and_hidden_xbrl():
    text = html_to_text(SYNTHETIC_HTML)
    assert "var xbrl" not in text
    assert "display: none" not in text
    assert "SECRETXBRLPAYLOAD" not in text
    assert "ix:" not in text
    assert "Acme Corporation" in text


def test_html_preserves_table_numbers_as_markdown():
    text = html_to_text(SYNTHETIC_HTML)
    assert "1,234.5" in text
    assert "1,101.2" in text
    assert "| Net revenue | 1,234.5 | 1,101.2 |" in text


def test_table_to_markdown_preserves_numeric_cells():
    soup = BeautifulSoup(
        "<table><tr><th>Year</th><th>Revenue</th></tr>"
        "<tr><td>2023</td><td>(1,234)</td></tr></table>",
        "html.parser",
    )
    markdown = table_to_markdown(soup.find("table"))
    lines = markdown.split("\n")
    assert lines[0] == "| Year | Revenue |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| 2023 | (1,234) |"


def test_table_to_markdown_pads_ragged_rows():
    soup = BeautifulSoup(
        "<table><tr><td>A</td><td>1</td><td>2</td></tr><tr><td>B</td></tr></table>",
        "html.parser",
    )
    assert table_to_markdown(soup.find("table")).split("\n")[-1] == "| B |  |  |"


def test_table_to_markdown_empty_table():
    soup = BeautifulSoup("<table></table>", "html.parser")
    assert table_to_markdown(soup.find("table")) == ""


def test_sections_found_in_synthetic_html():
    sections, fallback_used = sections_or_fallback(html_to_text(SYNTHETIC_HTML))
    assert fallback_used is False
    assert set(sections) == {"item_1", "item_7", "item_8"}
    assert "1,234.5" in sections["item_7"]


def test_sections_found_in_synthetic_plain_text():
    sections = extract_sections(SYNTHETIC_TEXT)
    assert set(sections) == {"item_1", "item_7", "item_8"}
    assert sections["item_1"].startswith("Item 1.")


def test_table_of_contents_occurrence_is_not_selected():
    toc = "\n".join(["Item 1. Business", "Item 7. MD&A", "Item 8. Financials"])
    sections = extract_sections(toc + "\n" + SYNTHETIC_TEXT)
    assert set(sections) == {"item_1", "item_7", "item_8"}
    assert BODY in sections["item_1"]


def test_sections_found_with_dash_separated_headings():
    text = "\n".join(
        [
            "ITEM 1 - Business",
            BODY,
            "Item 7—Management's Discussion and Analysis",
            BODY,
            "Item 8 – Financial Statements",
            BODY,
        ]
    )
    assert set(extract_sections(text)) == {"item_1", "item_7", "item_8"}


def test_sections_found_when_headings_are_single_row_tables():
    html = (
        "<p>PART I</p>"
        f"<table><tr><td>Item 1.</td><td>Business</td></tr></table><p>{BODY}</p>"
        f"<table><tr><td>Item 7.</td><td>MD&amp;A</td></tr></table><p>{BODY}</p>"
        f"<table><tr><td>Item 8.</td><td>Financials</td></tr></table><p>{BODY}</p>"
    )
    sections, fallback_used = sections_or_fallback(html_to_text(html))
    assert fallback_used is False
    assert set(sections) == {"item_1", "item_7", "item_8"}


def test_table_of_contents_rows_lose_to_body_headings():
    toc = (
        "<table>"
        "<tr><td>Item 1.</td><td>Business</td><td>3</td></tr>"
        "<tr><td>Item 7.</td><td>MD&amp;A</td><td>22</td></tr>"
        "<tr><td>Item 8.</td><td>Financials</td><td>33</td></tr>"
        "</table>"
    )
    body = (
        f"<table><tr><td>Item 1.</td><td>Business</td></tr></table><p>{BODY}</p>"
        f"<table><tr><td>Item 7.</td><td>MD&amp;A</td></tr></table><p>{BODY}</p>"
        f"<table><tr><td>Item 8.</td><td>Financials</td></tr></table><p>{BODY}</p>"
    )
    sections = extract_sections(html_to_text(toc + body))
    assert set(sections) == {"item_1", "item_7", "item_8"}
    assert BODY in sections["item_1"]
    assert "| 3 |" not in sections["item_1"]


def test_short_sections_are_dropped():
    assert extract_sections("Item 1. Business\nShort.\nItem 7. MD&A\nAlso short.") == {}


def test_fallback_fires_and_is_reported_when_items_absent():
    sections, fallback_used = sections_or_fallback(NO_ITEMS_TEXT)
    assert fallback_used is True
    assert sections
    assert all(name.startswith("window_") for name in sections)


def test_fallback_fires_when_too_few_sections():
    text = "Item 1. Business\n" + BODY + "\nItem 7. MD&A\n" + BODY
    sections, fallback_used = sections_or_fallback(text)
    assert len(extract_sections(text)) < MIN_SECTIONS
    assert fallback_used is True
    assert all(name.startswith("window_") for name in sections)


def test_sliding_window_overlaps_and_covers_document():
    text = "x" * 250
    windows = sliding_window_sections(text, window_chars=100, overlap_chars=20)
    assert list(windows) == ["window_0", "window_1", "window_2"]
    assert len(windows["window_0"]) == 100
    assert sum(len(value) for value in windows.values()) > len(text)


def test_clean_pdf_text_strips_form_feed_page_breaks():
    cleaned = clean_pdf_text("Alpha\n\x0c\nBeta")
    assert "\x0c" not in cleaned
    assert "Alpha" in cleaned and "Beta" in cleaned


def test_clean_pdf_text_strips_repeated_headers_and_page_numbers():
    pages = []
    for index in range(6):
        pages.append("Table of Contents")
        pages.append("ACME CORPORATION ANNUAL REPORT")
        pages.append(f"Operating income for period {index} rose materially.")
        pages.append(str(index + 1))
    cleaned = clean_pdf_text("\n".join(pages))
    assert "Table of Contents" not in cleaned
    assert "ACME CORPORATION ANNUAL REPORT" not in cleaned
    assert "Operating income for period 3 rose materially." in cleaned


def test_clean_pdf_text_keeps_repeated_lines_containing_numbers():
    text = "\n".join(["(Millions) 2023 2022 2021"] * 8)
    assert "(Millions) 2023 2022 2021" in clean_pdf_text(text)


def test_parse_document_html_file(tmp_path):
    path = tmp_path / "acme-20231231.htm"
    path.write_text(SYNTHETIC_HTML, encoding="utf-8")
    document = parse_document(path)
    assert document.parse_path == PARSE_PATH_HTML
    assert document.fallback_used is False
    assert document.sections_found == 3


def test_parse_document_text_file(tmp_path):
    path = tmp_path / "ACME_2023_10K.txt"
    path.write_text(SYNTHETIC_TEXT, encoding="utf-8")
    document = parse_document(path)
    assert document.parse_path == PARSE_PATH_PDF_TEXT
    assert document.fallback_used is False
    assert set(document.sections) == {"item_1", "item_7", "item_8"}


def test_parse_document_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "ACME_2023_10K.pdf"
    path.write_text("irrelevant", encoding="utf-8")
    with pytest.raises(UnsupportedDocumentError):
        parse_document(path)


def test_sections_found_is_zero_when_fallback_used():
    document = ParsedDocument(
        path="a.txt",
        parse_path=PARSE_PATH_PDF_TEXT,
        sections={"window_0": "x"},
        fallback_used=True,
    )
    assert document.sections_found == 0


def test_section_detection_rates_are_reported_per_parse_path():
    documents = [
        ParsedDocument("a.htm", PARSE_PATH_HTML, {"item_1": "x"}, False),
        ParsedDocument("b.htm", PARSE_PATH_HTML, {"item_1": "x"}, False),
        ParsedDocument("c.txt", PARSE_PATH_PDF_TEXT, {"item_1": "x"}, False),
        ParsedDocument("d.txt", PARSE_PATH_PDF_TEXT, {"window_0": "x"}, True),
    ]
    rates = section_detection_rates(documents)
    assert rates[PARSE_PATH_HTML]["rate"] == 100.0
    assert rates[PARSE_PATH_PDF_TEXT]["rate"] == 50.0
    assert rates[PARSE_PATH_PDF_TEXT]["documents"] == 2.0
