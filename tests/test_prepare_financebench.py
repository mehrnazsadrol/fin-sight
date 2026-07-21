from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "prepare_financebench.py"
)
_spec = importlib.util.spec_from_file_location("prepare_financebench", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
prepare_financebench = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = prepare_financebench
_spec.loader.exec_module(prepare_financebench)

_HAS_PDFPLUMBER = importlib.util.find_spec("pdfplumber") is not None
requires_pdfplumber = pytest.mark.skipif(
    not _HAS_PDFPLUMBER, reason="pdfplumber is not installed"
)


def _write_pdf(path: Path, text: str) -> Path:
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length "
        + str(len(content)).encode()
        + b" >>\nstream\n"
        + content
        + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    body = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(body))
        body += str(index).encode() + b" 0 obj\n" + obj + b"\nendobj\n"
    xref_offset = len(body)
    body += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n"
    body += b"0000000000 65535 f \n"
    for offset in offsets:
        body += ("%010d 00000 n \n" % offset).encode()
    body += (
        b"trailer\n<< /Size "
        + str(len(objects) + 1).encode()
        + b" /Root 1 0 R >>\nstartxref\n"
        + str(xref_offset).encode()
        + b"\n%%EOF\n"
    )
    path.write_bytes(bytes(body))
    return path


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("$1,234.56", 1234.56),
        ("1000", 1000.0),
        ("12.5%", 12.5),
        ("(45)", -45.0),
        ("-45", -45.0),
        ("$2,000", 2000.0),
        ("0.75", 0.75),
        ("N/A", None),
        ("", None),
        (None, None),
        ("approximately $3 billion", None),
    ],
)
def test_parse_numeric(raw, expected):
    assert prepare_financebench.parse_numeric(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("$1,234.56", "numeric"),
        ("1000", "numeric"),
        ("(45)", "numeric"),
        ("12.5%", "numeric"),
        ("Yes", "boolean"),
        ("No.", "boolean"),
        ("yes, revenue grew by $1,234 million in 2023", "boolean"),
        ("**No**, the margin did not improve.", "boolean"),
        ("Data Center", "categorical"),
        ("Gross margin percentage", "categorical"),
        (
            "The company attributes the decline to lower consumer demand across "
            "its retail segment during the second half of the fiscal year.",
            "narrative",
        ),
        (None, "narrative"),
        ("", "narrative"),
        ("   ", "narrative"),
    ],
)
def test_classify_answer_type(raw, expected):
    assert prepare_financebench.classify_answer_type(raw) == expected


def test_classify_answer_type_ignores_model_output_shape():
    assert prepare_financebench.classify_answer_type("Nostalgia") == "categorical"


def test_evidence_text_from_string():
    assert prepare_financebench.evidence_text("Revenue was $10") == "Revenue was $10"


def test_evidence_text_from_list_of_dicts():
    evidence = [{"evidence_text": "line one"}, {"evidence_text": "line two"}]
    assert prepare_financebench.evidence_text(evidence) == "line one\nline two"


def test_evidence_text_none_when_absent():
    assert prepare_financebench.evidence_text(None) is None
    assert prepare_financebench.evidence_text([{"other": "x"}]) is None


def test_normalize_record_maps_canonical_fields():
    record = {
        "financebench_id": "fb-001",
        "question": "What was net revenue?",
        "answer": "$1,234.56",
        "evidence": [{"evidence_text": "Revenue was $1,234.56"}],
        "company": "3M Company",
        "doc_period": 2018,
        "doc_name": "3M_2018_10K",
    }
    normalized = prepare_financebench.normalize_record(record)
    assert normalized["question_id"] == "fb-001"
    assert normalized["question"] == "What was net revenue?"
    assert normalized["gold_answer_text"] == "$1,234.56"
    assert normalized["gold_answer_numeric"] == 1234.56
    assert normalized["answer_type"] == "numeric"
    assert normalized["company"] == "3M Company"
    assert normalized["fiscal_year"] == 2018
    assert normalized["doc_name"] == "3M_2018_10K"
    assert normalized["evidence"] == [{"evidence_text": "Revenue was $1,234.56"}]
    assert normalized["evidence_text"] == "Revenue was $1,234.56"


def test_normalize_record_alternate_field_names():
    record = {
        "id": "alt-9",
        "question": "Cash?",
        "answer": "The company reported strong liquidity across all its segments.",
        "company": "Amazon.com Inc",
        "period": "FY2019",
        "document": "AMAZON_2019_10K",
    }
    normalized = prepare_financebench.normalize_record(record)
    assert normalized["question_id"] == "alt-9"
    assert normalized["gold_answer_numeric"] is None
    assert normalized["answer_type"] == "narrative"
    assert normalized["fiscal_year"] == 2019
    assert normalized["doc_name"] == "AMAZON_2019_10K"


def test_normalize_record_has_no_ticker_field():
    normalized = prepare_financebench.normalize_record({"id": "x", "answer": "1"})
    assert "ticker" not in normalized


def test_deduplicate_records_by_question_id():
    records = [
        {"question_id": "a"},
        {"question_id": "b"},
        {"question_id": "a"},
    ]
    deduped = prepare_financebench.deduplicate_records(records)
    assert [record["question_id"] for record in deduped] == ["a", "b"]


def test_build_eval_records_is_sorted_and_deduped():
    raw = [
        {"financebench_id": "z", "answer": "10", "doc_name": "MICROSOFT_2022_10K"},
        {"financebench_id": "a", "answer": "20", "doc_name": "APPLE_2022_10K"},
        {"financebench_id": "z", "answer": "10", "doc_name": "MICROSOFT_2022_10K"},
    ]
    records = prepare_financebench.build_eval_records(raw)
    assert [record["question_id"] for record in records] == ["a", "z"]


def test_referenced_doc_names_dedup_and_sorted():
    records = [
        {"doc_name": "MICROSOFT_2022_10K"},
        {"doc_name": "APPLE_2022_10K"},
        {"doc_name": "MICROSOFT_2022_10K"},
        {"doc_name": None},
    ]
    assert prepare_financebench.referenced_doc_names(records) == [
        "APPLE_2022_10K",
        "MICROSOFT_2022_10K",
    ]


def test_answer_type_mapping():
    records = [
        {"question_id": "a", "answer_type": "numeric"},
        {"question_id": "b", "answer_type": "boolean"},
    ]
    assert prepare_financebench.answer_type_mapping(records) == {
        "a": "numeric",
        "b": "boolean",
    }


def test_hash_answer_types_is_stable_and_order_independent():
    first = {"a": "numeric", "b": "boolean"}
    second = {"b": "boolean", "a": "numeric"}
    digest = prepare_financebench.hash_answer_types(first)
    assert digest == prepare_financebench.hash_answer_types(first)
    assert digest == prepare_financebench.hash_answer_types(second)
    assert len(digest) == 64


def test_hash_answer_types_changes_when_a_label_changes():
    baseline = prepare_financebench.hash_answer_types({"a": "numeric", "b": "boolean"})
    changed = prepare_financebench.hash_answer_types(
        {"a": "numeric", "b": "categorical"}
    )
    assert baseline != changed


def test_write_answer_type_hash_is_deterministic_across_runs(tmp_path):
    records = [
        {"question_id": "a", "answer_type": "numeric"},
        {"question_id": "b", "answer_type": "narrative"},
    ]
    path = tmp_path / "answer_types.sha256"
    first = prepare_financebench.write_answer_type_hash(records, str(path))
    first_file = path.read_text(encoding="utf-8")
    second = prepare_financebench.write_answer_type_hash(records, str(path))
    assert first == second
    assert first_file == path.read_text(encoding="utf-8")
    assert first_file.strip() == first


def test_resolve_pdf_path_found(tmp_path):
    _write_pdf(tmp_path / "APPLE_2022_10K.pdf", "hello")
    resolved = prepare_financebench.resolve_pdf_path(str(tmp_path), "APPLE_2022_10K")
    assert resolved == tmp_path / "APPLE_2022_10K.pdf"


def test_resolve_pdf_path_missing(tmp_path):
    assert prepare_financebench.resolve_pdf_path(str(tmp_path), "NOPE_2022_10K") is None


@requires_pdfplumber
def test_extract_pdf_text_returns_page_text(tmp_path):
    pdf_path = _write_pdf(tmp_path / "doc.pdf", "Total revenue was 1234567")
    assert "Total revenue was 1234567" in prepare_financebench.extract_pdf_text(
        pdf_path
    )


@requires_pdfplumber
def test_extract_documents_writes_text_and_is_idempotent(tmp_path):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    raw_dir = tmp_path / "raw"
    _write_pdf(pdf_dir / "APPLE_2022_10K.pdf", "Apple total net sales 394328")
    manifest = prepare_financebench.extract_documents(
        ["APPLE_2022_10K"], str(pdf_dir), str(raw_dir)
    )
    output = raw_dir / "APPLE_2022_10K.txt"
    assert manifest["APPLE_2022_10K"] == output
    assert "394328" in output.read_text(encoding="utf-8")
    mtime = output.stat().st_mtime_ns
    (pdf_dir / "APPLE_2022_10K.pdf").unlink()
    again = prepare_financebench.extract_documents(
        ["APPLE_2022_10K"], str(pdf_dir), str(raw_dir)
    )
    assert again["APPLE_2022_10K"] == output
    assert output.stat().st_mtime_ns == mtime


@requires_pdfplumber
def test_extract_documents_reports_unmatched_doc_name(tmp_path):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    raw_dir = tmp_path / "raw"
    _write_pdf(pdf_dir / "PRESENT_2022_10K.pdf", "present document text")
    manifest = prepare_financebench.extract_documents(
        ["PRESENT_2022_10K", "ABSENT_2022_8K"], str(pdf_dir), str(raw_dir)
    )
    assert manifest["ABSENT_2022_8K"] is None
    missing, percentage = prepare_financebench.verify_documents(manifest)
    assert missing == ["ABSENT_2022_8K"]
    assert percentage == pytest.approx(50.0)


def test_verify_documents_rejects_empty_extracted_text(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    populated = tmp_path / "full.txt"
    populated.write_text("text", encoding="utf-8")
    manifest = {
        "GOOD_2022_10K": populated,
        "EMPTY_2022_10K": empty,
        "GONE_2022_10K": tmp_path / "absent.txt",
        "UNRESOLVED_2022_10K": None,
    }
    missing, percentage = prepare_financebench.verify_documents(manifest)
    assert missing == ["EMPTY_2022_10K", "GONE_2022_10K", "UNRESOLVED_2022_10K"]
    assert percentage == pytest.approx(75.0)


def test_verify_documents_empty_manifest():
    missing, percentage = prepare_financebench.verify_documents({})
    assert missing == []
    assert percentage == 0.0


def test_affected_questions_uses_question_denominator():
    records = [
        {"question_id": "q1", "doc_name": "A_2022_10K"},
        {"question_id": "q2", "doc_name": "A_2022_10K"},
        {"question_id": "q3", "doc_name": "B_2022_10K"},
        {"question_id": "q4", "doc_name": "C_2022_10K"},
    ]
    affected, percentage = prepare_financebench.affected_questions(
        records, ["A_2022_10K"]
    )
    assert affected == ["q1", "q2"]
    assert percentage == pytest.approx(50.0)


def test_affected_questions_empty_records():
    assert prepare_financebench.affected_questions([], ["A"]) == ([], 0.0)


def test_normalize_for_match_collapses_punctuation():
    assert prepare_financebench.normalize_for_match("Net  Sales: $1,234!") == (
        "net sales 1 234"
    )


def test_distinctive_numeric_tokens_filters_short_numbers():
    tokens = prepare_financebench.distinctive_numeric_tokens("In 2022 revenue 394,328")
    assert tokens == ["2022", "394328"]


def test_evidence_is_grounded_exact_substring():
    assert prepare_financebench.evidence_is_grounded(
        "Total net sales", "The table shows Total Net Sales for the period."
    )


def test_evidence_is_grounded_via_numeric_token():
    assert prepare_financebench.evidence_is_grounded(
        "Total net sales of $394,328 million",
        "Consolidated results reported 394,328 for the fiscal year.",
    )


def test_evidence_is_not_grounded_when_absent():
    assert not prepare_financebench.evidence_is_grounded(
        "Total net sales of $394,328 million", "Unrelated document about weather."
    )


def test_evidence_is_not_grounded_with_empty_inputs():
    assert not prepare_financebench.evidence_is_grounded(None, "text")
    assert not prepare_financebench.evidence_is_grounded("evidence", "")


def test_read_document_texts_skips_unresolved(tmp_path):
    good = tmp_path / "good.txt"
    good.write_text("content", encoding="utf-8")
    texts = prepare_financebench.read_document_texts(
        {"GOOD": good, "BAD": None, "GONE": tmp_path / "gone.txt"}
    )
    assert texts == {"GOOD": "content"}


def test_grounding_match_rate():
    records = [
        {
            "question_id": "q1",
            "doc_name": "A",
            "evidence_text": "revenue of $394,328 million",
        },
        {"question_id": "q2", "doc_name": "A", "evidence_text": "not in the document"},
        {"question_id": "q3", "doc_name": "B", "evidence_text": "unresolved document"},
        {"question_id": "q4", "doc_name": "A", "evidence_text": None},
    ]
    texts = {"A": "Total revenue 394,328 for the year."}
    matched, checked, rate = prepare_financebench.grounding_match_rate(records, texts)
    assert (matched, checked) == (1, 2)
    assert rate == pytest.approx(50.0)


def test_write_missing_docs_is_deterministic(tmp_path):
    path = tmp_path / "missing.txt"
    prepare_financebench.write_missing_docs(["b", "a", "c"], str(path))
    assert path.read_text(encoding="utf-8") == "a\nb\nc\n"


def test_write_missing_docs_empty(tmp_path):
    path = tmp_path / "missing.txt"
    prepare_financebench.write_missing_docs([], str(path))
    assert path.read_text(encoding="utf-8") == ""


def test_write_jsonl_roundtrip_and_sorted_keys(tmp_path):
    path = tmp_path / "eval.jsonl"
    records = [{"question_id": "a", "gold_answer_numeric": 1.0, "company": "X"}]
    prepare_financebench.write_jsonl(records, str(path))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == ['{"company": "X", "gold_answer_numeric": 1.0, "question_id": "a"}']


def test_write_jsonl_is_idempotent(tmp_path):
    path = tmp_path / "eval.jsonl"
    records = [{"question_id": "b"}, {"question_id": "a"}]
    prepare_financebench.write_jsonl(records, str(path))
    first = path.read_text(encoding="utf-8")
    prepare_financebench.write_jsonl(records, str(path))
    assert path.read_text(encoding="utf-8") == first


def test_parse_args_requires_pdf_dir():
    with pytest.raises(SystemExit):
        prepare_financebench._parse_args([])


def test_parse_args_defaults():
    args = prepare_financebench._parse_args(["--pdf-dir", "/tmp/fb/pdfs"])
    assert args.pdf_dir == "/tmp/fb/pdfs"
    assert args.output == prepare_financebench.DEFAULT_OUTPUT_PATH
    assert args.raw_dir == prepare_financebench.DEFAULT_RAW_DIR
    assert args.missing_docs == prepare_financebench.DEFAULT_MISSING_DOCS_PATH
    assert args.seed == prepare_financebench.DEFAULT_SEED


def test_module_has_no_edgar_dependency():
    source = _MODULE_PATH.read_text(encoding="utf-8")
    assert "edgar_fetcher" not in source
    assert "FORM_TYPE" not in source
    assert "COMPANY_TICKERS" not in source
