from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.utils.seed import set_seed

DEFAULT_SEED = 42
DEFAULT_OUTPUT_PATH = "data/financebench_eval.jsonl"
DEFAULT_RAW_DIR = "data/raw"
DEFAULT_MISSING_DOCS_PATH = "data/financebench_missing_docs.txt"
DEFAULT_ANSWER_TYPES_HASH_PATH = "data/financebench_answer_types.sha256"
FINANCEBENCH_DATASET = "PatronusAI/financebench"
FINANCEBENCH_SPLIT = "train"
BLOCKER_QUESTION_THRESHOLD_PCT = 10.0
CATEGORICAL_MAX_TOKENS = 5
MIN_DISTINCTIVE_DIGITS = 4

ANSWER_TYPE_NUMERIC = "numeric"
ANSWER_TYPE_BOOLEAN = "boolean"
ANSWER_TYPE_CATEGORICAL = "categorical"
ANSWER_TYPE_NARRATIVE = "narrative"

QUESTION_ID_FIELDS = ("financebench_id", "question_id", "id")
QUESTION_FIELDS = ("question",)
ANSWER_FIELDS = ("answer",)
EVIDENCE_FIELDS = ("evidence", "evidence_text")
COMPANY_FIELDS = ("company",)
PERIOD_FIELDS = ("doc_period", "period", "fiscal_year", "year")
DOC_NAME_FIELDS = ("doc_name", "document")

_BOOLEAN_PREFIX = re.compile(r"^[^0-9a-z]*(yes|no)\b", re.IGNORECASE)
_NON_ALNUM = re.compile(r"[^0-9a-z]+")
_DIGIT_RUN = re.compile(r"\d[\d.,]*")


def parse_numeric(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1]
    cleaned = re.sub(r"[,$%\s]", "", text)
    cleaned = re.sub(r"(?i)usd", "", cleaned)
    if cleaned.startswith("-"):
        negative = True
        cleaned = cleaned[1:]
    elif cleaned.startswith("+"):
        cleaned = cleaned[1:]
    if not re.fullmatch(r"\d*\.?\d+", cleaned):
        return None
    value = float(cleaned)
    return -value if negative else value


def classify_answer_type(gold_answer_text: str | None) -> str:
    if gold_answer_text is None:
        return ANSWER_TYPE_NARRATIVE
    text = str(gold_answer_text).strip()
    if not text:
        return ANSWER_TYPE_NARRATIVE
    if _BOOLEAN_PREFIX.match(text):
        return ANSWER_TYPE_BOOLEAN
    if parse_numeric(text) is not None:
        return ANSWER_TYPE_NUMERIC
    if len(text.split()) <= CATEGORICAL_MAX_TOKENS:
        return ANSWER_TYPE_CATEGORICAL
    return ANSWER_TYPE_NARRATIVE


def _first_present(record: dict[str, Any], fields: Sequence[str]) -> Any:
    for field in fields:
        if field in record and record[field] not in (None, ""):
            return record[field]
    return None


def _parse_year(value: Any) -> int | None:
    if value is None:
        return None
    match = re.search(r"(19|20)\d{2}", str(value))
    return int(match.group(0)) if match else None


def evidence_text(evidence: Any) -> str | None:
    if evidence is None:
        return None
    if isinstance(evidence, str):
        return evidence or None
    if isinstance(evidence, Mapping):
        for key in ("evidence_text", "text"):
            value = evidence.get(key)
            if isinstance(value, str) and value:
                return value
        return None
    if isinstance(evidence, (list, tuple)):
        parts = [evidence_text(item) for item in evidence]
        joined = "\n".join(part for part in parts if part)
        return joined or None
    return None


def normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    question_id = _first_present(record, QUESTION_ID_FIELDS)
    question = _first_present(record, QUESTION_FIELDS)
    gold_text = _first_present(record, ANSWER_FIELDS)
    evidence = _first_present(record, EVIDENCE_FIELDS)
    company = _first_present(record, COMPANY_FIELDS)
    doc_name = _first_present(record, DOC_NAME_FIELDS)
    fiscal_year = _parse_year(_first_present(record, PERIOD_FIELDS)) or _parse_year(
        doc_name
    )
    return {
        "question_id": str(question_id) if question_id is not None else None,
        "question": question,
        "gold_answer_text": gold_text,
        "gold_answer_numeric": parse_numeric(gold_text),
        "answer_type": classify_answer_type(gold_text),
        "evidence": evidence,
        "evidence_text": evidence_text(evidence),
        "company": company,
        "fiscal_year": fiscal_year,
        "doc_name": doc_name,
    }


def deduplicate_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str | None] = set()
    result: list[dict[str, Any]] = []
    for record in records:
        question_id = record["question_id"]
        if question_id in seen:
            continue
        seen.add(question_id)
        result.append(record)
    return result


def build_eval_records(raw_records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = [normalize_record(record) for record in raw_records]
    deduped = deduplicate_records(normalized)
    return sorted(deduped, key=lambda record: record["question_id"] or "")


def answer_type_mapping(records: Iterable[dict[str, Any]]) -> dict[str, str]:
    return {
        str(record["question_id"]): str(record["answer_type"]) for record in records
    }


def hash_answer_types(mapping: Mapping[str, str]) -> str:
    payload = json.dumps(dict(mapping), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_answer_type_hash(records: Sequence[dict[str, Any]], path: str) -> str:
    digest = hash_answer_types(answer_type_mapping(records))
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(digest + "\n", encoding="utf-8")
    return digest


def referenced_doc_names(records: Iterable[dict[str, Any]]) -> list[str]:
    names = {str(record["doc_name"]) for record in records if record.get("doc_name")}
    return sorted(names)


def write_jsonl(records: Sequence[dict[str, Any]], path: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(record, ensure_ascii=False, sort_keys=True) for record in records
    ]
    destination.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")


def resolve_pdf_path(pdf_dir: str, doc_name: str) -> Path | None:
    candidate = Path(pdf_dir) / f"{doc_name}.pdf"
    return candidate if candidate.is_file() else None


def extract_pdf_text(pdf_path: Path) -> str:
    import pdfplumber

    with pdfplumber.open(str(pdf_path)) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    return "\n".join(pages).strip()


def extract_documents(
    doc_names: Sequence[str], pdf_dir: str, raw_dir: str
) -> dict[str, Path | None]:
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Path | None] = {}
    for doc_name in sorted(doc_names):
        destination = raw_path / f"{doc_name}.txt"
        if destination.is_file() and destination.stat().st_size > 0:
            manifest[doc_name] = destination
            continue
        pdf_path = resolve_pdf_path(pdf_dir, doc_name)
        if pdf_path is None:
            manifest[doc_name] = None
            continue
        text = extract_pdf_text(pdf_path)
        if not text:
            manifest[doc_name] = None
            continue
        destination.write_text(text, encoding="utf-8")
        manifest[doc_name] = destination
    return manifest


def verify_documents(
    manifest: Mapping[str, Path | None],
) -> tuple[list[str], float]:
    missing = [
        doc_name
        for doc_name, path in manifest.items()
        if path is None or not Path(path).is_file() or Path(path).stat().st_size == 0
    ]
    total = len(manifest)
    percentage = 100.0 * len(missing) / total if total else 0.0
    return sorted(missing), percentage


def affected_questions(
    records: Sequence[dict[str, Any]], missing: Sequence[str]
) -> tuple[list[str], float]:
    unresolved = set(missing)
    affected = sorted(
        str(record["question_id"])
        for record in records
        if record.get("doc_name") in unresolved
    )
    total = len(records)
    percentage = 100.0 * len(affected) / total if total else 0.0
    return affected, percentage


def normalize_for_match(text: str) -> str:
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def distinctive_numeric_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _DIGIT_RUN.findall(text):
        digits = re.sub(r"\D", "", match)
        if len(digits) >= MIN_DISTINCTIVE_DIGITS:
            tokens.append(digits)
    return tokens


def evidence_is_grounded(evidence: str | None, document_text: str) -> bool:
    if not evidence or not document_text:
        return False
    normalized_evidence = normalize_for_match(evidence)
    normalized_document = normalize_for_match(document_text)
    if not normalized_evidence:
        return False
    if normalized_evidence in normalized_document:
        return True
    document_digits = set(distinctive_numeric_tokens(document_text))
    return any(
        token in document_digits for token in distinctive_numeric_tokens(evidence)
    )


def read_document_texts(manifest: Mapping[str, Path | None]) -> dict[str, str]:
    texts: dict[str, str] = {}
    for doc_name, path in manifest.items():
        if path is None or not Path(path).is_file():
            continue
        texts[doc_name] = Path(path).read_text(encoding="utf-8")
    return texts


def grounding_match_rate(
    records: Sequence[dict[str, Any]], texts: Mapping[str, str]
) -> tuple[int, int, float]:
    checked = 0
    matched = 0
    for record in records:
        evidence = record.get("evidence_text") or evidence_text(record.get("evidence"))
        document = texts.get(str(record.get("doc_name")))
        if not evidence or not document:
            continue
        checked += 1
        if evidence_is_grounded(evidence, document):
            matched += 1
    rate = 100.0 * matched / checked if checked else 0.0
    return matched, checked, rate


def write_missing_docs(missing: Sequence[str], path: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(sorted(missing))
    destination.write_text(body + "\n" if body else "", encoding="utf-8")


def load_financebench() -> list[dict[str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset(FINANCEBENCH_DATASET, split=FINANCEBENCH_SPLIT)
    return [dict(record) for record in dataset]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the FinanceBench held-out evaluation set."
    )
    parser.add_argument("--pdf-dir", required=True)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    parser.add_argument("--missing-docs", default=DEFAULT_MISSING_DOCS_PATH)
    parser.add_argument("--answer-types-hash", default=DEFAULT_ANSWER_TYPES_HASH_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    set_seed(args.seed)
    raw_records = load_financebench()
    eval_records = build_eval_records(raw_records)
    write_jsonl(eval_records, args.output)
    digest = write_answer_type_hash(eval_records, args.answer_types_hash)
    doc_names = referenced_doc_names(eval_records)
    manifest = extract_documents(doc_names, args.pdf_dir, args.raw_dir)
    missing, missing_doc_pct = verify_documents(manifest)
    write_missing_docs(missing, args.missing_docs)
    affected, affected_pct = affected_questions(eval_records, missing)
    matched, checked, grounding_pct = grounding_match_rate(
        eval_records, read_document_texts(manifest)
    )
    print(f"records={len(eval_records)} documents={len(doc_names)}")
    print(f"answer_types_sha256={digest}")
    print(
        f"unresolved_docs={len(missing)}/{len(doc_names)} "
        f"({missing_doc_pct:.1f}%) "
        f"affected_questions={len(affected)}/{len(eval_records)} "
        f"({affected_pct:.1f}%)"
    )
    print(f"grounding_matches={matched}/{checked} ({grounding_pct:.1f}%)")
    if affected_pct > BLOCKER_QUESTION_THRESHOLD_PCT:
        raise SystemExit(
            f"BLOCKER: {affected_pct:.1f}% of questions have unresolved documents "
            f"(threshold {BLOCKER_QUESTION_THRESHOLD_PCT:.1f}%)"
        )


if __name__ == "__main__":
    main()
