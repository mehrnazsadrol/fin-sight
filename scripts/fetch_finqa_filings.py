from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import requests

from src.rag.chunker import chunk_document
from src.rag.edgar_fetcher import EdgarError, EdgarFetcher
from src.rag.parser import UnsupportedDocumentError, parse_document
from src.utils.seed import DEFAULT_SEED, set_seed

logger = logging.getLogger(__name__)

RAW_PATH = "data/finqa_train_raw.json"
MANIFEST_PATH = "data/index_manifest.json"
DEFAULT_OUT_DIR = "data/finqa_sec"
MIN_YEAR = 2009
FORM_TYPE = "10-K"
SOURCE_SET_FINQA = "finqa"
FILING_YEAR_OFFSETS = (1, 0)
REPORT_EVERY = 25
FETCH_ERRORS = (EdgarError, UnsupportedDocumentError, requests.RequestException)


def finqa_key(record_id: str) -> tuple[str, int] | None:
    parts = record_id.split("/")
    if len(parts) < 2 or not parts[1].isdigit():
        return None
    return parts[0].upper(), int(parts[1])


def eval_tickers(manifest: Mapping[str, Any]) -> set[str]:
    return {
        str(document["ticker"]).upper()
        for document in manifest["documents"]
        if document.get("source_set") == "eval"
    }


def select_filing_keys(
    record_ids: Iterable[str],
    excluded_tickers: set[str],
    min_year: int = MIN_YEAR,
) -> Counter[tuple[str, int]]:
    keys: Counter[tuple[str, int]] = Counter()
    for record_id in record_ids:
        key = finqa_key(record_id)
        if key is None:
            continue
        ticker, year = key
        if ticker in excluded_tickers or year < min_year:
            continue
        keys[key] += 1
    return keys


def candidate_filings(
    filings: Sequence[Mapping[str, str]],
    year: int,
    offsets: Sequence[int] = FILING_YEAR_OFFSETS,
) -> list[dict[str, str]]:
    wanted = [str(year + offset) for offset in offsets]
    chosen: list[dict[str, str]] = []
    for filing_year in wanted:
        for filing in filings:
            if filing["filing_date"].startswith(filing_year):
                chosen.append(dict(filing))
    return chosen


def filing_stem(ticker: str, year: int, accession: str) -> str:
    return f"{ticker}_{year}_{accession.replace('-', '')}"


def filing_chunks(
    path: str | Path,
    ticker: str,
    year: int,
    filing: Mapping[str, str],
    tokenizer: Any | None = None,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    parsed = parse_document(path)
    records = chunk_document(
        parsed.sections,
        ticker=ticker,
        filing=FORM_TYPE,
        fy=year,
        parse_path=parsed.parse_path,
        source_set=SOURCE_SET_FINQA,
        tokenizer=tokenizer,
    )
    stem = filing_stem(ticker, year, filing["accession"])
    for index, record in enumerate(records):
        record["chunk_id"] = f"{stem}_{index}"
        record["accession"] = filing["accession"]
        record["filing_date"] = filing["filing_date"]
        record["fallback_used"] = parsed.fallback_used
    return parsed.sections, records


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    temp.replace(path)


def fetch_key(
    fetcher: EdgarFetcher,
    filings_by_ticker: dict[str, list[dict[str, str]]],
    ticker: str,
    year: int,
    out_dir: Path,
    raw_dir: Path,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    if ticker not in filings_by_ticker:
        try:
            filings_by_ticker[ticker] = fetcher.get_filing_index(ticker, FORM_TYPE)
        except (EdgarError, requests.RequestException) as error:
            filings_by_ticker[ticker] = []
            logger.warning("No filing index for %s: %s", ticker, error)
    candidates = candidate_filings(filings_by_ticker[ticker], year)
    result: dict[str, Any] = {
        "ticker": ticker,
        "year": year,
        "filings": [],
        "status": "no_filing" if not candidates else "ok",
    }
    for filing in candidates:
        stem = filing_stem(ticker, year, filing["accession"])
        chunks_path = out_dir / "chunks" / f"{stem}.jsonl"
        sections_path = out_dir / "sections" / f"{stem}.json"
        entry = {"accession": filing["accession"], "filing_date": filing["filing_date"]}
        if chunks_path.exists() and sections_path.exists():
            entry["status"] = "cached"
            result["filings"].append(entry)
            continue
        try:
            raw_path = fetcher.download_filing(
                filing["accession"],
                filing["primary_document"],
                filing["cik"],
                out_dir=str(raw_dir),
            )
            sections, records = filing_chunks(raw_path, ticker, year, filing, tokenizer)
        except FETCH_ERRORS as error:
            entry["status"] = f"error: {error}"
            result["filings"].append(entry)
            continue
        sections_path.parent.mkdir(parents=True, exist_ok=True)
        sections_path.write_text(json.dumps(sections))
        write_jsonl(chunks_path, records)
        entry["status"] = "fetched"
        entry["n_chunks"] = len(records)
        result["filings"].append(entry)
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=RAW_PATH)
    parser.add_argument("--manifest", default=MANIFEST_PATH)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--raw-dir", default="data/raw_finqa")
    parser.add_argument("--min-year", type=int, default=MIN_YEAR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def fetch_summary(
    keys: Counter[tuple[str, int]],
    ordered: Sequence[tuple[str, int]],
    excluded: set[str],
    min_year: int,
    report: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "n_keys": len(ordered),
        "n_keys_done": len(report),
        "complete": len(report) == len(ordered),
        "n_questions": sum(keys[key] for key in ordered),
        "excluded_tickers": sorted(excluded),
        "min_year": min_year,
        "status_counts": dict(Counter(result["status"] for result in report)),
        "keys": list(report),
    }


def write_report(out_dir: Path, summary: Mapping[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "fetch_report.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    from src.rag.chunker import get_tokenizer

    logging.basicConfig(level=logging.INFO, force=True)
    args = parse_args(argv)
    set_seed(args.seed)
    raw = json.loads(Path(args.raw).read_text())
    manifest = json.loads(Path(args.manifest).read_text())
    excluded = eval_tickers(manifest)
    keys = select_filing_keys((record["id"] for record in raw), excluded, args.min_year)
    ordered = sorted(keys)
    if args.limit is not None:
        ordered = ordered[: args.limit]
    out_dir = Path(args.out_dir)
    raw_dir = Path(args.raw_dir)
    fetcher = EdgarFetcher()
    tokenizer = get_tokenizer()
    filings_by_ticker: dict[str, list[dict[str, str]]] = {}
    report: list[dict[str, Any]] = []
    for index, (ticker, year) in enumerate(ordered, start=1):
        result = fetch_key(
            fetcher, filings_by_ticker, ticker, year, out_dir, raw_dir, tokenizer
        )
        result["n_questions"] = keys[(ticker, year)]
        report.append(result)
        if index % REPORT_EVERY == 0:
            write_report(
                out_dir, fetch_summary(keys, ordered, excluded, args.min_year, report)
            )
            logger.info("Fetched %d/%d filing keys", index, len(ordered))
    summary = fetch_summary(keys, ordered, excluded, args.min_year, report)
    write_report(out_dir, summary)
    logger.info("Fetch status: %s", summary["status_counts"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
