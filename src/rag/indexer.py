from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

from src.rag.chunker import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
    SOURCE_SET_CORPUS,
    SOURCE_SET_EVAL,
    chunk_document,
)
from src.rag.parser import (
    HTML_SUFFIXES,
    TEXT_SUFFIXES,
    UnsupportedDocumentError,
    parse_document,
)
from src.utils.seed import DEFAULT_SEED, set_seed

DEFAULT_RAW_DIR = "data/raw"
DEFAULT_DB_PATH = "data/chroma_db"
DEFAULT_MANIFEST = "data/index_manifest.json"
DEFAULT_TICKERS_CACHE = "data/company_tickers.json"

COLLECTION_NAME = "finsight_filings"
COLLECTION_METADATA = {"hnsw:space": "cosine"}
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 64
UPSERT_BATCH_SIZE = 500

CHROMA_METADATA_KEYS = (
    "ticker",
    "filing",
    "fy",
    "section",
    "chunk_id",
    "parse_path",
    "source_set",
    "doc_slug",
)

SLUG_TO_TICKER = {
    "3M": "MMM",
    "ACTIVISIONBLIZZARD": "ATVI",
    "ADOBE": "ADBE",
    "AES": "AES",
    "AMAZON": "AMZN",
    "AMCOR": "AMCR",
    "AMD": "AMD",
    "AMERICANEXPRESS": "AXP",
    "AMERICANWATERWORKS": "AWK",
    "BESTBUY": "BBY",
    "BLOCK": "XYZ",
    "BOEING": "BA",
    "COCACOLA": "KO",
    "CORNING": "GLW",
    "COSTCO": "COST",
    "CVSHEALTH": "CVS",
    "FOOTLOCKER": "FL",
    "GENERALMILLS": "GIS",
    "JOHNSON_JOHNSON": "JNJ",
    "JPMORGAN": "JPM",
    "KRAFTHEINZ": "KHC",
    "LOCKHEEDMARTIN": "LMT",
    "MGMRESORTS": "MGM",
    "MICROSOFT": "MSFT",
    "NETFLIX": "NFLX",
    "NIKE": "NKE",
    "PAYPAL": "PYPL",
    "PEPSICO": "PEP",
    "PFIZER": "PFE",
    "ULTABEAUTY": "ULTA",
    "VERIZON": "VZ",
    "WALMART": "WMT",
}

_PERIOD = re.compile(r"^\d{4}(?:Q\d)?$")
_DATED = re.compile(r"dated[-_](\d{4}-\d{2}-\d{2})")
_YEAR = re.compile(r"(?:19|20)\d{2}")
_TEN_Q = re.compile(r"10[-_]?q", re.IGNORECASE)
_FORM_MAP = {"10K": "10-K", "10Q": "10-Q", "8K": "8-K"}


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEncoder:
    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        batch_size: int = EMBEDDING_BATCH_SIZE,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._model: Any | None = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
        )
        return [[float(value) for value in vector] for vector in vectors]


@dataclass(frozen=True)
class LoadedDocument:
    name: str
    ticker: str
    fy: str
    form: str
    source_set: str
    chunks: list[dict[str, Any]]
    doc_slug: str = ""


def _normalize_form(token: str) -> str:
    upper = token.upper()
    return _FORM_MAP.get(upper, upper)


def parse_eval_doc_name(doc_name: str) -> tuple[str, str, str]:
    parts = doc_name.split("_")
    period_index: int | None = None
    for index, part in enumerate(parts):
        if _PERIOD.match(part):
            period_index = index
            break
    if period_index is None or period_index == 0:
        raise ValueError(f"Cannot parse FinanceBench doc_name {doc_name!r}.")
    ticker = "_".join(parts[:period_index]).upper()
    fy = parts[period_index]
    dated = _DATED.search(doc_name)
    if dated:
        fy = dated.group(1)
    form_token = parts[period_index + 1] if period_index + 1 < len(parts) else ""
    return ticker, fy, _normalize_form(form_token)


def build_cik_ticker_map(raw: Mapping[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for entry in raw.values():
        mapping.setdefault(str(int(entry["cik_str"])), str(entry["ticker"]).upper())
    return mapping


def load_cik_ticker_map(
    cache_path: str | Path = DEFAULT_TICKERS_CACHE,
) -> dict[str, str]:
    path = Path(cache_path)
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        return build_cik_ticker_map(raw)
    from src.rag.edgar_fetcher import EdgarFetcher

    raw = EdgarFetcher().fetch_company_tickers()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw), encoding="utf-8")
    return build_cik_ticker_map(raw)


def resolve_ticker_from_cik(cik: str, cik_to_ticker: Mapping[str, str]) -> str:
    key = str(int(cik)) if cik.isdigit() else cik
    ticker = cik_to_ticker.get(key)
    if ticker:
        return ticker.upper()
    return f"CIK{cik}"


def parse_corpus_filename(filename: str) -> tuple[str, str, str]:
    stem = Path(filename).stem
    parts = stem.split("_")
    cik = parts[0]
    accession = parts[1] if len(parts) >= 2 else ""
    slug = "_".join(parts[2:]) if len(parts) >= 3 else ""
    return cik, accession, slug


def corpus_fiscal_year(slug: str, accession: str) -> str:
    match = _YEAR.search(slug)
    if match:
        return match.group(0)
    if len(accession) >= 12 and accession[10:12].isdigit():
        return str(2000 + int(accession[10:12]))
    return "unknown"


def derive_corpus_metadata(
    filename: str, cik_to_ticker: Mapping[str, str]
) -> tuple[str, str, str]:
    cik, accession, slug = parse_corpus_filename(filename)
    ticker = resolve_ticker_from_cik(cik, cik_to_ticker)
    fy = corpus_fiscal_year(slug, accession)
    form = "10-Q" if _TEN_Q.search(slug) else "10-K"
    return ticker, fy, form


def resolve_eval_ticker(slug: str) -> str:
    ticker = SLUG_TO_TICKER.get(slug)
    if ticker is None:
        raise ValueError(
            f"FinanceBench slug {slug!r} has no SEC symbol in SLUG_TO_TICKER; "
            "add a hand-checked entry before indexing."
        )
    return ticker


def derive_document_metadata(
    path: str | Path, cik_to_ticker: Mapping[str, str]
) -> tuple[str, str, str, str, str]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in HTML_SUFFIXES:
        ticker, fy, form = derive_corpus_metadata(file_path.name, cik_to_ticker)
        return ticker, fy, form, SOURCE_SET_CORPUS, ""
    if suffix in TEXT_SUFFIXES:
        slug, fy, form = parse_eval_doc_name(file_path.stem)
        return resolve_eval_ticker(slug), fy, form, SOURCE_SET_EVAL, slug
    raise UnsupportedDocumentError(
        f"Unsupported document extension {file_path.suffix!r} for {file_path.name!r}."
    )


def assign_chroma_ids(chunks: list[dict[str, Any]], id_prefix: str | None) -> None:
    for chunk in chunks:
        if id_prefix is None:
            chunk["chroma_id"] = chunk["chunk_id"]
        else:
            index = chunk["chunk_id"].rsplit("_", 1)[1]
            chunk["chroma_id"] = f"{id_prefix}_{chunk['section']}_{index}"


def load_documents(
    raw_dir: str | Path,
    cik_to_ticker: Mapping[str, str] | None = None,
    tokenizer: Any | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[LoadedDocument]:
    mapping = cik_to_ticker or {}
    directory = Path(raw_dir)
    documents: list[LoadedDocument] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in HTML_SUFFIXES + TEXT_SUFFIXES:
            continue
        ticker, fy, form, source_set, doc_slug = derive_document_metadata(path, mapping)
        if source_set == SOURCE_SET_CORPUS:
            cik, accession, _ = parse_corpus_filename(path.name)
            id_prefix: str | None = f"{cik}_{accession}"
        else:
            id_prefix = path.stem
        parsed = parse_document(path)
        chunks = chunk_document(
            parsed.sections,
            ticker=ticker,
            filing=form,
            fy=fy,
            parse_path=parsed.parse_path,
            source_set=source_set,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            tokenizer=tokenizer,
        )
        for chunk in chunks:
            chunk["doc_slug"] = doc_slug
        assign_chroma_ids(chunks, id_prefix)
        documents.append(
            LoadedDocument(
                name=path.stem,
                ticker=ticker,
                fy=fy,
                form=form,
                source_set=source_set,
                chunks=chunks,
                doc_slug=doc_slug,
            )
        )
    return documents


def flatten_chunks(documents: list[LoadedDocument]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for document in documents:
        chunks.extend(document.chunks)
    return chunks


def chunk_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    return {key: chunk[key] for key in CHROMA_METADATA_KEYS}


def build_manifest(documents: list[LoadedDocument]) -> dict[str, Any]:
    ordered = sorted(documents, key=lambda document: document.name)
    entries = [
        {
            "document": document.name,
            "ticker": document.ticker,
            "doc_slug": document.doc_slug,
            "fy": document.fy,
            "form": document.form,
            "source_set": document.source_set,
            "chunk_count": len(document.chunks),
        }
        for document in ordered
    ]
    corpus_chunks = sum(
        len(document.chunks)
        for document in documents
        if document.source_set == SOURCE_SET_CORPUS
    )
    eval_chunks = sum(
        len(document.chunks)
        for document in documents
        if document.source_set == SOURCE_SET_EVAL
    )
    return {
        "documents": entries,
        "totals": {
            "documents": len(entries),
            "chunks": corpus_chunks + eval_chunks,
            "corpus_chunks": corpus_chunks,
            "eval_chunks": eval_chunks,
        },
    }


def write_manifest(
    documents: list[LoadedDocument],
    manifest_path: str | Path,
) -> dict[str, Any]:
    manifest = build_manifest(documents)
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def get_collection(client: Any, name: str = COLLECTION_NAME) -> Any:
    return client.get_or_create_collection(name=name, metadata=COLLECTION_METADATA)


def recreate_collection(client: Any, name: str = COLLECTION_NAME) -> Any:
    try:
        client.delete_collection(name)
    except Exception:
        pass
    return client.create_collection(name=name, metadata=COLLECTION_METADATA)


def upsert_chunks(
    collection: Any,
    chunks: list[dict[str, Any]],
    encoder: Encoder,
    batch_size: int = UPSERT_BATCH_SIZE,
) -> int:
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        documents = [chunk["text"] for chunk in batch]
        collection.upsert(
            ids=[chunk.get("chroma_id", chunk["chunk_id"]) for chunk in batch],
            embeddings=encoder.encode(documents),
            documents=documents,
            metadatas=[chunk_metadata(chunk) for chunk in batch],
        )
    return len(chunks)


def verify_filter(collection: Any, field: str, value: str) -> bool:
    result = collection.get(where={field: value})
    metadatas = result.get("metadatas") or []
    if not metadatas:
        return False
    return all(metadata.get(field) == value for metadata in metadatas)


def build_index(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    db_path: str | Path = DEFAULT_DB_PATH,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    encoder: Encoder | None = None,
    tokenizer: Any | None = None,
    batch_size: int = UPSERT_BATCH_SIZE,
    cik_to_ticker: Mapping[str, str] | None = None,
    tickers_cache: str | Path = DEFAULT_TICKERS_CACHE,
) -> int:
    import chromadb

    mapping = (
        cik_to_ticker
        if cik_to_ticker is not None
        else load_cik_ticker_map(tickers_cache)
    )
    documents = load_documents(raw_dir, mapping, tokenizer=tokenizer)
    chunks = flatten_chunks(documents)
    active_encoder = encoder if encoder is not None else SentenceTransformerEncoder()
    client = chromadb.PersistentClient(path=str(db_path))
    collection = recreate_collection(client)
    upsert_chunks(collection, chunks, active_encoder, batch_size=batch_size)
    write_manifest(documents, manifest_path)
    return collection.count()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed and index SEC filing chunks into ChromaDB."
    )
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    set_seed(args.seed)
    total = build_index(
        raw_dir=args.raw_dir,
        db_path=args.db_path,
        manifest_path=args.manifest,
    )
    print(f"Indexed {total} chunks into {args.db_path}")


if __name__ == "__main__":
    main()
