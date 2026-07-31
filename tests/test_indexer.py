from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.rag.chunker import SOURCE_SET_CORPUS, SOURCE_SET_EVAL
from src.rag.indexer import (
    CHROMA_METADATA_KEYS,
    COLLECTION_NAME,
    SLUG_TO_TICKER,
    LoadedDocument,
    assign_chroma_ids,
    build_cik_ticker_map,
    build_manifest,
    corpus_fiscal_year,
    derive_corpus_metadata,
    derive_document_metadata,
    get_collection,
    load_cik_ticker_map,
    load_documents,
    parse_corpus_filename,
    parse_eval_doc_name,
    recreate_collection,
    resolve_eval_ticker,
    resolve_ticker_from_cik,
    upsert_chunks,
    verify_filter,
    write_manifest,
)

FAKE_CIK_MAP = {
    "320193": "AAPL",
    "789019": "MSFT",
    "24741": "GLW",
    "40704": "DD",
}

try:
    import chromadb

    HAS_CHROMA = True
except ImportError:
    chromadb = None
    HAS_CHROMA = False

requires_chroma = pytest.mark.skipif(
    not HAS_CHROMA, reason="chromadb is not installed in this environment"
)

EMBED_DIM = 8


class FakeTokenizer:
    def __init__(self) -> None:
        self.index: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = []
        for word in text.split():
            self.index.setdefault(word, len(self.index))
            ids.append(self.index[word])
        return ids

    def decode(self, token_ids: list[int]) -> str:
        reverse = {value: key for key, value in self.index.items()}
        return " ".join(reverse[token_id] for token_id in token_ids)


class FakeEmbedder:
    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append([digest[i % len(digest)] / 255.0 for i in range(self.dim)])
        return vectors


def make_chunk(chunk_id: str, ticker: str, source_set: str, text: str) -> dict:
    return {
        "text": text,
        "ticker": ticker,
        "filing": "10-K",
        "fy": "2022",
        "section": "item_1",
        "chunk_id": chunk_id,
        "parse_path": "html",
        "source_set": source_set,
        "doc_slug": "",
    }


def make_collection():
    client = chromadb.EphemeralClient()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    return get_collection(client)


def test_parse_eval_doc_name_variants() -> None:
    assert parse_eval_doc_name("3M_2018_10K") == ("3M", "2018", "10-K")
    assert parse_eval_doc_name("CORNING_2022_10K") == ("CORNING", "2022", "10-K")
    assert parse_eval_doc_name("Pfizer_2023Q2_10Q") == ("PFIZER", "2023Q2", "10-Q")
    assert parse_eval_doc_name("JOHNSON_JOHNSON_2022_10K") == (
        "JOHNSON_JOHNSON",
        "2022",
        "10-K",
    )
    assert parse_eval_doc_name("MGMRESORTS_2022Q4_EARNINGS") == (
        "MGMRESORTS",
        "2022Q4",
        "EARNINGS",
    )
    assert parse_eval_doc_name("AMCOR_2022_8K_dated-2022-07-01") == (
        "AMCOR",
        "2022-07-01",
        "8-K",
    )


def test_parse_eval_doc_name_dated_8ks_get_distinct_fy() -> None:
    first = parse_eval_doc_name("PEPSICO_2023_8K_dated-2023-05-05")
    second = parse_eval_doc_name("PEPSICO_2023_8K_dated-2023-05-30")
    assert first == ("PEPSICO", "2023-05-05", "8-K")
    assert second == ("PEPSICO", "2023-05-30", "8-K")
    assert first[1] != second[1]


def test_parse_eval_doc_name_rejects_missing_period() -> None:
    with pytest.raises(ValueError):
        parse_eval_doc_name("NOPERIOD_HERE")


def test_derive_corpus_metadata_clean() -> None:
    assert derive_corpus_metadata(
        "320193_000032019322000108_aapl-20220924.htm", FAKE_CIK_MAP
    ) == ("AAPL", "2022", "10-K")
    assert derive_corpus_metadata(
        "789019_000156459022026876_msft-10k_20220630.htm", FAKE_CIK_MAP
    ) == ("MSFT", "2022", "10-K")
    assert derive_corpus_metadata(
        "24741_000143774922003247_glw20211231_10k.htm", FAKE_CIK_MAP
    ) == ("GLW", "2021", "10-K")


def test_derive_corpus_metadata_fy_from_accession_when_slug_has_no_date() -> None:
    assert derive_corpus_metadata(
        "40704_000119312519184675_d725716d10k.htm", FAKE_CIK_MAP
    ) == ("DD", "2019", "10-K")
    assert derive_corpus_metadata(
        "40704_000119312520186469_d89717d10k.htm", FAKE_CIK_MAP
    ) == ("DD", "2020", "10-K")
    assert derive_corpus_metadata(
        "40704_000119312522185257_d313744d10k.htm", FAKE_CIK_MAP
    ) == ("DD", "2022", "10-K")


def test_derive_corpus_metadata_absent_cik_falls_back_to_cik_string() -> None:
    ticker, fy, form = derive_corpus_metadata(
        "99999_000119312519184675_d725716d10k.htm", FAKE_CIK_MAP
    )
    assert ticker == "CIK99999"
    assert fy == "2019"
    assert form == "10-K"


def test_parse_corpus_filename_splits_cik_accession_slug() -> None:
    assert parse_corpus_filename("40704_000119312519184675_d725716d10k.htm") == (
        "40704",
        "000119312519184675",
        "d725716d10k",
    )


def test_corpus_fiscal_year_prefers_slug_date() -> None:
    assert corpus_fiscal_year("aapl-20220924", "000032019322000108") == "2022"
    assert corpus_fiscal_year("d725716d10k", "000119312519184675") == "2019"
    assert corpus_fiscal_year("", "") == "unknown"


def test_resolve_ticker_from_cik() -> None:
    assert resolve_ticker_from_cik("320193", FAKE_CIK_MAP) == "AAPL"
    assert resolve_ticker_from_cik("00320193", FAKE_CIK_MAP) == "AAPL"
    assert resolve_ticker_from_cik("99999", FAKE_CIK_MAP) == "CIK99999"


def test_build_cik_ticker_map_inverts_sec_payload() -> None:
    raw = {
        "0": {"cik_str": 320193, "ticker": "aapl", "title": "Apple Inc."},
        "1": {"cik_str": 40704, "ticker": "DD", "title": "DuPont"},
    }
    assert build_cik_ticker_map(raw) == {"320193": "AAPL", "40704": "DD"}


def test_build_cik_ticker_map_keeps_primary_ticker_for_multiclass_cik() -> None:
    raw = {
        "0": {"cik_str": 12927, "ticker": "BA", "title": "Boeing"},
        "1": {"cik_str": 12927, "ticker": "BA-PA", "title": "Boeing pref"},
    }
    assert build_cik_ticker_map(raw) == {"12927": "BA"}


def test_load_cik_ticker_map_reads_cache_offline(tmp_path: Path) -> None:
    cache = tmp_path / "company_tickers.json"
    cache.write_text(
        json.dumps({"0": {"cik_str": 40704, "ticker": "DD", "title": "DuPont"}}),
        encoding="utf-8",
    )
    assert load_cik_ticker_map(cache) == {"40704": "DD"}


def test_derive_document_metadata_dispatch() -> None:
    assert derive_document_metadata("data/raw/3M_2018_10K.txt", FAKE_CIK_MAP) == (
        "MMM",
        "2018",
        "10-K",
        SOURCE_SET_EVAL,
        "3M",
    )
    ticker, fy, form, source_set, doc_slug = derive_document_metadata(
        "data/raw/320193_000032019322000108_aapl-20220924.htm", FAKE_CIK_MAP
    )
    assert (ticker, source_set, doc_slug) == ("AAPL", SOURCE_SET_CORPUS, "")


def test_resolve_eval_ticker() -> None:
    assert resolve_eval_ticker("COCACOLA") == "KO"
    assert resolve_eval_ticker("JOHNSON_JOHNSON") == "JNJ"
    with pytest.raises(ValueError):
        resolve_eval_ticker("TESTCO")


def test_slug_map_values_are_sec_symbols() -> None:
    for slug, ticker in SLUG_TO_TICKER.items():
        assert slug == slug.upper() and slug
        assert ticker == ticker.upper() and ticker
        assert not ticker.startswith("CIK")


def test_dual_labelled_companies_converge() -> None:
    expected = {
        "3M": "MMM",
        "GENERALMILLS": "GIS",
        "CORNING": "GLW",
        "COCACOLA": "KO",
        "AMERICANEXPRESS": "AXP",
        "PEPSICO": "PEP",
    }
    for slug, ticker in expected.items():
        assert SLUG_TO_TICKER[slug] == ticker


def test_load_documents_txt_metadata(tmp_path: Path) -> None:
    body = "\n".join(f"Sentence number {i} about revenue growth." for i in range(60))
    (tmp_path / "MICROSOFT_2020_10K.txt").write_text(body, encoding="utf-8")
    documents = load_documents(
        tmp_path,
        FAKE_CIK_MAP,
        tokenizer=FakeTokenizer(),
        max_tokens=20,
        overlap_tokens=5,
    )
    assert len(documents) == 1
    document = documents[0]
    assert document.ticker == "MSFT"
    assert document.doc_slug == "MICROSOFT"
    assert document.source_set == SOURCE_SET_EVAL
    assert document.chunks
    for chunk in document.chunks:
        assert set(CHROMA_METADATA_KEYS).issubset(chunk.keys())
        assert chunk["source_set"] == SOURCE_SET_EVAL
        assert chunk["ticker"] == "MSFT"
        assert chunk["doc_slug"] == "MICROSOFT"
        assert chunk["chroma_id"].startswith("MICROSOFT_2020_10K_")


def test_assign_chroma_ids_keys_on_prefix_not_chunk_id() -> None:
    chunks = [
        make_chunk("D_unknown_item_1_0", "D", SOURCE_SET_CORPUS, "a"),
        make_chunk("D_unknown_item_1_1", "D", SOURCE_SET_CORPUS, "b"),
    ]
    chunks[0]["section"] = "item_1"
    chunks[1]["section"] = "item_1"
    chunks[1]["chunk_id"] = "D_unknown_item_1_1"
    assign_chroma_ids(chunks, "40704_000119312519184675")
    assert chunks[0]["chroma_id"] == "40704_000119312519184675_item_1_0"
    assert chunks[1]["chroma_id"] == "40704_000119312519184675_item_1_1"


def test_corpus_docs_with_colliding_ticker_fy_get_distinct_chroma_ids(
    tmp_path: Path,
) -> None:
    body = "<html><body><p>" + ("revenue growth analysis " * 40) + "</p></body></html>"
    (tmp_path / "99999_000000000019000001_alpha10k.htm").write_text(
        body, encoding="utf-8"
    )
    (tmp_path / "99999_000000000019000002_bravo10k.htm").write_text(
        body, encoding="utf-8"
    )
    documents = load_documents(
        tmp_path, {}, tokenizer=FakeTokenizer(), max_tokens=20, overlap_tokens=5
    )
    assert len(documents) == 2
    chunk_ids_a = {chunk["chunk_id"] for chunk in documents[0].chunks}
    chunk_ids_b = {chunk["chunk_id"] for chunk in documents[1].chunks}
    assert chunk_ids_a & chunk_ids_b
    all_chroma_ids = [
        chunk["chroma_id"] for document in documents for chunk in document.chunks
    ]
    assert len(all_chroma_ids) == len(set(all_chroma_ids))
    chroma_ids_a = {chunk["chroma_id"] for chunk in documents[0].chunks}
    chroma_ids_b = {chunk["chroma_id"] for chunk in documents[1].chunks}
    assert not (chroma_ids_a & chroma_ids_b)


def test_eval_docs_with_colliding_ticker_fy_get_distinct_chroma_ids(
    tmp_path: Path,
) -> None:
    body = "\n".join(f"Sentence number {i} about revenue growth." for i in range(60))
    (tmp_path / "PEPSICO_2023_8K_dated-2023-05-05.txt").write_text(
        body, encoding="utf-8"
    )
    (tmp_path / "PEPSICO_2023_8K_dated-2023-05-30.txt").write_text(
        body, encoding="utf-8"
    )
    documents = load_documents(
        tmp_path,
        FAKE_CIK_MAP,
        tokenizer=FakeTokenizer(),
        max_tokens=20,
        overlap_tokens=5,
    )
    assert len(documents) == 2
    chunk_ids_a = {chunk["chunk_id"] for chunk in documents[0].chunks}
    chunk_ids_b = {chunk["chunk_id"] for chunk in documents[1].chunks}
    assert not (chunk_ids_a & chunk_ids_b)
    all_chroma_ids = [
        chunk["chroma_id"] for document in documents for chunk in document.chunks
    ]
    assert len(all_chroma_ids) == len(set(all_chroma_ids))
    chroma_ids_a = {chunk["chroma_id"] for chunk in documents[0].chunks}
    chroma_ids_b = {chunk["chroma_id"] for chunk in documents[1].chunks}
    assert not (chroma_ids_a & chroma_ids_b)


def test_build_manifest_counts_and_order() -> None:
    documents = [
        LoadedDocument(
            "ZZZ_2022_10K",
            "ZZZ",
            "2022",
            "10-K",
            SOURCE_SET_EVAL,
            [make_chunk("z_0", "ZZZ", SOURCE_SET_EVAL, "a")],
        ),
        LoadedDocument(
            "AAA_2021_10K",
            "AAA",
            "2021",
            "10-K",
            SOURCE_SET_CORPUS,
            [
                make_chunk("a_0", "AAA", SOURCE_SET_CORPUS, "a"),
                make_chunk("a_1", "AAA", SOURCE_SET_CORPUS, "b"),
            ],
        ),
    ]
    manifest = build_manifest(documents)
    assert [entry["document"] for entry in manifest["documents"]] == [
        "AAA_2021_10K",
        "ZZZ_2022_10K",
    ]
    assert manifest["documents"][0]["chunk_count"] == 2
    assert manifest["totals"] == {
        "documents": 2,
        "chunks": 3,
        "corpus_chunks": 2,
        "eval_chunks": 1,
    }


def test_write_manifest_roundtrip(tmp_path: Path) -> None:
    documents = [
        LoadedDocument(
            "AAA_2021_10K",
            "AAA",
            "2021",
            "10-K",
            SOURCE_SET_CORPUS,
            [make_chunk("a_0", "AAA", SOURCE_SET_CORPUS, "a")],
        )
    ]
    target = tmp_path / "nested" / "index_manifest.json"
    write_manifest(documents, target)
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded["totals"]["chunks"] == 1
    assert loaded["documents"][0]["ticker"] == "AAA"


@requires_chroma
def test_upsert_includes_all_metadata_keys() -> None:
    collection = make_collection()
    chunks = [make_chunk("aapl_0", "AAPL", SOURCE_SET_CORPUS, "apple revenue")]
    upsert_chunks(collection, chunks, FakeEmbedder())
    stored = collection.get(ids=["aapl_0"])
    metadata = stored["metadatas"][0]
    assert set(CHROMA_METADATA_KEYS) == set(metadata.keys())


@requires_chroma
def test_ticker_filter_has_no_cross_ticker_leakage() -> None:
    collection = make_collection()
    chunks = [
        make_chunk("aapl_0", "AAPL", SOURCE_SET_CORPUS, "apple one"),
        make_chunk("aapl_1", "AAPL", SOURCE_SET_CORPUS, "apple two"),
        make_chunk("msft_0", "MSFT", SOURCE_SET_CORPUS, "microsoft one"),
    ]
    upsert_chunks(collection, chunks, FakeEmbedder())
    result = collection.get(where={"ticker": "AAPL"})
    assert len(result["ids"]) == 2
    assert {m["ticker"] for m in result["metadatas"]} == {"AAPL"}
    assert verify_filter(collection, "ticker", "AAPL")


@requires_chroma
def test_source_set_filter_separates_eval_from_corpus() -> None:
    collection = make_collection()
    chunks = [
        make_chunk("corp_0", "AAPL", SOURCE_SET_CORPUS, "corpus one"),
        make_chunk("eval_0", "MMM", SOURCE_SET_EVAL, "eval one"),
        make_chunk("eval_1", "MMM", SOURCE_SET_EVAL, "eval two"),
    ]
    upsert_chunks(collection, chunks, FakeEmbedder())
    result = collection.get(where={"source_set": SOURCE_SET_EVAL})
    assert {m["source_set"] for m in result["metadatas"]} == {SOURCE_SET_EVAL}
    assert len(result["ids"]) == 2
    assert verify_filter(collection, "source_set", SOURCE_SET_EVAL)


@requires_chroma
def test_upsert_is_idempotent() -> None:
    collection = make_collection()
    chunks = [
        make_chunk("aapl_0", "AAPL", SOURCE_SET_CORPUS, "apple one"),
        make_chunk("aapl_1", "AAPL", SOURCE_SET_CORPUS, "apple two"),
    ]
    upsert_chunks(collection, chunks, FakeEmbedder())
    first = collection.count()
    upsert_chunks(collection, chunks, FakeEmbedder())
    assert collection.count() == first == 2


@requires_chroma
def test_get_collection_uses_expected_name() -> None:
    collection = make_collection()
    assert collection.name == COLLECTION_NAME


@requires_chroma
def test_recreate_collection_drops_stale_chunks() -> None:
    client = chromadb.EphemeralClient()
    collection = recreate_collection(client)
    upsert_chunks(
        collection,
        [make_chunk("stale_0", "AAPL", SOURCE_SET_CORPUS, "stale")],
        FakeEmbedder(),
    )
    assert collection.count() == 1
    fresh = recreate_collection(client)
    assert fresh.count() == 0
    assert fresh.name == COLLECTION_NAME
