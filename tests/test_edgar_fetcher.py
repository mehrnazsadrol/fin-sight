from __future__ import annotations

import threading
import time

import pytest
import responses

from src.rag.edgar_fetcher import (
    DEFAULT_USER_AGENT,
    SUBMISSIONS_URL,
    TICKERS_URL,
    EdgarFetcher,
    NotFoundError,
    RateLimiter,
    RetryExhausted,
    get_user_agent,
)

CIK = 320193
ACCESSION = "0000320193-22-000108"
PRIMARY_DOC = "aapl-20220924.htm"
ARCHIVE_URL = (
    f"https://www.sec.gov/Archives/edgar/data/{CIK}/"
    f"{ACCESSION.replace('-', '')}/{PRIMARY_DOC}"
)

TICKERS_BODY = {
    "0": {"cik_str": CIK, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corp"},
}

SUBMISSIONS_BODY = {
    "filings": {
        "recent": {
            "form": ["10-K", "10-Q", "10-K"],
            "accessionNumber": [
                ACCESSION,
                "0000320193-22-000059",
                "0000320193-21-000105",
            ],
            "primaryDocument": [PRIMARY_DOC, "aapl-20220625.htm", "aapl-20210925.htm"],
            "filingDate": ["2022-10-28", "2022-07-29", "2021-10-29"],
        }
    }
}


def _fast_fetcher() -> EdgarFetcher:
    return EdgarFetcher(rate_limiter=RateLimiter(max_per_second=100000))


def test_default_user_agent_used_when_env_unset(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    assert get_user_agent() == DEFAULT_USER_AGENT


def test_custom_user_agent_read_from_env(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "Test Runner (test@example.com)")
    assert get_user_agent() == "Test Runner (test@example.com)"


@responses.activate
def test_user_agent_header_present_on_every_request(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "Test Runner (test@example.com)")
    responses.add(responses.GET, TICKERS_URL, json=TICKERS_BODY, status=200)
    responses.add(
        responses.GET,
        SUBMISSIONS_URL.format(cik=CIK),
        json=SUBMISSIONS_BODY,
        status=200,
    )

    fetcher = _fast_fetcher()
    filings = fetcher.get_filing_index("AAPL", form_type="10-K", year=2022)

    assert len(filings) == 1
    assert filings[0]["accession"] == ACCESSION
    assert filings[0]["primary_document"] == PRIMARY_DOC
    assert len(responses.calls) == 2
    for call in responses.calls:
        assert call.request.headers["User-Agent"] == "Test Runner (test@example.com)"


def test_rate_limiter_caps_burst_at_or_below_eight_per_second():
    limiter = RateLimiter(max_per_second=8)
    burst = 8
    start = time.monotonic()
    threads = [threading.Thread(target=limiter.acquire) for _ in range(burst)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.monotonic() - start

    minimum_expected = (burst - 1) / 8.0
    assert elapsed >= minimum_expected * 0.9
    observed_rate = (burst - 1) / elapsed
    assert observed_rate <= 8.0 * 1.05


@responses.activate
def test_429_triggers_backoff_then_eventual_success(monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _seconds: None)
    responses.add(responses.GET, TICKERS_URL, status=429)
    responses.add(responses.GET, TICKERS_URL, json=TICKERS_BODY, status=200)
    responses.add(
        responses.GET,
        SUBMISSIONS_URL.format(cik=CIK),
        json=SUBMISSIONS_BODY,
        status=200,
    )

    fetcher = _fast_fetcher()
    filings = fetcher.get_filing_index("AAPL", form_type="10-K", year=2022)

    assert len(filings) == 1
    assert len(responses.calls) == 3


@responses.activate
def test_429_that_never_recovers_raises_retry_exhausted(monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _seconds: None)
    responses.add(responses.GET, TICKERS_URL, status=429)

    fetcher = _fast_fetcher()
    with pytest.raises(RetryExhausted):
        fetcher.get_filing_index("AAPL", form_type="10-K", year=2022)

    assert len(responses.calls) == 3


@responses.activate
def test_unknown_ticker_raises_not_found():
    responses.add(responses.GET, TICKERS_URL, json=TICKERS_BODY, status=200)

    fetcher = _fast_fetcher()
    with pytest.raises(NotFoundError):
        fetcher.get_filing_index("ZZZZ", form_type="10-K", year=2022)


@responses.activate
def test_missing_document_download_raises_not_found(tmp_path):
    responses.add(responses.GET, ARCHIVE_URL, status=404)

    fetcher = _fast_fetcher()
    with pytest.raises(NotFoundError):
        fetcher.download_filing(
            accession=ACCESSION,
            primary_document=PRIMARY_DOC,
            cik=CIK,
            out_dir=str(tmp_path / "raw"),
        )


@responses.activate
def test_download_filing_writes_file(tmp_path):
    responses.add(responses.GET, ARCHIVE_URL, body=b"<html>10-K</html>", status=200)

    fetcher = _fast_fetcher()
    destination = fetcher.download_filing(
        accession=ACCESSION,
        primary_document=PRIMARY_DOC,
        cik=CIK,
        out_dir=str(tmp_path / "raw"),
    )

    assert destination.exists()
    assert destination.read_bytes() == b"<html>10-K</html>"
