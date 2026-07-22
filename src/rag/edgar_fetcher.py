from __future__ import annotations

import argparse
import os
import threading
import time
from pathlib import Path

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

DEFAULT_USER_AGENT = "FinSight-Research/0.1 (contact: set SEC_USER_AGENT)"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_DOC_URL = (
    "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodashes}/{document}"
)
MAX_REQUESTS_PER_SECOND = 8
MAX_RETRIES = 3


class EdgarError(Exception):
    pass


class ForbiddenError(EdgarError):
    pass


class NotFoundError(EdgarError):
    pass


class RetryExhausted(EdgarError):
    pass


class RateLimiter:
    def __init__(self, max_per_second: int = MAX_REQUESTS_PER_SECOND) -> None:
        self._min_interval = 1.0 / float(max_per_second)
        self._lock = threading.Lock()
        self._next_available = time.monotonic()

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next_available - now
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self._next_available = max(now, self._next_available) + self._min_interval


def get_user_agent() -> str:
    return os.environ.get("SEC_USER_AGENT", DEFAULT_USER_AGENT)


def _headers() -> dict[str, str]:
    return {"User-Agent": get_user_agent()}


class _RetryableStatus(Exception):
    pass


def _filter_filings(
    page: dict,
    cik: int,
    ticker: str,
    form_type: str,
    year: int | None,
) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for form, accession, document, filing_date in zip(
        page.get("form", []),
        page.get("accessionNumber", []),
        page.get("primaryDocument", []),
        page.get("filingDate", []),
    ):
        if form != form_type:
            continue
        if year is not None and not filing_date.startswith(str(year)):
            continue
        results.append(
            {
                "cik": str(cik),
                "ticker": ticker.upper(),
                "form_type": form,
                "accession": accession,
                "primary_document": document,
                "filing_date": filing_date,
            }
        )
    return results


def _page_may_contain_year(entry: dict, year: int | None) -> bool:
    if year is None:
        return True
    filing_from = entry.get("filingFrom")
    filing_to = entry.get("filingTo")
    if filing_from and year < int(filing_from[:4]):
        return False
    if filing_to and year > int(filing_to[:4]):
        return False
    return True


class EdgarFetcher:
    def __init__(
        self,
        rate_limiter: RateLimiter | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self._rate_limiter = rate_limiter or RateLimiter()
        self._session = session or requests.Session()

    def _request(self, url: str) -> requests.Response:
        @retry(
            retry=retry_if_exception_type(_RetryableStatus),
            stop=stop_after_attempt(MAX_RETRIES),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=8.0),
            reraise=True,
        )
        def _do() -> requests.Response:
            self._rate_limiter.acquire()
            response = self._session.get(url, headers=_headers(), timeout=30)
            if response.status_code == 403:
                raise ForbiddenError(
                    "SEC returned 403 Forbidden. A descriptive User-Agent is "
                    "required on every request. Set the SEC_USER_AGENT "
                    "environment variable to a contact string, for example "
                    "'Company Name (email@example.com)'."
                )
            if response.status_code == 404:
                raise NotFoundError(f"SEC returned 404 Not Found for {url}.")
            if response.status_code == 429:
                raise _RetryableStatus(url)
            response.raise_for_status()
            return response

        try:
            return _do()
        except _RetryableStatus as exc:
            raise RetryExhausted(
                f"SEC returned 429 Too Many Requests for {exc} after "
                f"{MAX_RETRIES} attempts."
            ) from exc

    def fetch_company_tickers(self) -> dict:
        response = self._request(TICKERS_URL)
        return response.json()

    def _resolve_cik(self, ticker: str) -> int:
        data = self.fetch_company_tickers()
        target = ticker.upper()
        for entry in data.values():
            if entry["ticker"].upper() == target:
                return int(entry["cik_str"])
        raise NotFoundError(f"Ticker {ticker!r} not found in SEC ticker mapping.")

    def get_filing_index(
        self,
        ticker: str,
        form_type: str = "10-K",
        year: int | None = None,
    ) -> list[dict[str, str]]:
        cik = self._resolve_cik(ticker)
        response = self._request(SUBMISSIONS_URL.format(cik=cik))
        data = response.json()
        filings = data["filings"]
        results = _filter_filings(filings["recent"], cik, ticker, form_type, year)

        for entry in filings.get("files") or []:
            if not _page_may_contain_year(entry, year):
                continue
            page_response = self._request(
                SUBMISSIONS_PAGE_URL.format(name=entry["name"])
            )
            results.extend(
                _filter_filings(page_response.json(), cik, ticker, form_type, year)
            )
        return results

    def download_filing(
        self,
        accession: str,
        primary_document: str,
        cik: int | str,
        out_dir: str = "data/raw",
    ) -> Path:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        accession_nodashes = accession.replace("-", "")
        url = ARCHIVE_DOC_URL.format(
            cik=int(cik),
            accession_nodashes=accession_nodashes,
            document=primary_document,
        )
        response = self._request(url)
        file_name = f"{int(cik)}_{accession_nodashes}_{primary_document}"
        destination = out_path / file_name
        destination.write_bytes(response.content)
        return destination


def _run_cli(tickers: list[str], years: list[int], out_dir: str) -> None:
    fetcher = EdgarFetcher()
    for ticker in tickers:
        for year in years:
            filings = fetcher.get_filing_index(ticker, year=year)
            for filing in filings:
                destination = fetcher.download_filing(
                    accession=filing["accession"],
                    primary_document=filing["primary_document"],
                    cik=filing["cik"],
                    out_dir=out_dir,
                )
                print(f"{ticker} {year}: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch SEC EDGAR filings.")
    parser.add_argument("--tickers", nargs="+", required=True)
    parser.add_argument("--years", nargs="+", type=int, required=True)
    parser.add_argument("--out-dir", default="data/raw")
    args = parser.parse_args()
    _run_cli(args.tickers, args.years, args.out_dir)


if __name__ == "__main__":
    main()
