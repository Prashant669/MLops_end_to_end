"""Download files. One place for HTTP so every source behaves the same."""

from __future__ import annotations

import time
from pathlib import Path
from urllib.parse import urlparse

import requests

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
}


class Fetcher:
    """Fetch a URL; returns bytes, or None when the file does not exist (holiday, not yet published)."""

    def __init__(self, pause: float = 0.4, retries: int = 3, timeout: float = 30):
        self.s = requests.Session()
        self.s.headers.update(HEADERS)
        self.pause, self.retries, self.timeout = pause, retries, timeout
        self._warmed = False

    def _warm(self) -> None:
        # NSE sometimes wants its cookies first; harmless if it fails.
        if not self._warmed:
            try:
                self.s.get("https://www.nseindia.com", timeout=self.timeout)
            except requests.RequestException:
                pass
            self._warmed = True

    def get(self, url: str) -> bytes | None:
        if "nseindia.com" in url:
            self._warm()
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                r = self.s.get(url, timeout=self.timeout)
                time.sleep(self.pause)
                if r.status_code == 404:
                    return None
                if r.status_code == 200 and r.content:
                    # NSE answers some missing files with an HTML page
                    if r.content[:15].lower().startswith((b"<!doctype", b"<html")):
                        return None
                    return r.content
                last = RuntimeError(f"HTTP {r.status_code} for {url}")
            except requests.RequestException as e:
                last = e
            time.sleep(2 ** attempt)
        raise RuntimeError(f"could not download {url}: {last}")


class MirrorFetcher(Fetcher):
    """Serves files from a local folder, keyed by the URL's file name. Used by demo mode and tests."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def get(self, url: str) -> bytes | None:
        name = Path(urlparse(url).path).name
        if "frmdt=" in url:  # AMFI history report: name by query
            q = urlparse(url).query.replace("=", "_").replace("&", "_")
            name = f"navhistory_{q}.txt"
        p = self.folder / name
        return p.read_bytes() if p.exists() else None
