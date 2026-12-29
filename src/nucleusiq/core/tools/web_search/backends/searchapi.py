"""SearchApi (searchapi.io) — Google results without a CSE id."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, ClassVar

from nucleusiq.tools.web_search.config import env_or, require_config
from nucleusiq.tools.web_search.http import WebSearchHttpError, request_json
from nucleusiq.tools.web_search.protocol import WebSearchBackend
from nucleusiq.tools.web_search.safety import host_permitted, with_site_operators
from nucleusiq.tools.web_search.types import SearchHit

logger = logging.getLogger(__name__)

_ENDPOINT = "https://www.searchapi.io/api/v1/search"
# A successful search without matches carries this text in ``error``.
_NO_RESULTS = "Google didn't return any results"


class SearchApiSearchBackend(WebSearchBackend):
    """SearchApi Google search. Requires ``api_key`` or ``SEARCHAPI_API_KEY``.

    Google serves many results as ``google.com/goto`` redirects, which hide the
    site from a hostname check. Those results show the site after the title,
    and ``exclude_domains`` is checked against the site SearchApi reports.

    ``resolve_links=True`` exchanges the redirects of a search for the page
    URLs in one extra request, bounded by ``resolve_timeout``. It can take much
    longer than the search, so it is off by default. It helps most with an
    allowlist, which drops every result whose URL is still a redirect.
    """

    name: ClassVar[str] = "searchapi"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        timeout: float = 15.0,
        include_domains: list[str] | tuple[str, ...] | None = None,
        exclude_domains: list[str] | tuple[str, ...] | None = None,
        resolve_links: bool = False,
        resolve_timeout: float = 30.0,
        **_: Any,
    ) -> None:
        resolved = require_config(
            provider="SearchApi",
            fields={"api_key": env_or(api_key, "SEARCHAPI_API_KEY")},
            how=(
                "Pass WebSearchTool(provider='searchapi', api_key='...') "
                "or set SEARCHAPI_API_KEY."
            ),
        )
        self.api_key = resolved["api_key"]
        self.timeout = timeout
        self.include_domains = tuple(include_domains or ())
        self.exclude_domains = tuple(exclude_domains or ())
        self.resolve_links = resolve_links
        self.resolve_timeout = resolve_timeout

    async def search(self, query: str, *, max_results: int) -> list[SearchHit]:
        payload = await asyncio.to_thread(
            request_json,
            "GET",
            _ENDPOINT,
            headers=self._headers(),
            params={
                "engine": "google",
                # A hint for Google. The tool still filters every result.
                "q": with_site_operators(query, self.include_domains),
            },
            timeout=self.timeout,
        )
        rows = [row for row in _organic_rows(payload) if not self._excluded(row)]
        rows = rows[:max_results]
        links = await self._resolve(rows) if self.resolve_links else {}
        return [_to_hit(row, links.get(index)) for index, row in enumerate(rows)]

    def _excluded(self, row: dict[str, Any]) -> bool:
        site = row.get("domain")
        return bool(site and self.exclude_domains) and not host_permitted(
            f"https://{site}", blocked=self.exclude_domains
        )

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    async def _resolve(self, rows: list[dict[str, Any]]) -> dict[int, str]:
        """Map row index to page URL. Never fails the search."""
        items = [
            {"id": str(index), "link_token": row["link_token"]}
            for index, row in enumerate(rows)
            if row.get("link_token")
        ]
        if not items:
            return {}
        try:
            payload = await asyncio.to_thread(
                request_json,
                "POST",
                _ENDPOINT,
                headers=self._headers(),
                params={"engine": "google_resolve"},
                body={"results": items},
                timeout=self.resolve_timeout,
            )
        except (WebSearchHttpError, OSError) as exc:
            logger.warning("SearchApi could not resolve redirect links: %s", exc)
            return {}

        entries = payload.get("results") if isinstance(payload, dict) else None
        requested = {item["id"] for item in items}
        return {
            int(entry["id"]): entry["link"]
            for entry in (entries if isinstance(entries, list) else [])
            # An entry that still carries its token was not resolved.
            if isinstance(entry, dict)
            and str(entry.get("id")) in requested
            and isinstance(entry.get("link"), str)
            and entry["link"]
            and not entry.get("link_token")
        }


def _organic_rows(payload: Any) -> list[dict[str, Any]]:
    """Return result rows, or raise when the search did not succeed."""
    if not isinstance(payload, dict):
        raise WebSearchHttpError("SearchApi returned an unexpected response")
    status = (payload.get("search_metadata") or {}).get("status")
    error = payload.get("error")
    if error and not (status == "Success" and str(error).startswith(_NO_RESULTS)):
        raise WebSearchHttpError(f"SearchApi error: {error}")
    rows = payload.get("organic_results")
    if rows is None and status != "Success":
        raise WebSearchHttpError("SearchApi did not complete the search")
    return [row for row in rows or [] if isinstance(row, dict)]


def _to_hit(row: dict[str, Any], page_url: str | None) -> SearchHit:
    # Copy text fields only: rows also carry base64 favicons and thumbnails.
    title = str(row.get("title") or "(untitled)")
    if row.get("link_token") and not page_url and row.get("domain"):
        title = f"{title} ({row['domain']})"
    return SearchHit(
        title=title,
        url=page_url or str(row.get("link") or ""),
        snippet=str(row.get("snippet") or ""),
    )
