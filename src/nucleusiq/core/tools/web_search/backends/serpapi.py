"""SerpApi — Google results without a CSE id."""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

from nucleusiq.tools.web_search.config import env_or, require_config
from nucleusiq.tools.web_search.http import WebSearchHttpError, request_json
from nucleusiq.tools.web_search.protocol import WebSearchBackend
from nucleusiq.tools.web_search.types import SearchHit

_ENDPOINT = "https://serpapi.com/search.json"
_SIGNUP_URL = "https://serpapi.com/nucleusiq"

# SerpApi reports a search that ran fine but matched nothing as an ``error``.
_NO_RESULTS_MARKER = "hasn't returned any results"


class SerpApiSearchBackend(WebSearchBackend):
    """SerpApi Google search. Requires ``api_key`` or ``SERPAPI_API_KEY``."""

    name: ClassVar[str] = "serpapi"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        timeout: float = 15.0,
        **_: Any,
    ) -> None:
        resolved = require_config(
            provider="SerpApi",
            fields={"api_key": env_or(api_key, "SERPAPI_API_KEY")},
            how=(
                "Pass WebSearchTool(provider=WebSearchProvider.SERPAPI, api_key='...') "
                f"or set SERPAPI_API_KEY. Get an API key at {_SIGNUP_URL}"
            ),
        )
        self.api_key = resolved["api_key"]
        self.timeout = timeout

    async def search(self, query: str, *, max_results: int) -> list[SearchHit]:
        payload = await asyncio.to_thread(
            request_json,
            "GET",
            _ENDPOINT,
            params={
                "engine": "google",
                "q": query,
                "num": max_results,
                "api_key": self.api_key,
                "source": "nucleusiq",
            },
            timeout=self.timeout,
        )
        error = payload.get("error")
        if error:
            if _NO_RESULTS_MARKER in str(error):
                return []
            raise WebSearchHttpError(f"SerpApi error: {error}")
        return [
            SearchHit(
                title=str(row.get("title") or "(untitled)"),
                url=str(row.get("link") or ""),
                snippet=str(row.get("snippet") or ""),
            )
            for row in (payload.get("organic_results") or [])[:max_results]
        ]
