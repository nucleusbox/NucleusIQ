"""Unit tests for WebSearchTool adapters — no live network."""

from __future__ import annotations

from typing import Any

import pytest
from nucleusiq.agents.context.policy import ContextPolicy
from nucleusiq.tools.errors import ToolValidationError
from nucleusiq.tools.web_search import (
    DuckDuckGoSearch,
    SearchApiSearchBackend,
    SearchHit,
    SerpApiSearchBackend,
    WebSearchBackend,
    WebSearchBackendFactory,
    WebSearchProvider,
    WebSearchTool,
)
from nucleusiq.tools.web_search.backends._ddgs import _MISSING_DDGS, _search_sync
from nucleusiq.tools.web_search.format import (
    HARD_MAX_RESULTS,
    clamp_max_results,
    format_results,
)
from nucleusiq.tools.web_search.http import WebSearchHttpError, request_json


class _FakeDDGS:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.rows: list[dict[str, Any]] = [
            {
                "title": "Python",
                "href": "https://www.python.org/",
                "body": "The official Python website.",
            },
            {
                "title": "PEP 8",
                "href": "https://peps.python.org/pep-0008/",
                "body": "Style guide for Python code.",
            },
        ]
        self.error: Exception | None = None

    def text(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append((query, kwargs))
        if self.error is not None:
            raise self.error
        return self.rows


def _install_ddgs(monkeypatch: pytest.MonkeyPatch, fake: _FakeDDGS) -> None:
    import sys

    def _factory(*args: Any, **kwargs: Any) -> _FakeDDGS:
        fake.init_kwargs = kwargs
        return fake

    class _Mod:
        DDGS = staticmethod(_factory)

    monkeypatch.setitem(sys.modules, "ddgs", _Mod())


@pytest.fixture()
def clean_factory() -> None:
    original = WebSearchBackendFactory._registry.copy()
    yield
    WebSearchBackendFactory._registry.clear()
    WebSearchBackendFactory._registry.update(original)


class TestFormatAndClamp:
    def test_format_numbered_title_url_snippet(self) -> None:
        text = format_results(
            "python",
            [
                SearchHit(
                    title="Python",
                    url="https://www.python.org/",
                    snippet="Official site",
                )
            ],
        )
        assert 'Search results for "python":' in text
        assert "1. Python" in text
        assert "URL: https://www.python.org/" in text
        assert "Official site" in text

    def test_format_empty(self) -> None:
        text = format_results("obscure", [])
        assert "No web results" in text
        assert "obscure" in text

    def test_clamp_bounds(self) -> None:
        assert clamp_max_results(0, 5) == 1
        assert clamp_max_results(99, 5) == HARD_MAX_RESULTS
        assert clamp_max_results("3", 5) == 3
        assert clamp_max_results("nope", 5) == 5


class TestFactoryAndConfig:
    def test_default_is_duckduckgo(self) -> None:
        tool = WebSearchTool()
        assert isinstance(tool.backend, DuckDuckGoSearch)
        assert tool.backend.name == "duckduckgo"

    def test_unknown_provider_lists_builtins(self) -> None:
        with pytest.raises(ToolValidationError, match="Unknown web-search provider"):
            WebSearchTool(provider="askjeeves")

    def test_google_requires_key_and_cse(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_CSE_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_CSE_ID", raising=False)
        monkeypatch.delenv("GOOGLE_SEARCH_ENGINE_ID", raising=False)
        with pytest.raises(ToolValidationError, match="api_key"):
            WebSearchTool(provider="google")
        with pytest.raises(ToolValidationError, match="search_engine_id"):
            WebSearchTool(provider="google", api_key="only-key")

    def test_google_accepts_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GOOGLE_API_KEY", "k")
        monkeypatch.setenv("GOOGLE_CSE_ID", "cx")
        tool = WebSearchTool(provider=WebSearchProvider.GOOGLE)
        assert tool.backend.name == "google"

    @pytest.mark.parametrize(
        ("provider", "env"),
        [
            ("brave", "BRAVE_API_KEY"),
            ("tavily", "TAVILY_API_KEY"),
            ("serper", "SERPER_API_KEY"),
            ("serpapi", "SERPAPI_API_KEY"),
            ("searchapi", "SEARCHAPI_API_KEY"),
        ],
    )
    def test_paid_provider_requires_key(
        self,
        provider: str,
        env: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv(env, raising=False)
        with pytest.raises(ToolValidationError, match="api_key"):
            WebSearchTool(provider=provider)

    def test_alias_ddg(self) -> None:
        tool = WebSearchTool(provider="ddg")
        assert tool.backend.name == "duckduckgo"

    def test_custom_backend_instance(self) -> None:
        class _Stub(WebSearchBackend):
            name = "stub"

            async def search(self, query: str, *, max_results: int) -> list[SearchHit]:
                return [SearchHit(title="Hi", url="https://ex.test/", snippet=query)]

        tool = WebSearchTool(backend=_Stub())
        assert tool.backend.name == "stub"

    def test_register_custom_provider(self, clean_factory: None) -> None:
        class _Mine(WebSearchBackend):
            name = "mine"

            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

            async def search(self, query: str, *, max_results: int) -> list[SearchHit]:
                return []

        WebSearchBackendFactory.register("mine", _Mine)
        tool = WebSearchTool(provider="mine", api_key="abc")
        assert isinstance(tool.backend, _Mine)
        assert tool.backend.kwargs["api_key"] == "abc"


class TestWebSearchTool:
    def test_spec_and_policy(self) -> None:
        tool = WebSearchTool()
        spec = tool.get_spec()
        assert spec["name"] == "web_search"
        assert spec["parameters"]["required"] == ["query"]
        assert tool.context_policy is ContextPolicy.EVIDENCE

    def test_exported_from_public_packages(self) -> None:
        from nucleusiq.tools import WebSearchBackendFactory as Factory
        from nucleusiq.tools import WebSearchTool as FromTools
        from nucleusiq.tools.builtin import WebSearchTool as FromBuiltin

        assert FromTools is WebSearchTool
        assert FromBuiltin is WebSearchTool
        assert Factory is WebSearchBackendFactory

    @pytest.mark.asyncio
    async def test_missing_query(self) -> None:
        result = await WebSearchTool().execute()
        assert "query" in result.lower()
        assert result.startswith("Error:")

    @pytest.mark.asyncio
    async def test_duckduckgo_formats_results(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _FakeDDGS()
        _install_ddgs(monkeypatch, fake)
        result = await WebSearchTool().execute(query="python pep")
        assert "1. Python" in result
        assert "https://www.python.org/" in result
        assert fake.calls[0][0] == "python pep"
        assert fake.calls[0][1]["backend"] == "duckduckgo"
        assert fake.calls[0][1]["max_results"] == 5

    @pytest.mark.asyncio
    async def test_bing_uses_bing_engine(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _FakeDDGS()
        _install_ddgs(monkeypatch, fake)
        await WebSearchTool(provider="bing").execute(query="news")
        assert fake.calls[0][1]["backend"] == "bing"

    @pytest.mark.asyncio
    async def test_max_results_hard_cap(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _FakeDDGS()
        _install_ddgs(monkeypatch, fake)
        await WebSearchTool().execute(query="x", max_results=50)
        assert fake.calls[0][1]["max_results"] == HARD_MAX_RESULTS

    @pytest.mark.asyncio
    async def test_rate_limit_is_recoverable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _FakeDDGS()
        fake.error = Exception("202 Ratelimit")
        _install_ddgs(monkeypatch, fake)
        result = await WebSearchTool().execute(query="hot topic")
        assert "rate-limited" in result.lower()

    @pytest.mark.asyncio
    async def test_generic_failure_is_recoverable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _FakeDDGS()
        fake.error = RuntimeError("backend exploded")
        _install_ddgs(monkeypatch, fake)
        result = await WebSearchTool().execute(query="x")
        assert "web search failed" in result
        assert "backend exploded" in result

    @pytest.mark.asyncio
    async def test_custom_backend_execute(self) -> None:
        class _Stub(WebSearchBackend):
            name = "stub"

            async def search(self, query: str, *, max_results: int) -> list[SearchHit]:
                return [
                    SearchHit(
                        title="Custom",
                        url="https://ex.test/",
                        snippet=f"{query}:{max_results}",
                    )
                ]

        result = await WebSearchTool(backend=_Stub()).execute(query="hello")
        assert "1. Custom" in result
        assert "hello:5" in result

    def test_missing_ddgs_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys

        monkeypatch.setitem(sys.modules, "ddgs", None)
        with pytest.raises(RuntimeError, match="ddgs"):
            _search_sync(
                "q",
                max_results=1,
                region="us-en",
                safesearch="moderate",
                engine="duckduckgo",
                timeout=5,
            )
        assert "duckduckgo-search" in _MISSING_DDGS


class TestPaidHttpBackends:
    @pytest.mark.asyncio
    async def test_google_maps_items(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _fake(*args: Any, **kwargs: Any) -> dict[str, Any]:
            assert kwargs["params"]["key"] == "k"
            assert kwargs["params"]["cx"] == "cx"
            return {
                "items": [
                    {
                        "title": "Docs",
                        "link": "https://docs.example/",
                        "snippet": "Guide",
                    }
                ]
            }

        monkeypatch.setattr(
            "nucleusiq.tools.web_search.backends.google.request_json",
            _fake,
        )
        tool = WebSearchTool(
            provider="google",
            api_key="k",
            search_engine_id="cx",
        )
        result = await tool.execute(query="nucleusiq")
        assert "1. Docs" in result
        assert "https://docs.example/" in result

    @pytest.mark.asyncio
    async def test_http_429_is_recoverable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(*args: Any, **kwargs: Any) -> dict[str, Any]:
            raise WebSearchHttpError("HTTP 429 rate-limited", status=429)

        monkeypatch.setattr(
            "nucleusiq.tools.web_search.backends.brave.request_json",
            _boom,
        )
        result = await WebSearchTool(provider="brave", api_key="k").execute(query="x")
        assert "rate-limited" in result.lower()

    def test_request_json_builds_query(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, Any] = {}

        class _Resp:
            def read(self) -> bytes:
                return b'{"ok": true}'

            def __enter__(self) -> _Resp:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

        def _urlopen(request: Any, timeout: float = 0) -> _Resp:
            captured["url"] = request.full_url
            captured["method"] = request.get_method()
            return _Resp()

        monkeypatch.setattr(
            "nucleusiq.tools.web_search.http.urllib.request.urlopen",
            _urlopen,
        )
        payload = request_json(
            "GET",
            "https://example.test/search",
            params={"q": "hello world"},
        )
        assert payload == {"ok": True}
        assert "q=hello+world" in captured["url"]
        assert captured["method"] == "GET"


_SERPAPI_GOOGLE_RESPONSE: dict[str, Any] = {
    "organic_results": [
        {
            "position": 1,
            "title": "typing — Support for type hints",
            "link": "https://docs.python.org/3/library/typing.html",
            "snippet": "This module provides runtime support for type hints.",
        },
        {
            "position": 2,
            "title": "PEP 484 – Type Hints",
            "link": "https://peps.python.org/pep-0484/",
            "snippet": "This PEP introduces a standard syntax for type annotations.",
        },
        {
            "position": 3,
            "title": "Type hints cheat sheet - mypy documentation",
            "link": "https://mypy.readthedocs.io/en/stable/cheat_sheet_py3.html",
        },
    ],
}


class TestSerpApiBackend:
    def test_missing_key_points_to_signup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
        with pytest.raises(ToolValidationError) as excinfo:
            WebSearchTool(provider="serpapi")
        message = str(excinfo.value)
        assert "api_key" in message
        assert "SERPAPI_API_KEY" in message
        assert "https://serpapi.com/nucleusiq" in message

    def test_accepts_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SERPAPI_API_KEY", "env-key")
        tool = WebSearchTool(provider=WebSearchProvider.SERPAPI)
        assert isinstance(tool.backend, SerpApiSearchBackend)
        assert tool.backend.name == "serpapi"
        assert tool.backend.api_key == "env-key"

    @pytest.mark.asyncio
    async def test_maps_organic_results(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def _fake(*args: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append((args, kwargs))
            return _SERPAPI_GOOGLE_RESPONSE

        monkeypatch.setattr(
            "nucleusiq.tools.web_search.backends.serpapi.request_json",
            _fake,
        )
        backend = SerpApiSearchBackend(api_key="k")
        hits = await backend.search("python typing", max_results=5)

        args, kwargs = calls[0]
        assert args == ("GET", "https://serpapi.com/search.json")
        params = kwargs["params"]
        assert params["engine"] == "google"
        assert params["q"] == "python typing"
        assert params["num"] == 5
        assert params["api_key"] == "k"
        assert params["source"] == "nucleusiq"

        assert hits == [
            SearchHit(
                title="typing — Support for type hints",
                url="https://docs.python.org/3/library/typing.html",
                snippet="This module provides runtime support for type hints.",
            ),
            SearchHit(
                title="PEP 484 – Type Hints",
                url="https://peps.python.org/pep-0484/",
                snippet="This PEP introduces a standard syntax for type annotations.",
            ),
            SearchHit(
                title="Type hints cheat sheet - mypy documentation",
                url="https://mypy.readthedocs.io/en/stable/cheat_sheet_py3.html",
                snippet="",
            ),
        ]

    @pytest.mark.asyncio
    async def test_truncates_to_max_results(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "nucleusiq.tools.web_search.backends.serpapi.request_json",
            lambda *a, **k: _SERPAPI_GOOGLE_RESPONSE,
        )
        hits = await SerpApiSearchBackend(api_key="k").search("x", max_results=2)
        assert [h.url for h in hits] == [
            "https://docs.python.org/3/library/typing.html",
            "https://peps.python.org/pep-0484/",
        ]

    @pytest.mark.asyncio
    async def test_tool_formats_results(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "nucleusiq.tools.web_search.backends.serpapi.request_json",
            lambda *a, **k: _SERPAPI_GOOGLE_RESPONSE,
        )
        tool = WebSearchTool(provider="serpapi", api_key="k")
        result = await tool.execute(query="python typing")
        assert "1. typing — Support for type hints" in result
        assert "https://peps.python.org/pep-0484/" in result

    @pytest.mark.asyncio
    async def test_empty_results(self, monkeypatch: pytest.MonkeyPatch) -> None:
        payload = {"error": "Google hasn't returned any results for this query."}
        monkeypatch.setattr(
            "nucleusiq.tools.web_search.backends.serpapi.request_json",
            lambda *a, **k: payload,
        )
        backend = SerpApiSearchBackend(api_key="k")
        assert await backend.search("zzqxj", max_results=5) == []

        result = await WebSearchTool(provider="serpapi", api_key="k").execute(
            query="zzqxj"
        )
        assert "No web results" in result

    @pytest.mark.asyncio
    async def test_missing_organic_results(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "nucleusiq.tools.web_search.backends.serpapi.request_json",
            lambda *a, **k: {},
        )
        assert await SerpApiSearchBackend(api_key="k").search("x", max_results=5) == []

    @pytest.mark.asyncio
    async def test_error_field_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        payload = {"error": "Your account has run out of searches."}
        monkeypatch.setattr(
            "nucleusiq.tools.web_search.backends.serpapi.request_json",
            lambda *a, **k: payload,
        )
        backend = SerpApiSearchBackend(api_key="k")
        with pytest.raises(WebSearchHttpError, match="run out of searches"):
            await backend.search("x", max_results=5)

        result = await WebSearchTool(provider="serpapi", api_key="k").execute(query="x")
        assert result.startswith("Error: web search failed")
        assert "run out of searches" in result

    @pytest.mark.asyncio
    async def test_http_error_is_recoverable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(*args: Any, **kwargs: Any) -> dict[str, Any]:
            raise WebSearchHttpError(
                'HTTP 401: {"error": "Invalid API key."}',
                status=401,
            )

        monkeypatch.setattr(
            "nucleusiq.tools.web_search.backends.serpapi.request_json",
            _boom,
        )
        result = await WebSearchTool(provider="serpapi", api_key="bad").execute(
            query="x"
        )
        assert result.startswith("Error: web search failed")
        assert "HTTP 401" in result
        assert "Invalid API key" in result

    @pytest.mark.asyncio
    async def test_http_429_is_recoverable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(*args: Any, **kwargs: Any) -> dict[str, Any]:
            raise WebSearchHttpError("HTTP 429 rate-limited", status=429)

        monkeypatch.setattr(
            "nucleusiq.tools.web_search.backends.serpapi.request_json",
            _boom,
        )
        result = await WebSearchTool(provider="serpapi", api_key="k").execute(query="x")
        assert "rate-limited" in result.lower()


_SEARCHAPI = "nucleusiq.tools.web_search.backends.searchapi.request_json"
_BASE64_IMAGE = "data:image/png;base64,iVBORw0KGgo="
_GOTO = "https://www.google.com/goto?url="


def _searchapi_payload() -> dict[str, Any]:
    return {
        "search_metadata": {"status": "Success"},
        "organic_results": [
            {
                "title": "Direct",
                "link": "https://docs.example.com/a",
                "domain": "docs.example.com",
                "snippet": "First",
                "favicon": _BASE64_IMAGE,
                "sitelinks": {"inline": [{"thumbnail": _BASE64_IMAGE}]},
            },
            {
                "title": "Redirect one",
                "link": f"{_GOTO}one",
                "link_token": "token-one",
                "domain": "docs.example.com",
                "snippet": "Second",
                "thumbnail": _BASE64_IMAGE,
            },
            {
                "title": "Redirect two",
                "link": f"{_GOTO}two",
                "link_token": "token-two",
                "domain": "other.example.org",
                "snippet": "Third",
            },
        ],
    }


class _FakeSearchApi:
    """Stands in for ``request_json``: GET searches, POST resolves."""

    def __init__(self, search: Any = None, resolve: Any = None) -> None:
        self.search = _searchapi_payload() if search is None else search
        self.resolve = (
            {
                "results": [
                    {"id": "2", "link": "https://other.example.org/c"},
                    {"id": "1", "link": "https://docs.example.com/b"},
                ]
            }
            if resolve is None
            else resolve
        )
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def __call__(self, method: str, url: str, **kwargs: Any) -> Any:
        self.calls.append((method, url, kwargs))
        reply = self.search if method == "GET" else self.resolve
        if isinstance(reply, Exception):
            raise reply
        return reply


class TestSearchApiBackend:
    @staticmethod
    def _install(monkeypatch: pytest.MonkeyPatch, **replies: Any) -> _FakeSearchApi:
        fake = _FakeSearchApi(**replies)
        monkeypatch.setattr(_SEARCHAPI, fake)
        return fake

    def test_reads_key_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SEARCHAPI_API_KEY", " env-key ")
        backend = WebSearchTool(provider=WebSearchProvider.SEARCHAPI).backend
        assert isinstance(backend, SearchApiSearchBackend)
        assert backend.api_key == "env-key"

    @pytest.mark.asyncio
    async def test_requests(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = self._install(monkeypatch)
        await SearchApiSearchBackend(
            api_key="k", timeout=7, resolve_links=True, resolve_timeout=9
        ).search("q", max_results=5)
        endpoint = "https://www.searchapi.io/api/v1/search"
        auth = {"Authorization": "Bearer k"}
        assert fake.calls == [
            (
                "GET",
                endpoint,
                {
                    "headers": auth,
                    "params": {"engine": "google", "q": "q"},
                    "timeout": 7,
                },
            ),
            (
                "POST",
                endpoint,
                {
                    "headers": auth,
                    "params": {"engine": "google_resolve"},
                    "body": {
                        "results": [
                            {"id": "1", "link_token": "token-one"},
                            {"id": "2", "link_token": "token-two"},
                        ]
                    },
                    "timeout": 9,
                },
            ),
        ]

    @pytest.mark.asyncio
    async def test_output_has_page_urls_and_no_images(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._install(monkeypatch)
        result = await WebSearchTool(
            provider="searchapi", api_key="k", resolve_links=True
        ).execute(query="q")
        for expected in (
            "https://docs.example.com/a",
            "https://docs.example.com/b",
            "https://other.example.org/c",
            "Direct",
            "Second",
        ):
            assert expected in result
        assert "google.com/goto" not in result
        assert "data:image" not in result
        assert "base64" not in result

    @pytest.mark.asyncio
    async def test_domain_filters_see_the_real_site(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = self._install(monkeypatch)
        allowed = await WebSearchTool(
            provider="searchapi",
            api_key="k",
            allowed_domains=["docs.example.com"],
            resolve_links=True,
        ).execute(query="q")
        assert "Direct" in allowed and "Redirect one" in allowed
        assert "Redirect two" not in allowed
        assert fake.calls[0][2]["params"]["q"] == "q site:docs.example.com"
        blocked = await WebSearchTool(
            provider="searchapi", api_key="k", blocked_domains=["other.example.org"]
        ).execute(query="q")
        assert "Redirect one" in blocked
        assert "Redirect two" not in blocked
        # The blocklist works on the reported site, without the extra request.
        assert [call[0] for call in fake.calls] == ["GET", "POST", "GET"]

    @pytest.mark.parametrize(
        "provider", ["searchapi", " SearchApi ", WebSearchProvider.SEARCHAPI]
    )
    def test_blocklist_joins_exclude_domains(
        self, provider: str | WebSearchProvider
    ) -> None:
        backend = WebSearchTool(
            provider=provider,
            api_key="k",
            blocked_domains=["a.example"],
            exclude_domains=["https://B.example/x", "a.example"],
        ).backend
        assert isinstance(backend, SearchApiSearchBackend)
        assert backend.exclude_domains == ("a.example", "b.example")

    @pytest.mark.asyncio
    async def test_blocklist_is_not_passed_to_other_backends(
        self, clean_factory: None
    ) -> None:
        class _Strict(WebSearchBackend):
            """Accepts only the options the tool passed before SearchApi."""

            name = "strict"

            def __init__(
                self,
                *,
                api_key: str | None,
                search_engine_id: str | None,
                timeout: float,
                region: str,
                safesearch: str,
                include_domains: tuple[str, ...],
            ) -> None:
                pass

            async def search(self, query: str, *, max_results: int) -> list[SearchHit]:
                return [
                    SearchHit(title="Kept", url="https://ok.example/", snippet=""),
                    SearchHit(title="Dropped", url="https://bad.example/", snippet=""),
                ]

        WebSearchBackendFactory.register("strict", _Strict)
        result = await WebSearchTool(
            provider="strict", blocked_domains=["bad.example"]
        ).execute(query="q")
        assert "Kept" in result
        assert "Dropped" not in result

    def test_other_backend_keeps_its_own_exclude_domains(
        self, clean_factory: None
    ) -> None:
        class _Own(WebSearchBackend):
            name = "own"

            def __init__(self, *, exclude_domains: Any = None, **_: Any) -> None:
                self.exclude_domains = exclude_domains

            async def search(self, query: str, *, max_results: int) -> list[SearchHit]:
                return []

        WebSearchBackendFactory.register("own", _Own)
        mine = ["Mine.example"]
        backend = WebSearchTool(
            provider="own", blocked_domains=["bad.example"], exclude_domains=mine
        ).backend
        assert isinstance(backend, _Own)
        assert backend.exclude_domains is mine

    @pytest.mark.asyncio
    async def test_max_results_limits_rows_and_tokens(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = self._install(monkeypatch)
        hits = await SearchApiSearchBackend(api_key="k", resolve_links=True).search(
            "q", max_results=2
        )
        assert len(hits) == 2
        assert len(fake.calls[1][2]["body"]["results"]) == 1

    @pytest.mark.asyncio
    async def test_no_redirects_means_one_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = self._install(monkeypatch)
        await SearchApiSearchBackend(api_key="k", resolve_links=True).search(
            "q", max_results=1
        )
        assert [call[0] for call in fake.calls] == ["GET"]

    @pytest.mark.asyncio
    async def test_redirects_are_not_resolved_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = self._install(monkeypatch)
        tool = WebSearchTool(provider="searchapi", api_key="k")
        result = await tool.execute(query="q")
        assert [call[0] for call in fake.calls] == ["GET"]
        assert "Redirect two (other.example.org)" in result
        assert f"{_GOTO}two" in result

    @pytest.mark.parametrize(
        "resolve",
        [
            WebSearchHttpError("HTTP 500: boom", status=500),
            TimeoutError("timed out"),
            {"results": None},
            [],
            {"results": [{"id": "1", "link": f"{_GOTO}x", "link_token": "token-one"}]},
            {"results": [{"id": "0", "link": "https://wrong.example.com/"}, "junk"]},
        ],
    )
    @pytest.mark.asyncio
    async def test_unresolved_links_keep_the_search(
        self, resolve: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._install(monkeypatch, resolve=resolve)
        hits = await SearchApiSearchBackend(api_key="k", resolve_links=True).search(
            "q", max_results=5
        )
        assert [(hit.title, hit.url) for hit in hits] == [
            ("Direct", "https://docs.example.com/a"),
            ("Redirect one (docs.example.com)", f"{_GOTO}one"),
            ("Redirect two (other.example.org)", f"{_GOTO}two"),
        ]

    @pytest.mark.asyncio
    async def test_resolved_link_is_screened(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._install(
            monkeypatch,
            resolve={"results": [{"id": "1", "link": "http://127.0.0.1/admin"}]},
        )
        result = await WebSearchTool(
            provider="searchapi", api_key="k", resolve_links=True
        ).execute(query="q")
        assert "127.0.0.1" not in result
        assert "Redirect one" not in result

    @pytest.mark.parametrize(
        "extra",
        [{"error": "Google didn't return any results."}, {}, {"organic_results": []}],
    )
    @pytest.mark.asyncio
    async def test_no_results(
        self, extra: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._install(
            monkeypatch, search={"search_metadata": {"status": "Success"}, **extra}
        )
        result = await WebSearchTool(provider="searchapi", api_key="k").execute(
            query="q"
        )
        assert result.startswith("No web results")

    @pytest.mark.parametrize(
        ("search", "expected"),
        [
            ({"error": "Something broke."}, "SearchApi error: Something broke."),
            ({}, "did not complete"),
            ([], "unexpected response"),
            (WebSearchHttpError("HTTP 401: Invalid API key.", status=401), "HTTP 401"),
            (WebSearchHttpError("HTTP 429", status=429), "rate-limited"),
            (TimeoutError("timed out"), "timed out"),
        ],
    )
    @pytest.mark.asyncio
    async def test_failure_is_not_reported_as_no_results(
        self, search: Any, expected: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._install(monkeypatch, search=search)
        result = await WebSearchTool(provider="searchapi", api_key="secret-k").execute(
            query="q"
        )
        assert result.startswith("Error:")
        assert expected in result
        assert "secret-k" not in result


class TestSearchSafety:
    @pytest.mark.asyncio
    async def test_drops_unsafe_urls_and_html(self) -> None:
        class _Stub(WebSearchBackend):
            name = "stub"

            async def search(self, query: str, *, max_results: int) -> list[SearchHit]:
                return [
                    SearchHit("JS", "javascript:alert(1)", "bad"),
                    SearchHit("Local", "http://127.0.0.1/admin", "ssrf"),
                    SearchHit("File", "file:///etc/passwd", "disk"),
                    SearchHit(
                        "<b>Python</b>",
                        "https://www.python.org/",
                        "<script>alert(1)</script>Official site",
                    ),
                ]

        result = await WebSearchTool(backend=_Stub()).execute(query="python")
        assert "javascript" not in result
        assert "127.0.0.1" not in result
        assert "file://" not in result
        assert "<script>" not in result
        assert "<b>" not in result
        assert "1. Python" in result
        assert "Official site" in result

    @pytest.mark.asyncio
    async def test_allowed_domains_filters(self) -> None:
        seen: list[str] = []

        class _Stub(WebSearchBackend):
            name = "stub"

            async def search(self, query: str, *, max_results: int) -> list[SearchHit]:
                seen.append(query)
                return [
                    SearchHit("Docs", "https://docs.python.org/3/", "docs"),
                    SearchHit("Random", "https://evil.example/", "nope"),
                    SearchHit("PEPs", "https://peps.python.org/pep-0008/", "pep"),
                ]

        tool = WebSearchTool(
            backend=_Stub(),
            allowed_domains=["python.org"],
        )
        result = await tool.execute(query="typing")
        assert seen[0] == "typing"
        assert "docs.python.org" in result
        assert "peps.python.org" in result
        assert "evil.example" not in result

    @pytest.mark.asyncio
    async def test_blocked_domains(self) -> None:
        class _Stub(WebSearchBackend):
            name = "stub"

            async def search(self, query: str, *, max_results: int) -> list[SearchHit]:
                return [
                    SearchHit("Wiki", "https://en.wikipedia.org/wiki/Python", "ok"),
                    SearchHit("Spam", "https://tracker.spam.test/x", "no"),
                ]

        result = await WebSearchTool(
            backend=_Stub(),
            blocked_domains=["spam.test"],
        ).execute(query="python")
        assert "wikipedia.org" in result
        assert "spam.test" not in result

    @pytest.mark.asyncio
    async def test_allowlist_empty_message(self) -> None:
        class _Stub(WebSearchBackend):
            name = "stub"

            async def search(self, query: str, *, max_results: int) -> list[SearchHit]:
                return [SearchHit("X", "https://other.test/", "x")]

        result = await WebSearchTool(
            backend=_Stub(),
            allowed_domains=["python.org"],
        ).execute(query="news")
        assert "allowed sites" in result
        assert "python.org" in result


class TestAgentUsesWebSearch:
    @pytest.mark.asyncio
    async def test_standard_mode_calls_web_search(self) -> None:
        import json

        from nucleusiq.agents.agent import Agent
        from nucleusiq.agents.config import AgentConfig, ExecutionMode
        from nucleusiq.agents.task import Task
        from nucleusiq.llms.mock_llm import MockLLM

        from nucleusiq.tests.conftest import make_test_prompt

        class _Stub(WebSearchBackend):
            name = "stub"

            async def search(self, query: str, *, max_results: int) -> list[SearchHit]:
                return [
                    SearchHit(
                        "Python",
                        "https://www.python.org/",
                        f"hit for {query}",
                    )
                ]

        class _LLM(MockLLM):
            def _tool_call_response(self, messages, tools):  # type: ignore[no-untyped-def]
                fn_call = {
                    "name": "web_search",
                    "arguments": json.dumps({"query": "python typing"}),
                }
                tool_calls = [
                    {
                        "id": "call_web_1",
                        "type": "function",
                        "function": fn_call,
                    }
                ]
                msg = self.Message(
                    content=None, function_call=fn_call, tool_calls=tool_calls
                )
                return self.LLMResponse([self.Choice(msg)])

        agent = Agent(
            name="researcher",
            role="Researcher",
            objective="Answer with current web facts",
            llm=_LLM(),
            prompt=make_test_prompt(
                system="Use web_search for current facts.",
            ),
            tools=[WebSearchTool(backend=_Stub())],
            config=AgentConfig(execution_mode=ExecutionMode.STANDARD),
        )
        result = await agent.execute(Task(id="q1", objective="What is python typing?"))
        from nucleusiq.agents.agent_result import ResultStatus

        assert result.status is ResultStatus.SUCCESS
        assert result is not None
