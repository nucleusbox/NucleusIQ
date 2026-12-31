"""First-class web search: one tool, swappable backends.

Default::

    from nucleusiq.tools import WebSearchTool

    agent = Agent(llm=llm, tools=[WebSearchTool()])  # DuckDuckGo, no key

Paid / official engines require their own configuration::

    from nucleusiq.tools import WebSearchProvider, WebSearchTool

    WebSearchTool(
        provider=WebSearchProvider.GOOGLE, api_key="...", search_engine_id="..."
    )
    WebSearchTool(provider=WebSearchProvider.BRAVE, api_key="...")
    WebSearchTool(provider=WebSearchProvider.TAVILY, api_key="...")
    WebSearchTool(provider=WebSearchProvider.SERPER, api_key="...")
    WebSearchTool(provider=WebSearchProvider.SERPAPI, api_key="...")
    WebSearchTool(
        provider=WebSearchProvider.BING
    )  # free Bing index via ddgs; no official API

String names still work for backward compatibility and for custom adapters
registered with ``WebSearchBackendFactory.register("mine", MyBackend)``.
"""

from nucleusiq.tools.web_search.backends import (
    BingSearchBackend,
    BraveSearchBackend,
    DuckDuckGoSearch,
    GoogleSearchBackend,
    SerpApiSearchBackend,
    SerperSearchBackend,
    TavilySearchBackend,
)
from nucleusiq.tools.web_search.factory import (
    WebSearchBackendFactory,
    WebSearchProvider,
)
from nucleusiq.tools.web_search.protocol import WebSearchBackend
from nucleusiq.tools.web_search.tool import WebSearchTool
from nucleusiq.tools.web_search.types import SearchHit

__all__ = [
    "BingSearchBackend",
    "BraveSearchBackend",
    "DuckDuckGoSearch",
    "GoogleSearchBackend",
    "SearchHit",
    "SerpApiSearchBackend",
    "SerperSearchBackend",
    "TavilySearchBackend",
    "WebSearchBackend",
    "WebSearchBackendFactory",
    "WebSearchProvider",
    "WebSearchTool",
]
