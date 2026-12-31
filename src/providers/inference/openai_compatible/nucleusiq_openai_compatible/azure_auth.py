"""Microsoft Entra ID helpers for Azure OpenAI and Foundry.

The lightweight Azure path accepts the same callable the OpenAI SDK already
understands: ``api_key=token_provider``.  This module only builds that
callable, and only when the optional ``azure-identity`` extra is installed.
"""

from __future__ import annotations

from collections.abc import Callable

__all__ = [
    "FOUNDRY_ENTRA_SCOPE",
    "entra_token_provider",
]

FOUNDRY_ENTRA_SCOPE = "https://ai.azure.com/.default"
"""Token audience used by Azure AI Foundry and Azure OpenAI v1."""


def entra_token_provider(
    *,
    scope: str = FOUNDRY_ENTRA_SCOPE,
) -> Callable[[], str]:
    """Return a per-request Entra token provider for ``api_key=``.

    Wraps ``DefaultAzureCredential`` the same way Microsoft's Foundry
    samples do, so Azure CLI, managed identity, and environment credentials
    all work without a second auth strategy.

    Raises:
        ImportError: ``azure-identity`` is not installed.  Install the
            ``azure`` extra: ``pip install 'nucleusiq-openai-compatible[azure]'``.
    """
    try:
        from azure.identity import (  # type: ignore[import-not-found]
            DefaultAzureCredential,
            get_bearer_token_provider,
        )
    except ImportError as exc:
        raise ImportError(
            "Microsoft Entra ID auth needs the azure extra. Install "
            "nucleusiq-openai-compatible[azure] (azure-identity) and sign in "
            "with Azure CLI, managed identity, or the AZURE_* environment "
            "credentials."
        ) from exc

    return get_bearer_token_provider(DefaultAzureCredential(), scope)
