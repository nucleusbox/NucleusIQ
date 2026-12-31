"""Optional Entra ID helper for Azure / Foundry."""

from __future__ import annotations

import sys

import pytest
from nucleusiq_openai_compatible.azure_auth import (
    FOUNDRY_ENTRA_SCOPE,
    entra_token_provider,
)


def test_foundry_scope() -> None:
    assert FOUNDRY_ENTRA_SCOPE == "https://ai.azure.com/.default"


def test_missing_azure_identity_is_actionable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "azure", None)
    monkeypatch.setitem(sys.modules, "azure.identity", None)
    with pytest.raises(ImportError, match="nucleusiq-openai-compatible\\[azure\\]"):
        entra_token_provider()


def test_entra_token_provider_wraps_default_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeCredential:
        pass

    def fake_provider(credential: object, scope: str):
        captured["credential"] = credential
        captured["scope"] = scope
        return lambda: "entra-token"

    fake_identity = type(sys)("azure.identity")
    fake_identity.DefaultAzureCredential = FakeCredential
    fake_identity.get_bearer_token_provider = fake_provider
    monkeypatch.setitem(sys.modules, "azure", type(sys)("azure"))
    monkeypatch.setitem(sys.modules, "azure.identity", fake_identity)

    provider = entra_token_provider()
    assert provider() == "entra-token"
    assert captured["scope"] == FOUNDRY_ENTRA_SCOPE
    assert isinstance(captured["credential"], FakeCredential)
