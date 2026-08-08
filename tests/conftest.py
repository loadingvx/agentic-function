"""Shared test fixtures.

* Unit / hermetic tests keep using ``MockBackend``.
* End-to-end happy paths use the live ``minimax`` backend when
  ``MINIMAX_CN_API_KEY`` or ``MINIMAX_API_KEY`` is set (see ``live_backend``).
"""
from __future__ import annotations

import os

import pytest

from agentic_function import MockBackend, register_backend
from agentic_function.runtime.cache import InMemoryCache, set_cache
from agentic_function.runtime.config import configure


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "live_llm: hits the real MiniMax backend (needs API key + network)",
    )


def has_minimax_key() -> bool:
    return bool(
        os.environ.get("MINIMAX_CN_API_KEY") or os.environ.get("MINIMAX_API_KEY")
    )


# Seconds to wait *before each* live_llm test. Token-plan MiniMax accounts
# rate-limit aggressively when tests burst; keep this high for local runs.
_LIVE_LLM_PACE_SECONDS = float(os.environ.get("AGENTIC_LIVE_LLM_PACE", "8"))


@pytest.fixture(autouse=True)
def _pace_live_llm_tests(request):
    """Space out live MiniMax calls so token-plan rate limits are less likely."""
    if request.node.get_closest_marker("live_llm") is not None:
        import time

        time.sleep(_LIVE_LLM_PACE_SECONDS)
    yield


@pytest.fixture(autouse=True)
def _isolate_global_state():
    """Reset global mutable state between tests."""
    set_cache(InMemoryCache())
    configure(
        max_retries=0,
        cache_enabled=False,
        default_model="mock-model",
        default_backend="mock",
    )
    from agentic_function.backends.base import set_default_backend
    from agentic_function.runtime.aggregator import install_default_aggregator
    from agentic_function.runtime.budget import install_budget_tracker

    set_default_backend(None)
    install_default_aggregator(None)
    install_budget_tracker(None)
    from agentic_function.composition.registry import get_global_registry

    get_global_registry()._store.clear()
    from agentic_function.backends.base import _registry

    _registry.pop("test_backend", None)
    yield
    set_default_backend(None)
    install_default_aggregator(None)
    install_budget_tracker(None)


@pytest.fixture
def mock_backend():
    """A fresh MockBackend registered as 'mock'."""
    backend = MockBackend()
    register_backend("mock", backend)
    return backend


@pytest.fixture
def canned(mock_backend):
    """A MockBackend pre-loaded with a default response builder."""
    mock_backend.default_response = {
        "label": "neutral",
        "score": 0.5,
        "reason": "mock default",
    }
    return mock_backend


@pytest.fixture
def live_backend():
    """Install the registered MiniMax backend as the process default.

    Skips when no MiniMax API key is available so offline CI still works
    for hermetic tests.
    """
    if not has_minimax_key():
        pytest.skip("MINIMAX_CN_API_KEY or MINIMAX_API_KEY required for live LLM tests")

    from agentic_function.backends import get_backend, set_default_backend

    try:
        backend = get_backend("minimax")
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"minimax backend unavailable: {exc}")

    set_default_backend(backend)
    configure(
        max_retries=5,
        cache_enabled=False,
        default_backend="minimax",
        default_model=getattr(backend, "default_model", None) or "MiniMax-M3",
    )
    return backend
