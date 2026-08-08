"""End-to-end tests for the decorator and executor.

Happy-path calls use the live MiniMax backend (``live_backend``).
Retry / cache-count / parse-robustness cases stay on ``MockBackend``.
"""
from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel

from agentic_function import (
    AgenticResult,
    agentic_function,
)
from agentic_function.errors import RetryExhaustedError
from live_helpers import LIVE_FN_KW, pace_live_call


# ---------------------------------------------------------------------------
# Live MiniMax happy-path
# ---------------------------------------------------------------------------
@pytest.mark.live_llm
def test_dynamic_schema_call(live_backend):
    @agentic_function(
        **LIVE_FN_KW,
        output_schema={"label": str, "score": float},
    )
    def classify(text: str) -> AgenticResult:
        """Classify sentiment of ``text``.

        - label: one of "positive", "negative", "neutral"
        - score: confidence float in [0.0, 1.0]
        """

    r = classify("I love this product, it is wonderful!")
    assert r.label.lower() in {"positive", "negative", "neutral"}
    assert 0.0 <= float(r.score) <= 1.0
    assert isinstance(r._raw_output, (dict, str))
    assert len(r._messages) >= 2
    assert r._metrics.successful
    assert r._metrics.backend == "minimax"
    assert r._metrics.model


@pytest.mark.live_llm
def test_pydantic_schema_call(live_backend):
    class Out(BaseModel):
        sentiment: str
        confidence: float

    @agentic_function(
        **LIVE_FN_KW,
        output_schema=Out,
    )
    def classify(text: str) -> Out:
        """Classify sentiment of ``text``.

        - sentiment: one of "positive", "negative", "neutral"
        - confidence: float in [0.0, 1.0]
        """

    r = classify("This is terrible and disappointing.")
    assert isinstance(r, Out)
    assert r.sentiment.lower() in {"positive", "negative", "neutral"}
    assert 0.0 <= float(r.confidence) <= 1.0


@pytest.mark.live_llm
def test_inherit_from_agentic_result(live_backend):
    class Out(AgenticResult):
        label: str

    @agentic_function(
        **LIVE_FN_KW,
        output_schema=Out,
    )
    def f(text: str) -> Out:
        """Return the sentiment label of ``text`` as positive|negative|neutral."""

    r = f("Absolutely fantastic news today!")
    assert r.label.lower() in {"positive", "negative", "neutral"}
    assert r._raw_output is not None
    assert r._metrics.successful
    assert r._metrics.backend == "minimax"


@pytest.mark.live_llm
def test_bare_decorator_with_pydantic_return(live_backend):
    @agentic_function(**LIVE_FN_KW)
    def f(text: str) -> _ModuleOut:
        """Count how many words are in ``text``. Return JSON field x as that integer."""

    r = f("one two three")
    assert isinstance(r.x, int)
    assert r.x >= 1


class _ModuleOut(BaseModel):
    x: int


def test_decorator_with_no_schema_raises():
    with pytest.raises(Exception):
        @agentic_function(backend="mock")
        def f(text: str) -> str:
            """No schema."""


# ---------------------------------------------------------------------------
# JSON parsing robustness (MockBackend — controlled malformed payloads)
# ---------------------------------------------------------------------------
def test_response_with_markdown_fence(mock_backend):
    mock_backend.force_string_output = True
    mock_backend.register(lambda req: {"label": "neutral", "score": 0.5})

    @agentic_function(backend="mock", output_schema={"label": str, "score": float})
    def classify(text: str) -> AgenticResult:
        """..."""

    r = classify("hi")
    assert r.label == "neutral"
    assert r.score == 0.5


def test_response_with_garbage_around_json(mock_backend):
    mock_backend.force_string_output = True

    def handler(req):
        return (
            "Sure! Here's my analysis:\n"
            "```json\n"
            '{"label": "negative", "score": 0.2}\n'
            "```\n"
            "Hope that helps!"
        )

    mock_backend.register(handler)

    @agentic_function(backend="mock", output_schema={"label": str, "score": float})
    def classify(text: str) -> AgenticResult:
        """..."""

    r = classify("hi")
    assert r.label == "negative"
    assert r.score == 0.2


# ---------------------------------------------------------------------------
# Retries (MockBackend — injected failures)
# ---------------------------------------------------------------------------
def test_retry_then_success(mock_backend):
    """Handler fails first time with non-retryable error."""
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("flaky")
        return {"x": 1}

    mock_backend.register(handler)

    @agentic_function(backend="mock", output_schema={"x": int}, max_retries=2)
    def f(text: str) -> AgenticResult:
        """..."""

    with pytest.raises(RetryExhaustedError):
        f("hi")


def test_max_retries_with_transient_error_succeeds(mock_backend):
    from agentic_function.errors import BackendError

    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 2:
            raise BackendError("transient")
        return {"x": 99}

    mock_backend.register(handler)

    @agentic_function(backend="mock", output_schema={"x": int}, max_retries=2)
    def f(text: str) -> AgenticResult:
        """..."""

    r = f("hi")
    assert r.x == 99
    assert calls["n"] == 2
    assert r.metrics.attempts == 2
    assert r.metrics.retries == 1
    assert r.metrics.recovered is True
    assert r.metrics.error is None
    assert r.metrics.error_category is None
    assert len(r.metrics.attempt_errors) == 1
    assert r.metrics.attempt_errors[0].category == "backend"


def test_retry_exhausted_carries_metrics_and_categories(mock_backend):
    from agentic_function.errors import BackendError, RetryExhaustedError

    mock_backend.register(lambda req: (_ for _ in ()).throw(BackendError("always")))

    @agentic_function(backend="mock", output_schema={"x": int}, max_retries=2)
    def f(text: str) -> AgenticResult:
        """..."""

    with pytest.raises(RetryExhaustedError) as ei:
        f("hi")
    exc = ei.value
    assert exc.attempts == 3
    assert exc.retries == 2
    assert exc.error_category == "backend"
    assert exc.metrics is not None
    assert exc.metrics.successful is False
    assert len(exc.attempt_errors) == 3
    assert all(a.category == "backend" for a in exc.attempt_errors)


# ---------------------------------------------------------------------------
# Async / cache / descriptor
# ---------------------------------------------------------------------------
@pytest.mark.live_llm
def test_async_call(live_backend):
    @agentic_function(
        **LIVE_FN_KW,
        output_schema={"x": int},
    )
    def f(text: str) -> AgenticResult:
        """Return how many characters are in ``text`` as integer field x."""

    result = asyncio.run(f.acall("abcd"))
    assert isinstance(result.x, int)
    assert result.x >= 1
    assert result.metrics.backend == "minimax"


@pytest.mark.live_llm
def test_cache_hit(live_backend):
    @agentic_function(
        **LIVE_FN_KW,
        output_schema={"label": str},
        cache=True,
    )
    def f(text: str) -> AgenticResult:
        """Classify sentiment of ``text`` as label: positive|negative|neutral."""

    r1 = f("I am happy with this purchase.")
    # Second call should be a cache hit (no network); small gap still keeps
    # ordering deterministic if cache write is slightly delayed.
    pace_live_call()
    r2 = f("I am happy with this purchase.")
    assert r1.label.lower() in {"positive", "negative", "neutral"}
    assert r2.label == r1.label
    assert r1.metrics.cache_hit is False
    assert r2.metrics.cache_hit is True


def test_cache_disabled(mock_backend):
    mock_backend.register(lambda req: {"x": 1})

    @agentic_function(backend="mock", output_schema={"x": int}, cache=False)
    def f(text: str) -> AgenticResult:
        """..."""

    f("hello")
    f("hello")
    assert len(mock_backend.calls) == 2


@pytest.mark.live_llm
def test_method_decoration(live_backend):
    class Service:
        @agentic_function(
            **LIVE_FN_KW,
            output_schema={"label": str},
        )
        def classify(self, text: str) -> AgenticResult:
            """Classify sentiment of ``text`` as label: positive|negative|neutral."""

    s = Service()
    r = s.classify("Great job everyone!")
    assert r.label.lower() in {"positive", "negative", "neutral"}
    assert Service.classify is not None
