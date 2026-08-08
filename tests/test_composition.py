"""Tests for composition helpers (registry, tool conversion).

Tool-schema checks stay hermetic; one live invoke covers end-to-end call wiring.
"""
from __future__ import annotations

import pytest

from agentic_function import AgenticResult, agentic_function
from agentic_function.composition import (
    as_anthropic_tool,
    as_openai_tool,
    get_function,
    get_global_registry,
    register,
)
from agentic_function.errors import RegistrationError
from live_helpers import LIVE_FN_KW, pace_live_call


@pytest.fixture
def registered_fn(mock_backend):
    mock_backend.register(lambda req: {"label": "x", "score": 0.1})

    @agentic_function(backend="mock", output_schema={"label": str, "score": float})
    def classify(text: str) -> AgenticResult:
        """Classify the sentiment of ``text``."""

    register(classify, name="classify_sentiment")
    return classify


def test_register_and_lookup(registered_fn):
    fn = get_function("classify_sentiment")
    assert fn is registered_fn


def test_register_duplicate_raises(registered_fn):
    with pytest.raises(RegistrationError):
        register(registered_fn, name="classify_sentiment")


def test_register_overwrite(registered_fn):
    register(registered_fn, name="classify_sentiment", allow_overwrite=True)


def test_lookup_missing_raises():
    with pytest.raises(RegistrationError):
        get_function("does_not_exist")


def test_openai_tool_schema(registered_fn):
    tool = as_openai_tool(registered_fn)
    assert tool["type"] == "function"
    fn = tool["function"]
    assert fn["name"] == "classify"
    assert "sentiment" in fn["description"].lower() or "Classify" in fn["description"]
    assert "text" in fn["parameters"]["properties"]
    assert fn["parameters"]["required"] == ["text"]


def test_anthropic_tool_schema(registered_fn):
    tool = as_anthropic_tool(registered_fn)
    assert tool["name"] == "classify"
    assert "input_schema" in tool


def test_registry_global_singleton():
    assert get_global_registry() is get_global_registry()


@pytest.mark.live_llm
def test_composed_live_call(live_backend):
    @agentic_function(
        **LIVE_FN_KW,
        output_schema={"topic": str, "tone": str},
    )
    def extract_topic(text: str) -> AgenticResult:
        """Extract the main topic and tone of ``text``.

        - topic: short noun phrase
        - tone: one of informational, positive, negative, neutral
        """

    @agentic_function(
        **LIVE_FN_KW,
        output_schema={"summary": str, "score": float},
    )
    def make_summary(text: str, topic: str, tone: str) -> AgenticResult:
        """Summarise ``text`` in one sentence guided by ``topic`` and ``tone``.

        - summary: one sentence
        - score: quality estimate in [0.0, 1.0]
        """

    article = (
        "OpenAI announced a new multimodal model with a large context window "
        "and improved reasoning on public benchmarks."
    )
    topic = extract_topic(article)
    pace_live_call()
    summary = make_summary(article, topic.topic, topic.tone)
    assert topic.topic.strip()
    assert topic.tone.strip()
    assert summary.summary.strip()
    assert 0.0 <= float(summary.score) <= 1.0
    assert summary.metrics.backend == "minimax"
