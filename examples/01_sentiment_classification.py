"""Example 1 — Sentiment classification with MockBackend (no API key).

Run:  python examples/01_sentiment_classification.py
"""
from __future__ import annotations

import asyncio

from agentic_function import AgenticResult, agentic_function, set_default_backend
from agentic_function.backends.mock_backend import MockBackend
from agentic_function.testing import mock_llm


def main() -> None:
    set_default_backend(MockBackend())
    mock_llm(
        output={
            "label": "positive",
            "confidence": 0.94,
            "reasoning": "Strong positive adjectives, exclamation mark, no negation.",
        }
    )

    @agentic_function(
        output_schema={
            "label": str,
            "confidence": float,
            "reasoning": str,
        },
        temperature=0.0,
    )
    def classify_sentiment(text: str) -> AgenticResult:
        """Classify the sentiment of ``text``.

        Output:
        - label: one of "positive" | "negative" | "neutral"
        - confidence: float between 0.0 and 1.0
        - reasoning: short justification (<= 80 chars)
        """

    result = classify_sentiment("The launch today was absolutely amazing!")
    assert result.label == "positive"
    assert 0.0 <= result.confidence <= 1.0
    print(f"label       : {result.label}")
    print(f"confidence  : {result.confidence}")
    print(f"reasoning   : {result.reasoning}")

    aresult = asyncio.run(classify_sentiment.acall("meh."))
    print(f"\n[async] label : {aresult.label}")

    print(f"\nlatency_ms  : {result.metrics.latency_ms}")
    print(f"tokens      : {result.metrics.usage.prompt_tokens} in / "
          f"{result.metrics.usage.completion_tokens} out")


if __name__ == "__main__":
    main()