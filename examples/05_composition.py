"""Example 5 — Compose agentic functions and export one as an OpenAI tool.

Run:  python examples/05_composition.py
"""
from __future__ import annotations

from typing import Any

from agentic_function import AgenticResult, agentic_function, set_default_backend
from agentic_function.backends.mock_backend import MockBackend


def main() -> None:
    backend = MockBackend()
    set_default_backend(backend)

    @agentic_function(output_schema={"topic": str, "tone": str})
    def extract_topic(text: str) -> AgenticResult:
        """Extract the main topic and tone of a text."""

    @agentic_function(
        output_schema={"summary": str, "tags": list[str], "score": float}
    )
    def make_summary(text: str, topic: str, tone: str) -> AgenticResult:
        """Summarise ``text`` guided by the extracted ``topic`` and ``tone``."""

    def route(req: dict) -> Any:
        schema_name = req["output_schema"].model_class.__name__
        if "extract_topic" in schema_name:
            return {"topic": "OpenAI", "tone": "informational"}
        return {
            "summary": "OpenAI ships GPT-5 with multimodal and 1M-token support.",
            "tags": ["openai", "gpt-5", "ai"],
            "score": 0.9,
        }

    backend.register(route)

    article = "OpenAI today announced GPT-5..."

    t = extract_topic(article)
    s = make_summary(article, t.topic, t.tone)
    print("--- composition ---")
    print(f"topic    : {t.topic}")
    print(f"summary  : {s.summary}")
    print(f"tags     : {s.tags}")

    from agentic_function import as_openai_tool
    import json

    tool = as_openai_tool(make_summary)
    print("\n--- OpenAI tool schema ---")
    print(json.dumps(tool, indent=2))


if __name__ == "__main__":
    main()