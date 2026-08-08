# Examples

Runnable scripts under this directory. Examples `01`–`05` use `MockBackend` (no API key). Example `06` calls a live MiniMax backend.

```bash
python examples/01_sentiment_classification.py
python examples/02_information_extraction.py
python examples/03_summarization.py
python examples/04_intent_routing.py
python examples/05_composition.py
python examples/06_real_minimax.py   # requires MINIMAX_CN_API_KEY or MINIMAX_API_KEY
```

| File | What it shows |
| ---- | ------------- |
| `01_sentiment_classification.py` | Decorator + schema, sync/async call, metrics |
| `02_information_extraction.py` | Pydantic `BaseModel` as `output_schema` |
| `03_summarization.py` | Few-shots, multi-field output, cost/latency |
| `04_intent_routing.py` | Closed `Literal[...]` enum for routing |
| `05_composition.py` | Chain two agentic functions; export as OpenAI tool |
| `06_real_minimax.py` | Live MiniMax (Anthropic-compatible) end-to-end |
