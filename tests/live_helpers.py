"""Shared knobs for live MiniMax tests (rate-limit friendly)."""
from __future__ import annotations

import os
import time

from agentic_function.runtime.retry import RetryPolicy

# Generous backoff: MiniMax token-plan accounts often return 429 under burst.
LIVE_RETRY_POLICY = RetryPolicy(
    max_retries=6,
    initial_delay=4.0,
    max_delay=45.0,
    exponential_base=2.0,
    jitter=True,
)

LIVE_FN_KW: dict = {
    "backend": "minimax",
    "temperature": 0.0,
    "max_retries": 6,
    "retry_policy": LIVE_RETRY_POLICY,
}

# Extra pause between *calls inside the same test* (composition / cache warm-up).
_LIVE_CALL_GAP_SECONDS = float(os.environ.get("AGENTIC_LIVE_CALL_GAP", "5"))


def pace_live_call() -> None:
    """Sleep between successive live LLM calls in one test."""
    if _LIVE_CALL_GAP_SECONDS > 0:
        time.sleep(_LIVE_CALL_GAP_SECONDS)
