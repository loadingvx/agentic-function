"""Extract HTTP status codes from provider SDK exceptions."""
from __future__ import annotations

from typing import Any


def extract_status_code(exc: BaseException | None) -> int | None:
    """Best-effort HTTP status from an OpenAI / Anthropic-style exception.

    Looks at ``status_code`` / ``status`` on the exception and on a nested
    ``response`` object. Returns ``None`` when nothing usable is found.
    """
    if exc is None:
        return None
    code = _as_status(getattr(exc, "status_code", None))
    if code is not None:
        return code
    code = _as_status(getattr(exc, "status", None))
    if code is not None:
        return code
    response = getattr(exc, "response", None)
    if response is not None:
        code = _as_status(getattr(response, "status_code", None))
        if code is not None:
            return code
        code = _as_status(getattr(response, "status", None))
        if code is not None:
            return code
    return None


def _as_status(value: Any) -> int | None:
    if isinstance(value, int) and 100 <= value <= 599:
        return value
    if isinstance(value, str) and value.isdigit():
        code = int(value)
        if 100 <= code <= 599:
            return code
    return None
