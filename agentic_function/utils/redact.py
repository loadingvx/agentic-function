"""Redact secrets from logs, ``repr`` output, and debug snapshots.

Never log or display raw API keys / bearer tokens. Callers should prefer
these helpers over ad-hoc string slicing.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

# Field / header names that almost always carry credentials.
_SENSITIVE_KEYS = frozenset({
    "api_key",
    "apikey",
    "api-key",
    "authorization",
    "auth",
    "access_token",
    "refresh_token",
    "id_token",
    "client_secret",
    "secret",
    "password",
    "passwd",
    "token",
    "openai_api_key",
    "anthropic_api_key",
    "minimax_api_key",
    "minimax_cn_api_key",
    "x-api-key",
})

# Common provider key shapes that may appear inside free-form error text.
_SECRET_VALUE_RE = re.compile(
    r"(?i)\b("
    r"sk-[A-Za-z0-9_\-]{8,}"
    r"|sk-ant-[A-Za-z0-9_\-]{8,}"
    r"|sk-cp-[A-Za-z0-9_\-]{8,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|Bearer\s+[A-Za-z0-9\-._~+/]+=*"
    r")\b"
)


def is_sensitive_key(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    normalized = key.strip().lower().replace(" ", "_")
    if normalized in _SENSITIVE_KEYS:
        return True
    return any(
        token in normalized
        for token in ("api_key", "apikey", "secret", "password", "authorization")
    )


def mask_secret(value: Any) -> str:
    """Return a display-safe stand-in for a credential.

    * ``None`` / empty → ``"<unset>"``
    * short values → ``"***"``
    * longer values → keep a short prefix hint + last 4 chars
      (e.g. ``"sk-***wxyz"``) so operators can tell *which* key is loaded
      without recovering it.
    """
    if value is None:
        return "<unset>"
    text = str(value)
    if not text:
        return "<unset>"
    if len(text) <= 8:
        return "***"
    prefix = text[:3] if text[:3].isalnum() or text.startswith("sk-") else ""
    if text.startswith("sk-"):
        # Keep ``sk-`` / ``sk-ant-`` / ``sk-cp-`` style prefix only.
        dash = text.find("-", 3)
        prefix = text[: dash + 1] if dash != -1 else "sk-"
    elif text.startswith("Bearer "):
        prefix = "Bearer "
    else:
        prefix = ""
    return f"{prefix}***{text[-4:]}"


def redact_string(text: str) -> str:
    """Mask secret-looking substrings inside free-form text."""
    if not text:
        return text

    def _sub(match: re.Match[str]) -> str:
        return mask_secret(match.group(0))

    return _SECRET_VALUE_RE.sub(_sub, text)


def redact_value(value: Any, *, key: Any = None) -> Any:
    """Redact a value, optionally keyed (dict field / header name)."""
    if is_sensitive_key(key):
        return mask_secret(value)
    if isinstance(value, str):
        return redact_string(value)
    if isinstance(value, Mapping):
        return redact_mapping(value)
    if isinstance(value, list):
        return [redact_value(v) for v in value[:50]]
    if isinstance(value, tuple):
        return tuple(redact_value(v) for v in value[:50])
    return value


def redact_mapping(data: Mapping[Any, Any]) -> dict[Any, Any]:
    """Return a shallow-copied mapping with secrets masked."""
    return {k: redact_value(v, key=k) for k, v in data.items()}
