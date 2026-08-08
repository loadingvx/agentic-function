"""Global, mutable-by-design configuration.

We don't try to make this a sophisticated DI container. It's a single
singleton-ish object that holds defaults the user can override globally or
per-function. Thread-safety: best-effort — the common pattern is "set once at
startup, read many".

API keys are intentionally **not** stored here. Backends read credentials
from the environment (or explicit constructor args) so secrets never pass
through the shared config object or its debug logs.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any

from ..utils.logging import get_logger
from ..utils.redact import redact_mapping

_log = get_logger("config")

# Keys that look like credentials — rejected from ``configure()``.
_FORBIDDEN_CONFIG_KEYS = frozenset({
    "api_key",
    "openai_api_key",
    "anthropic_api_key",
    "minimax_api_key",
    "minimax_cn_api_key",
    "password",
    "secret",
    "token",
    "access_token",
    "client_secret",
})


def _forbidden_keys(keys: Any) -> list[str]:
    """Return sorted credential-like names present in ``keys`` (case-insensitive)."""
    return sorted(
        str(k) for k in keys if str(k).lower() in _FORBIDDEN_CONFIG_KEYS
    )


def _forbidden_keys_in_mapping(data: Mapping[Any, Any], *, prefix: str = "") -> list[str]:
    """Walk ``data`` (and nested mappings) for credential-like key names."""
    found: list[str] = []
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if str(key).lower() in _FORBIDDEN_CONFIG_KEYS:
            found.append(path)
        if isinstance(value, Mapping):
            found.extend(_forbidden_keys_in_mapping(value, prefix=path))
    return sorted(found)


@dataclass
class GlobalConfig:
    """Defaults applied to every ``@agentic_function`` unless overridden."""

    # Backend selection
    default_backend: str = "openai"            # "openai" | "anthropic" | "ollama" | "mock" | custom
    default_model: str = "gpt-4o-mini"

    # Generation defaults
    temperature: float = 0.2
    max_tokens: int | None = None
    top_p: float | None = None

    # Robustness
    max_retries: int = 2
    retry_initial_delay: float = 0.5
    retry_max_delay: float = 8.0
    request_timeout: float = 60.0

    # Cache
    cache_enabled: bool = False
    cache_dir: str | None = None                # if set + cache_enabled, use DiskCache

    # Tracing
    tracing_enabled: bool = True
    trace_include_messages: bool = True         # include prompts/responses in spans

    # Misc
    extra: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------
    def clone(self, **overrides: Any) -> "GlobalConfig":
        """Return a copy with the given fields replaced."""
        return replace(self, **overrides)


# Module-level singleton, lazily initialised.
_global_config = GlobalConfig()


def global_config() -> GlobalConfig:
    """Return the process-wide config singleton."""
    return _global_config


def configure(**kwargs: Any) -> GlobalConfig:
    """Override one or more global defaults.

    Example::

        from agentic_function import configure
        configure(default_model="gpt-4o", cache_enabled=True, max_retries=3)

    Credential-like kwargs (``api_key``, ``openai_api_key``, …) are rejected,
    including the same names nested under ``extra``. Set keys on the backend
    or via environment variables instead.
    """
    global _global_config
    if not kwargs:
        return _global_config

    bad = _forbidden_keys(kwargs)
    if bad:
        raise TypeError(
            "configure() refuses credential fields "
            f"{bad}; set API keys on the backend or via environment variables"
        )

    if "extra" in kwargs:
        extra = kwargs["extra"]
        if not isinstance(extra, Mapping):
            raise TypeError(
                "configure() extra must be a mapping, "
                f"got {type(extra).__name__}"
            )
        nested_bad = _forbidden_keys_in_mapping(extra)
        if nested_bad:
            raise TypeError(
                "configure() refuses credential fields in extra "
                f"{nested_bad}; set API keys on the backend or via "
                "environment variables"
            )

    known = {f.name for f in fields(GlobalConfig)}
    unknown = sorted(k for k in kwargs if k not in known)
    if unknown:
        raise TypeError(
            f"configure() got unexpected keyword argument(s): {unknown}"
        )

    _global_config = _global_config.clone(**kwargs)
    # Never log secrets — redact defensively even though credentials are rejected.
    _log.debug("configured: %s", redact_mapping(kwargs))
    return _global_config


def _env_defaults() -> dict[str, Any]:
    """Read non-secret environment defaults. Applied at import time.

    API keys are **not** loaded here; each backend reads its own env vars.
    """
    out: dict[str, Any] = {}
    if v := os.environ.get("AGENTIC_FUNCTION_MODEL"):
        out["default_model"] = v
    if v := os.environ.get("AGENTIC_FUNCTION_BACKEND"):
        out["default_backend"] = v
    if v := os.environ.get("AGENTIC_FUNCTION_CACHE"):
        out["cache_enabled"] = v.lower() in {"1", "true", "yes", "on"}
    if v := os.environ.get("AGENTIC_FUNCTION_CACHE_DIR"):
        out["cache_dir"] = v
    return out


# Apply env-derived defaults once, at import.
configure(**_env_defaults())
