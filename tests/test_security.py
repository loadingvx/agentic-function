"""Security: credentials must not leak via repr / config / snapshots / errors."""
from __future__ import annotations

import pytest

from agentic_function.backends.anthropic_backend import AnthropicBackend
from agentic_function.backends.openai_backend import OpenAIBackend
from agentic_function.errors import BackendError
from agentic_function.runtime.config import configure, global_config
from agentic_function.runtime.executor import _snapshot_messages, _snapshot_response
from agentic_function.utils.redact import mask_secret, redact_mapping, redact_string

FAKE_KEY = "sk-cp-THIS_IS_A_FAKE_SECRET_KEY_DO_NOT_USE_abc123XYZ"


def test_mask_secret_hides_payload():
    masked = mask_secret(FAKE_KEY)
    assert FAKE_KEY not in masked
    assert "***" in masked
    assert masked.endswith("XYZ") or masked.endswith(FAKE_KEY[-4:])


def test_redact_string_scrubs_embedded_keys():
    text = f"upstream failed with key={FAKE_KEY} please retry"
    out = redact_string(text)
    assert FAKE_KEY not in out
    assert "***" in out


def test_redact_mapping_masks_sensitive_keys():
    out = redact_mapping({
        "api_key": FAKE_KEY,
        "authorization": f"Bearer {FAKE_KEY}",
        "model": "MiniMax-M3",
    })
    assert out["model"] == "MiniMax-M3"
    assert FAKE_KEY not in out["api_key"]
    assert FAKE_KEY not in out["authorization"]


def test_openai_backend_repr_hides_api_key():
    backend = OpenAIBackend(api_key=FAKE_KEY)
    text = repr(backend)
    assert FAKE_KEY not in text
    assert "api_key=" in text
    assert "***" in text
    # Attribute access still works for real calls.
    assert backend.api_key == FAKE_KEY


def test_anthropic_backend_repr_hides_api_key():
    backend = AnthropicBackend(api_key=FAKE_KEY)
    text = repr(backend)
    assert FAKE_KEY not in text
    assert "***" in text
    assert backend.api_key == FAKE_KEY


def test_minimax_backend_repr_hides_api_key():
    # Fresh instance — do not mutate the process-wide registry singleton.
    backend = AnthropicBackend(
        name="minimax",
        api_key=FAKE_KEY,
        base_url="https://api.minimaxi.com/anthropic",
        default_model="MiniMax-M3",
    )
    text = repr(backend)
    assert FAKE_KEY not in text
    assert "***" in text


def test_configure_rejects_credential_kwargs():
    before = global_config().default_model
    with pytest.raises(TypeError, match="credential"):
        configure(openai_api_key=FAKE_KEY)
    with pytest.raises(TypeError, match="credential"):
        configure(api_key=FAKE_KEY)
    # Config unchanged.
    assert global_config().default_model == before


def test_configure_rejects_credential_keys_in_extra():
    before_extra = dict(global_config().extra)
    with pytest.raises(TypeError, match="credential"):
        configure(extra={"api_key": FAKE_KEY})
    with pytest.raises(TypeError, match="credential"):
        configure(extra={"OPENAI_API_KEY": FAKE_KEY, "region": "us"})
    with pytest.raises(TypeError, match="credential"):
        configure(extra={"settings": {"api_key": FAKE_KEY}})
    # Config unchanged — no secret stashed on the singleton.
    assert global_config().extra == before_extra
    assert FAKE_KEY not in repr(global_config())


def test_configure_rejects_non_mapping_extra():
    with pytest.raises(TypeError, match="extra must be a mapping"):
        configure(extra="api_key")  # type: ignore[arg-type]


def test_configure_rejects_unknown_kwargs():
    with pytest.raises(TypeError, match="unexpected"):
        configure(not_a_real_field=123)


def test_snapshot_messages_redacts_secrets():
    msgs = [
        {"role": "system", "content": f"use key {FAKE_KEY}"},
        {"role": "user", "content": "hello", "api_key": FAKE_KEY},
    ]
    snap = _snapshot_messages(msgs)
    blob = repr(snap)
    assert FAKE_KEY not in blob
    assert snap[0]["role"] == "system"
    assert "***" in snap[0]["content"]
    assert FAKE_KEY not in snap[1]["api_key"]


def test_snapshot_response_redacts_dict_secrets():
    snap = _snapshot_response({
        "label": "positive",
        "api_key": FAKE_KEY,
        "note": f"token={FAKE_KEY}",
    })
    assert snap["label"] == "positive"
    assert FAKE_KEY not in snap["api_key"]
    assert FAKE_KEY not in snap["note"]


def test_backend_error_message_redacts_secrets():
    exc = BackendError(f"Anthropic request failed: invalid key {FAKE_KEY}")
    assert FAKE_KEY not in str(exc)
    assert "***" in str(exc)
