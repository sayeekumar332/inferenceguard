"""Compare LangChain AIMessage responses without inventing provider evidence."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk


def _plain_text(message: AIMessage) -> str | None:
    """Return supported plain text; structured content and tool calls are unavailable."""
    if isinstance(message, AIMessageChunk):
        return None
    if not isinstance(message.content, str):
        return None
    if (
        message.tool_calls
        or message.invalid_tool_calls
        or message.additional_kwargs.get("tool_calls")
        or message.additional_kwargs.get("function_call")
    ):
        return None
    return message.content


def _finish_reason(message: AIMessage) -> str | None:
    value = message.response_metadata.get("finish_reason")
    return value if isinstance(value, str) and value else None


def compare_messages(
    reference: AIMessage,
    candidate: AIMessage,
    *,
    compare_finish_reason: bool = False,
) -> dict[str, Any]:
    """Compare selected response fields and report unsupported evidence explicitly.

    Input provenance and model configuration are not validated. Token IDs and
    log probabilities have no provider-independent mapping in this adapter.
    """
    if not isinstance(reference, AIMessage) or not isinstance(candidate, AIMessage):
        raise TypeError("reference and candidate must be LangChain AIMessage instances")
    if not isinstance(compare_finish_reason, bool):
        raise ValueError("compare_finish_reason must be a boolean")
    a, b = _plain_text(reference), _plain_text(candidate)
    ar, br = _finish_reason(reference), _finish_reason(candidate)
    text = "UNAVAILABLE" if a is None or b is None else ("MATCH" if a == b else "DIFFER")
    if not compare_finish_reason:
        finish = "NOT_CHECKED"
    elif ar is None or br is None:
        finish = "UNAVAILABLE"
    else:
        finish = "MATCH" if ar == br else "DIFFER"
    checks = {"text": text, "finish_reason": finish}
    if "DIFFER" in checks.values():
        verdict = "FAIL"
    elif "UNAVAILABLE" in checks.values():
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS"
    return {
        "schema_version": "1.0",
        "verdict": verdict,
        "checks": {
            **checks,
            "token_ids": "UNAVAILABLE",
            "logprobs": "UNAVAILABLE",
        },
        "availability": {
            "reference": {"text": a is not None, "finish_reason": ar is not None},
            "candidate": {"text": b is not None, "finish_reason": br is not None},
        },
        "limitations": [
            "Only plain-text AIMessage content is supported; tool calls, streaming chunks, "
            "and structured or multimodal content are unavailable.",
            "Token IDs and log probabilities are not mapped by this adapter.",
            "Model, tokenizer, prompt and sampling compatibility are not validated.",
        ],
    }
