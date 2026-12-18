"""LangChain integration checks against real AIMessage objects."""

import pytest

pytest.importorskip("langchain_core")
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableLambda

from inferenceguard.integrations.langchain import compare_messages


def test_runnable_matching_and_changed_text():
    chain = RunnableLambda(lambda text: AIMessage(content=text))
    baseline = chain.invoke("hello")
    assert compare_messages(baseline, chain.invoke("hello"))["verdict"] == "PASS"
    changed = compare_messages(baseline, chain.invoke("goodbye"))
    assert changed["verdict"] == "FAIL"
    assert changed["checks"]["text"] == "DIFFER"


def test_unmapped_provider_metadata_is_never_assumed_to_be_tokens():
    message = AIMessage(
        content="same",
        response_metadata={"token_ids": [1, 2], "logprobs": [0.1, 0.2]},
        usage_metadata={"input_tokens": 2, "output_tokens": 2, "total_tokens": 4},
    )
    report = compare_messages(message, message)
    assert report["verdict"] == "PASS"
    assert report["checks"]["token_ids"] == "UNAVAILABLE"  # noqa: S105
    assert report["checks"]["logprobs"] == "UNAVAILABLE"
    assert report["checks"]["finish_reason"] == "NOT_CHECKED"


@pytest.mark.parametrize(
    ("a", "b", "verdict", "status"),
    [
        ("stop", "stop", "PASS", "MATCH"),
        ("stop", "length", "FAIL", "DIFFER"),
        ("stop", None, "INCONCLUSIVE", "UNAVAILABLE"),
        (None, None, "INCONCLUSIVE", "UNAVAILABLE"),
    ],
)
def test_optional_finish_reason(a, b, verdict, status):
    left = AIMessage(content="same", response_metadata={"finish_reason": a})
    right = AIMessage(content="same", response_metadata={"finish_reason": b})
    report = compare_messages(left, right, compare_finish_reason=True)
    assert report["verdict"] == verdict
    assert report["checks"]["finish_reason"] == status


def test_text_difference_preserved_when_finish_reason_unavailable():
    report = compare_messages(
        AIMessage(content="one"), AIMessage(content="two"), compare_finish_reason=True
    )
    assert report["verdict"] == "FAIL"
    assert report["checks"]["finish_reason"] == "UNAVAILABLE"


@pytest.mark.parametrize(
    "message",
    [
        AIMessage(content=[{"type": "text", "text": "hello"}]),
        AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "1"}]),
        AIMessage(content="", additional_kwargs={"function_call": {"name": "search"}}),
        AIMessageChunk(content="hello"),
    ],
)
def test_unsupported_response_never_produces_text_pass(message):
    report = compare_messages(message, message)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["checks"]["text"] == "UNAVAILABLE"


def test_invalid_message_and_options_are_rejected():
    with pytest.raises(TypeError):
        compare_messages(HumanMessage(content="hello"), AIMessage(content="hello"))
    with pytest.raises(ValueError):
        compare_messages(AIMessage(content="x"), AIMessage(content="x"), compare_finish_reason=1)
