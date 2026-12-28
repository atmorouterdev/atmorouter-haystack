"""Opt-in tests for the AtmoRouter API."""

import os

import pytest
from haystack.dataclasses import ChatMessage
from haystack.tools import create_tool_from_function

from haystack_integrations.components.generators.atmorouter import AtmoRouterChatGenerator

pytestmark = pytest.mark.live


@pytest.fixture
def generator():
    if not os.environ.get("ATMOROUTER_API_KEY"):
        pytest.skip("ATMOROUTER_API_KEY is required for live tests")

    chat = AtmoRouterChatGenerator(
        model=os.environ.get("ATMOROUTER_TEST_MODEL", "zai/glm-5.4"),
        generation_kwargs={"max_tokens": 600},
    )
    yield chat
    chat.close()


def test_live_chat(generator):
    result = generator.run([ChatMessage.from_user("Reply with the single word pong.")])

    assert (result["replies"][0].text or "").strip()


def test_live_streaming(generator):
    chunks = []
    result = generator.run(
        [ChatMessage.from_user("Count from one to five.")],
        streaming_callback=chunks.append,
    )

    streamed_text = "".join(chunk.content for chunk in chunks)
    assert streamed_text.strip()
    assert result["replies"][0].text == streamed_text


def get_store_hours(city: str) -> str:
    """Look up the hours of a store in a city."""
    return f"{city}: 09:00–17:00"


def test_live_tool_call(generator):
    store_hours = create_tool_from_function(get_store_hours)
    result = generator.run(
        [ChatMessage.from_user("Use the tool to look up opening hours in Bandung.")],
        tools=[store_hours],
        generation_kwargs={"tool_choice": "required"},
    )

    calls = result["replies"][0].tool_calls
    assert calls
    assert calls[0].tool_name == store_hours.name
    assert calls[0].arguments["city"] == "Bandung"
