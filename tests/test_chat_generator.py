import json
from copy import deepcopy
from unittest.mock import AsyncMock, patch

import pytest
from haystack import Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.components.generators.utils import print_streaming_chunk
from haystack.dataclasses import ChatMessage, ChatRole
from haystack.tools import create_tool_from_function
from haystack.utils.auth import Secret
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from haystack_integrations.components.generators.atmorouter import AtmoRouterChatGenerator

TEST_KEY = "atmorouter-unit-test-key"
MODEL = "zai/glm-5.4"
BASE_URL = "https://atmorouter.dev/v1"
CLIENT_MODULE = "haystack.components.generators.chat.openai"


@pytest.fixture
def api_key(monkeypatch):
    monkeypatch.setenv("ATMOROUTER_API_KEY", TEST_KEY)
    return TEST_KEY


@pytest.fixture
def completion():
    return ChatCompletion(
        id="chat-test",
        object="chat.completion",
        created=1,
        model=MODEL,
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Pong."},
                "finish_reason": "stop",
            }
        ],
    )


def get_store_hours(city: str) -> str:
    """Return the opening hours of the store in a city."""
    return f"{city}: 09:00–17:00"


def test_defaults(api_key):
    generator = AtmoRouterChatGenerator()

    assert isinstance(generator, OpenAIChatGenerator)
    assert generator.api_key.resolve_value() == api_key
    assert generator.model == MODEL
    assert generator.api_base_url == BASE_URL
    assert generator.streaming_callback is None
    assert generator.generation_kwargs == {}


def test_missing_key_raises():
    with pytest.raises(ValueError, match="ATMOROUTER_API_KEY"):
        AtmoRouterChatGenerator()


def test_openai_key_is_ignored(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-unit-test-key")
    with pytest.raises(ValueError, match="ATMOROUTER_API_KEY"):
        AtmoRouterChatGenerator()


def test_empty_key_raises(monkeypatch):
    monkeypatch.setenv("ATMOROUTER_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-unit-test-key")
    with pytest.raises(ValueError, match="ATMOROUTER_API_KEY"):
        AtmoRouterChatGenerator()


def test_key_removed_before_client_initialization(api_key, monkeypatch):
    generator = AtmoRouterChatGenerator(
        api_key=Secret.from_env_var("ATMOROUTER_API_KEY", strict=False)
    )
    monkeypatch.delenv("ATMOROUTER_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-unit-test-key")

    with patch(f"{CLIENT_MODULE}.OpenAI") as client:
        with pytest.raises(ValueError, match="ATMOROUTER_API_KEY"):
            generator.warm_up()
        client.assert_not_called()


def test_custom_base_url(api_key):
    base_url = "https://gateway.example/v1"
    generator = AtmoRouterChatGenerator(api_base_url=base_url)

    with patch(f"{CLIENT_MODULE}.OpenAI") as client:
        generator.warm_up()

    assert generator.api_base_url == base_url
    assert client.call_args.kwargs["base_url"] == base_url


def test_round_trip_with_custom_configuration(monkeypatch):
    monkeypatch.setenv("CUSTOM_ATMOROUTER_KEY", TEST_KEY)
    monkeypatch.setenv("HAYSTACK_DESERIALIZATION_ALLOWLIST", __name__)
    generator = AtmoRouterChatGenerator(
        api_key=Secret.from_env_var("CUSTOM_ATMOROUTER_KEY"),
        api_base_url="https://gateway.example/v1",
        model="zai/glm-5.3-flash",
        streaming_callback=print_streaming_chunk,
        generation_kwargs={"max_tokens": 400, "temperature": 0.2},
        tools=[create_tool_from_function(get_store_hours)],
        timeout=10.0,
        max_retries=2,
        http_client_kwargs={"trust_env": False},
        extra_headers={"X-Request-Source": "test"},
    )
    serialized = generator.to_dict()
    original = deepcopy(serialized)

    restored = AtmoRouterChatGenerator.from_dict(serialized)

    assert type(restored) is AtmoRouterChatGenerator
    assert restored.api_key.resolve_value() == TEST_KEY
    assert restored.streaming_callback is print_streaming_chunk
    assert restored.to_dict() == original
    assert serialized == original


def test_serialized_api_key_is_an_environment_reference(api_key):
    serialized = AtmoRouterChatGenerator().to_dict()

    assert serialized["init_parameters"]["api_key"] == {
        "type": "env_var",
        "env_vars": ["ATMOROUTER_API_KEY"],
        "strict": True,
    }
    assert api_key not in json.dumps(serialized)


def test_token_secret_cannot_be_serialized():
    generator = AtmoRouterChatGenerator(api_key=Secret.from_token(TEST_KEY))

    with pytest.raises(ValueError) as error:
        generator.to_dict()

    assert TEST_KEY not in str(error.value)


def test_run(api_key, completion):
    generator = AtmoRouterChatGenerator(
        generation_kwargs={"max_tokens": 400, "temperature": 0.2},
        extra_headers={"X-Request-Source": "default", "X-Trace": "on"},
    )
    with patch(f"{CLIENT_MODULE}.OpenAI") as client:
        create = client.return_value.chat.completions.create
        create.return_value = completion
        result = generator.run(
            [ChatMessage.from_user("Ping.")],
            generation_kwargs={
                "temperature": 0.5,
                "extra_headers": {"X-Request-Source": "request"},
            },
        )

    assert result["replies"][0].text == "Pong."
    assert result["replies"][0].role == ChatRole.ASSISTANT
    assert client.call_args.kwargs["api_key"] == api_key
    assert client.call_args.kwargs["base_url"] == BASE_URL
    create.assert_called_once()
    request = create.call_args.kwargs
    assert request["model"] == MODEL
    assert request["messages"] == [{"role": "user", "content": "Ping."}]
    assert request["max_tokens"] == 400
    assert request["temperature"] == 0.5
    assert request["stream"] is False
    assert request["extra_headers"] == {"X-Request-Source": "request", "X-Trace": "on"}


@pytest.mark.asyncio
async def test_run_async(api_key, completion):
    generator = AtmoRouterChatGenerator(
        generation_kwargs={"max_tokens": 400},
        extra_headers={"X-Request-Source": "async"},
    )
    with patch(f"{CLIENT_MODULE}.AsyncOpenAI") as client:
        create = AsyncMock(return_value=completion)
        client.return_value.chat.completions.create = create
        result = await generator.run_async([ChatMessage.from_user("Ping.")])

    assert result["replies"][0].text == "Pong."
    assert client.call_args.kwargs["api_key"] == api_key
    assert client.call_args.kwargs["base_url"] == BASE_URL
    create.assert_awaited_once()
    assert create.call_args.kwargs["extra_headers"] == {"X-Request-Source": "async"}


def test_streaming_callback(api_key):
    deltas = [
        ({"role": "assistant"}, None),
        ({"content": "Pong"}, None),
        ({"content": "."}, None),
        ({}, "stop"),
    ]
    chunks = [
        ChatCompletionChunk(
            id="chat-test",
            object="chat.completion.chunk",
            created=1,
            model=MODEL,
            choices=[{"index": 0, "delta": delta, "finish_reason": reason}],
        )
        for delta, reason in deltas
    ]
    received = []
    generator = AtmoRouterChatGenerator(generation_kwargs={"max_tokens": 400})

    with patch(f"{CLIENT_MODULE}.OpenAI") as client:
        create = client.return_value.chat.completions.create
        create.return_value = iter(chunks)
        result = generator.run([ChatMessage.from_user("Ping.")], streaming_callback=received.append)

    assert create.call_args.kwargs["stream"] is True
    assert [chunk.content for chunk in received if chunk.content] == ["Pong", "."]
    assert received[-1].finish_reason == "stop"
    assert result["replies"][0].text == "Pong."


def test_tool_call(api_key, completion):
    tool = create_tool_from_function(get_store_hours)
    generator = AtmoRouterChatGenerator(tools=[tool], generation_kwargs={"max_tokens": 400})
    response = completion.model_dump()
    response["choices"] = [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "arguments": '{"city": "Bandung"}',
                        },
                    }
                ],
            },
        }
    ]
    with patch(f"{CLIENT_MODULE}.OpenAI") as client:
        create = client.return_value.chat.completions.create
        create.return_value = ChatCompletion.model_validate(response)
        result = generator.run(
            [ChatMessage.from_user("Look up the store hours in Bandung.")],
            generation_kwargs={"tool_choice": "required"},
        )

    assert create.call_args.kwargs["tools"][0]["function"]["name"] == tool.name
    (call,) = result["replies"][0].tool_calls
    assert call.tool_name == tool.name
    assert call.arguments == {"city": "Bandung"}


def test_pipeline_round_trip(api_key, completion):
    pipeline = Pipeline()
    pipeline.add_component(
        "prompt",
        ChatPromptBuilder(
            template=[ChatMessage.from_user("Hello {{ name }}.")],
            required_variables=["name"],
        ),
    )
    pipeline.add_component(
        "chat", AtmoRouterChatGenerator(generation_kwargs={"max_tokens": 400})
    )
    pipeline.connect("prompt.prompt", "chat.messages")
    serialized = pipeline.dumps()
    assert api_key not in serialized
    restored = Pipeline.loads(serialized)

    with patch(f"{CLIENT_MODULE}.OpenAI") as client:
        create = client.return_value.chat.completions.create
        create.return_value = completion
        result = restored.run({"prompt": {"name": "Bandung"}})

    assert result["chat"]["replies"][0].text == "Pong."
    assert create.call_args.kwargs["messages"] == [{"role": "user", "content": "Hello Bandung."}]
