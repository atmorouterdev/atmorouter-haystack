# atmorouter-haystack

`AtmoRouterChatGenerator` connects Haystack to the OpenAI-compatible Chat
Completions API. Use it directly or add it to a Haystack pipeline for sync and
async chat, streaming, and tool calling. [AtmoRouter](https://atmorouter.dev) ·
[Documentation](https://atmorouter.dev/docs)

## Install

Requires Python 3.11+ and Haystack (`haystack-ai>=3.5.0`).

```bash
pip install atmorouter-haystack
```

Set your AtmoRouter API key in the environment.

```bash
export ATMOROUTER_API_KEY="your-key"
```

## Quickstart

```python
from haystack.dataclasses import ChatMessage
from haystack_integrations.components.generators.atmorouter import AtmoRouterChatGenerator

generator = AtmoRouterChatGenerator(generation_kwargs={"max_tokens": 400})
result = generator.run([ChatMessage.from_user("Name three Indonesian islands.")])
print(result["replies"][0].text)
```

## Streaming

Pass a callback to `run` to receive `StreamingChunk` objects as they arrive.

```python
from haystack.components.generators.utils import print_streaming_chunk
from haystack.dataclasses import ChatMessage
from haystack_integrations.components.generators.atmorouter import AtmoRouterChatGenerator

generator = AtmoRouterChatGenerator(generation_kwargs={"max_tokens": 400})
generator.run(
    [ChatMessage.from_user("Count from one to five.")],
    streaming_callback=print_streaming_chunk,
)
print()
```

## Tools

Pass Haystack tools to the generator. Execute the returned calls with
`Tool.invoke` and send their results back as tool messages.

```python
from haystack.dataclasses import ChatMessage
from haystack.tools import create_tool_from_function
from haystack_integrations.components.generators.atmorouter import AtmoRouterChatGenerator


def convert_km_to_miles(kilometers: float) -> float:
    """Convert a distance in kilometers to miles."""
    return round(kilometers / 1.609344, 2)


conversion_tool = create_tool_from_function(convert_km_to_miles)
generator = AtmoRouterChatGenerator(
    tools=[conversion_tool], generation_kwargs={"max_tokens": 400}
)
messages = [ChatMessage.from_user("Use the conversion tool to convert 15 km to miles.")]
replies = generator.run(messages, generation_kwargs={"tool_choice": "required"})["replies"]
tool_messages = [
    ChatMessage.from_tool(str(conversion_tool.invoke(**call.arguments)), origin=call)
    for call in replies[0].tool_calls
    if call.tool_name == conversion_tool.name
]
result = generator.run(messages + replies + tool_messages, tools=[])
print(result["replies"][0].text)
```

## Pipeline

Connect `ChatPromptBuilder.prompt` to the generator's `messages` input.

```python
from haystack import Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.dataclasses import ChatMessage
from haystack_integrations.components.generators.atmorouter import AtmoRouterChatGenerator

pipeline = Pipeline()
pipeline.add_component(
    "prompt",
    ChatPromptBuilder(
        template=[ChatMessage.from_user("Give me one travel tip for {{ city }}.")],
        required_variables=["city"],
    ),
)
pipeline.add_component(
    "chat", AtmoRouterChatGenerator(generation_kwargs={"max_tokens": 400})
)
pipeline.connect("prompt.prompt", "chat.messages")
result = pipeline.run({"prompt": {"city": "Bandung"}})
print(result["chat"]["replies"][0].text)
```

## Async

```python
import asyncio

from haystack.dataclasses import ChatMessage
from haystack_integrations.components.generators.atmorouter import AtmoRouterChatGenerator


async def main() -> None:
    generator = AtmoRouterChatGenerator(generation_kwargs={"max_tokens": 400})
    result = await generator.run_async([ChatMessage.from_user("Name one prime number.")])
    print(result["replies"][0].text)


asyncio.run(main())
```

## Configuration

| Parameter | Default or usage |
| --- | --- |
| `api_key` | A Haystack `Secret` that reads `ATMOROUTER_API_KEY`. |
| `model` | `zai/glm-5.4`. Select another model by passing its ID. |
| `api_base_url` | `https://atmorouter.dev/v1`. |
| `generation_kwargs` | Chat Completions options such as `max_tokens` and `temperature`. Pass overrides to `run` or `run_async` and additional JSON request fields in `extra_body`. |
| `streaming_callback` | A callable that receives each streaming chunk. |
| `tools` | A list of Haystack tools or a `Toolset`. |
| `timeout`, `max_retries`, `http_client_kwargs` | HTTP client settings inherited from Haystack. |
| `extra_headers` | Additional HTTP headers for API requests. |

Haystack serializes environment-backed secrets as variable names. Use
`Secret.from_env_var("ATMOROUTER_API_KEY")` when saving a pipeline configuration.
See the [model IDs listed by the API](https://atmorouter.dev/v1/models).

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

The default suite runs offline. With `ATMOROUTER_API_KEY` set, select the live
suite using `python -m pytest -q -m live`. Set `ATMOROUTER_TEST_MODEL` to override
the live test model.
