"""Render a chat prompt and generate a reply in a Haystack pipeline."""

from haystack import Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.dataclasses import ChatMessage
from haystack_integrations.components.generators.atmorouter import AtmoRouterChatGenerator


def main() -> None:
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


if __name__ == "__main__":
    main()
