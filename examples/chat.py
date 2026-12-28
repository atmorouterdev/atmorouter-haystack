"""Run a single chat completion with ATMOROUTER_API_KEY set."""

from haystack.dataclasses import ChatMessage
from haystack_integrations.components.generators.atmorouter import AtmoRouterChatGenerator


def main() -> None:
    generator = AtmoRouterChatGenerator(generation_kwargs={"max_tokens": 400})
    messages = [
        ChatMessage.from_system("You are a concise travel guide."),
        ChatMessage.from_user("Name three Indonesian islands."),
    ]
    result = generator.run(messages)
    print(result["replies"][0].text)


if __name__ == "__main__":
    main()
