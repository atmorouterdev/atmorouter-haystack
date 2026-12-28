"""Print each chunk as it arrives."""

from haystack.components.generators.utils import print_streaming_chunk
from haystack.dataclasses import ChatMessage
from haystack_integrations.components.generators.atmorouter import AtmoRouterChatGenerator


def main() -> None:
    generator = AtmoRouterChatGenerator(generation_kwargs={"max_tokens": 400})
    generator.run(
        [ChatMessage.from_user("Count from one to five.")],
        streaming_callback=print_streaming_chunk,
    )
    print()


if __name__ == "__main__":
    main()
