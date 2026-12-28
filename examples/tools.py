"""Execute a tool call and pass its result back to the generator."""

from haystack.dataclasses import ChatMessage
from haystack.tools import create_tool_from_function
from haystack_integrations.components.generators.atmorouter import AtmoRouterChatGenerator


def convert_km_to_miles(kilometers: float) -> float:
    """Convert a distance in kilometers to miles."""
    return round(kilometers / 1.609344, 2)


def main() -> None:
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


if __name__ == "__main__":
    main()
