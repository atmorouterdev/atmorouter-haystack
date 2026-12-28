"""AtmoRouter Chat Completions component."""

from copy import deepcopy
from inspect import signature
from typing import Any, Self, cast

from haystack import component
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import StreamingCallbackT
from haystack.tools import ToolsType
from haystack.utils.auth import Secret

_DEFAULT_API_BASE_URL = "https://atmorouter.dev/v1"


@component
class AtmoRouterChatGenerator(OpenAIChatGenerator):
    """Generate Haystack chat messages through the AtmoRouter API."""

    def __init__(
        self,
        *,
        api_key: Secret = Secret.from_env_var("ATMOROUTER_API_KEY"),
        model: str = "zai/glm-5.4",
        streaming_callback: StreamingCallbackT | None = None,
        api_base_url: str | None = _DEFAULT_API_BASE_URL,
        generation_kwargs: dict[str, Any] | None = None,
        tools: ToolsType | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        http_client_kwargs: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        """
        Configure an AtmoRouter chat generator.

        :param api_key: A Haystack secret containing the AtmoRouter API key.
        :param model: The AtmoRouter model ID to request.
        :param streaming_callback: A callable that receives each streaming chunk.
        :param api_base_url: The base URL for Chat Completions requests.
        :param generation_kwargs: Default Chat Completions request options.
        :param tools: Haystack tools to make available for tool calling.
        :param timeout: The request timeout in seconds.
        :param max_retries: The maximum number of retries for a request.
        :param http_client_kwargs: Keyword arguments for the HTTPX clients.
        :param extra_headers: Additional HTTP headers to include on requests.
        """
        if not api_key.resolve_value():
            raise ValueError("Set ATMOROUTER_API_KEY or supply a non-empty api_key secret.")

        # Haystack's component decorator recreates the class, so use explicit super().
        super(AtmoRouterChatGenerator, self).__init__(
            api_key=api_key,
            model=model,
            streaming_callback=streaming_callback,
            api_base_url=api_base_url or _DEFAULT_API_BASE_URL,
            generation_kwargs=generation_kwargs,
            tools=tools,
            timeout=timeout,
            max_retries=max_retries,
            http_client_kwargs=http_client_kwargs,
        )
        self.extra_headers = None if extra_headers is None else dict(extra_headers)

    def _client_kwargs(self) -> dict[str, Any]:
        kwargs = super(AtmoRouterChatGenerator, self)._client_kwargs()
        # Clients are built on demand, so the secret may have changed since construction.
        if not kwargs["api_key"]:
            raise ValueError("Set ATMOROUTER_API_KEY or supply a non-empty api_key secret.")
        return kwargs

    def _adapt_generation_kwargs(self, generation_kwargs: dict[str, Any]) -> dict[str, Any]:
        if not self.extra_headers:
            return generation_kwargs
        headers = {**self.extra_headers, **(generation_kwargs.get("extra_headers") or {})}
        return {**generation_kwargs, "extra_headers": headers}

    def to_dict(self) -> dict[str, Any]:
        """Serialize the generator using Haystack's component format."""
        serialized = super(AtmoRouterChatGenerator, self).to_dict()
        accepted_parameters = signature(self.__init__).parameters
        parameters = {
            name: value
            for name, value in serialized["init_parameters"].items()
            if name in accepted_parameters
        }
        parameters["extra_headers"] = self.extra_headers
        return {**serialized, "init_parameters": parameters}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Recreate the generator from a serialized component configuration."""
        # Haystack deserializes tools and callbacks in place.
        parameters = dict(data["init_parameters"])
        if "tools" in parameters:
            parameters["tools"] = deepcopy(parameters["tools"])
        serialized = {**data, "init_parameters": parameters}
        return cast(Self, super(AtmoRouterChatGenerator, cls).from_dict(serialized))
