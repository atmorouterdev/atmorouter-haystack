import os

import pytest

# Haystack reads this setting when its telemetry module is imported.
os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "false"


@pytest.fixture(autouse=True)
def clear_api_keys(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live") is None:
        monkeypatch.delenv("ATMOROUTER_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
