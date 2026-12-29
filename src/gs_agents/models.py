"""Model backends.

Every backend implements one method, ``complete(messages) -> str``, so the
agent loop does not depend on a specific provider. Two backends ship here:

* ``OpenAICompatibleModel`` calls any ``/chat/completions`` endpoint
  (OpenAI, or a local server that speaks the same protocol).
* ``ScriptedModel`` replays a fixed list of replies. It is deterministic and
  needs no network or API key, so examples and tests run offline.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol, Sequence


class ModelError(RuntimeError):
    """Raised when a backend cannot produce a reply."""


class Model(Protocol):
    """Minimal interface every backend must implement."""

    name: str

    def complete(self, messages: Sequence[dict[str, str]]) -> str:
        """Return the assistant reply for a list of chat messages."""
        ...


class ScriptedModel:
    """Deterministic offline model that returns prepared replies in order."""

    def __init__(self, replies: Sequence[str], name: str = "scripted") -> None:
        self.name = name
        self._replies = list(replies)
        self._index = 0
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: Sequence[dict[str, str]]) -> str:
        self.calls.append([dict(m) for m in messages])
        if self._index >= len(self._replies):
            raise ModelError("scripted model has no replies left")
        reply = self._replies[self._index]
        self._index += 1
        return reply


def load_dotenv(path: str | Path = ".env") -> dict[str, str]:
    """Read KEY=VALUE lines from a .env file into os.environ.

    Existing environment variables win over the file. Missing files are
    ignored. Returns the keys that were set from the file.
    """
    file = Path(path)
    loaded: dict[str, str] = {}
    if not file.is_file():
        return loaded
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


class OpenAICompatibleModel:
    """Chat completions client for any OpenAI-compatible HTTP endpoint."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "",
        timeout: float = 60.0,
        temperature: float = 0.0,
    ) -> None:
        if not api_key:
            raise ModelError("missing API key (set GS_AGENTS_API_KEY)")
        if not model:
            raise ModelError("missing model name (set GS_AGENTS_MODEL)")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = model
        self.timeout = timeout
        self.temperature = temperature

    @classmethod
    def from_env(cls, dotenv_path: str | Path = ".env") -> "OpenAICompatibleModel":
        """Build a client from GS_AGENTS_* variables, reading .env first."""
        load_dotenv(dotenv_path)
        return cls(
            api_key=os.environ.get("GS_AGENTS_API_KEY", ""),
            base_url=os.environ.get("GS_AGENTS_BASE_URL", "https://api.openai.com/v1"),
            model=os.environ.get("GS_AGENTS_MODEL", ""),
        )

    def complete(self, messages: Sequence[dict[str, str]]) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": list(messages),
                "temperature": self.temperature,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise ModelError(f"HTTP {exc.code} from model endpoint: {detail}") from exc
        except urllib.error.URLError as exc:
            raise ModelError(f"cannot reach model endpoint: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise ModelError("model endpoint returned invalid JSON") from exc
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelError("unexpected response shape from model endpoint") from exc
        return content or ""
