"""Optional OpenAI-compatible chat client (stdlib only, no SDK dependency)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Mapping


class LLMError(RuntimeError):
    """Raised when the remote chat completion endpoint fails."""


class OpenAICompatibleLLM:
    """Minimal client for ``POST {base_url}/chat/completions``."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
    ) -> None:
        if not base_url or not model:
            raise ValueError("base_url and model are required")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "OpenAICompatibleLLM | None":
        env = os.environ if env is None else env
        base_url = env.get("DOCRAG_LLM_BASE_URL", "").strip()
        model = env.get("DOCRAG_LLM_MODEL", "").strip()
        if not base_url or not model:
            return None
        return cls(
            base_url=base_url,
            api_key=env.get("DOCRAG_LLM_API_KEY", "").strip(),
            model=model,
            timeout=float(env.get("DOCRAG_LLM_TIMEOUT", "60")),
        )

    def generate(self, *, system: str, user: str) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # pragma: no cover - network path
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise LLMError(f"LLM request failed with HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:  # pragma: no cover
            raise LLMError(f"LLM request failed: {exc}") from exc
        try:
            return str(data["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:  # pragma: no cover
            raise LLMError("unexpected chat completion response shape") from exc
