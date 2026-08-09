from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request


class OpenAICompatibleClient:
    def __init__(self, *, api_key: str, base_url: str, model: str, timeout: int = 180, max_retries: int = 3):
        if not api_key or not base_url or not model:
            raise ValueError("API key, base URL, and model are required")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def chat(self, messages: list[dict], *, temperature: float = 0.1, max_tokens: int = 4096) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"]
                if isinstance(content, list):
                    content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
                return str(content)
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt + 1 == self.max_retries:
                    break
                time.sleep(min(20, (2 ** attempt) + random.random()))
        raise RuntimeError(f"API request failed after {self.max_retries} attempts: {last_error}") from last_error
