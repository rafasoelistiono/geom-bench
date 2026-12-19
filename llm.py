"""A single HTTP request for a complete JSON plan."""

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests


@dataclass(frozen=True)
class Provider:
    base_url: str
    route: str
    request: Callable[[str, str, str, str], tuple[dict[str, str], dict[str, Any]]]
    extract: Callable[[dict[str, Any]], Any]


def _openai_request(key, model, system, user):
    headers = {"Authorization": f"Bearer {key}"}
    body = {"model": model, "messages": [
        {"role": "system", "content": system}, {"role": "user", "content": user},
    ]}
    return headers, body


def _anthropic_request(key, model, system, user):
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    body = {"model": model, "system": system, "max_tokens": 4096,
            "messages": [{"role": "user", "content": user}]}
    return headers, body


def _openai_text(payload):
    return payload["choices"][0]["message"]["content"]


def _anthropic_text(payload):
    return "\n".join(block["text"] for block in payload["content"] if block["type"] == "text")


PROVIDERS = {
    "openai": Provider("https://api.openai.com/v1", "chat/completions", _openai_request, _openai_text),
    "anthropic": Provider("https://api.anthropic.com/v1", "messages", _anthropic_request, _anthropic_text),
}


class LLM:
    def __init__(self, post: Callable[..., requests.Response] | None = None):
        self.provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
        provider = PROVIDERS.get(self.provider)
        if provider is None:
            raise ValueError("Set LLM_PROVIDER to openai or anthropic in .env.")
        self._protocol = provider
        self._post = requests.post if post is None else post
        self.key = os.getenv("LLM_API_KEY", "").strip()
        self.model = os.getenv("LLM_MODEL", "").strip()
        if not self.key or not self.model:
            raise ValueError("Set LLM_API_KEY and LLM_MODEL in .env.")
        self.base_url = (os.getenv("LLM_BASE_URL", "").strip() or provider.base_url).rstrip("/")

    def __call__(self, system: str, user: str) -> str:
        protocol = self._protocol
        headers, body = protocol.request(self.key, self.model, system, user)
        try:
            response = self._post(f"{self.base_url}/{protocol.route}", headers=headers, json=body,
                                  allow_redirects=False, timeout=90)
        except requests.RequestException as exc:
            raise ValueError(f"LLM request failed ({type(exc).__name__}).") from None
        if not response.ok or response.is_redirect:
            raise ValueError(f"LLM returned HTTP {response.status_code}. Check .env.")
        try:
            reply = protocol.extract(response.json())
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ValueError("LLM returned an unexpected response format.") from exc
        if not isinstance(reply, str) or not reply.strip():
            raise ValueError("LLM returned an empty plan.")
        return reply
