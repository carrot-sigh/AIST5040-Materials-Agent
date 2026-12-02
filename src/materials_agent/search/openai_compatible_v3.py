"""Opt-in OpenAI-compatible transport for V3 experiments."""
import asyncio
from dataclasses import dataclass
import json
import os
import re
from time import perf_counter
from urllib.parse import urlsplit

import httpx
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion
from openai.types.responses import Response


MIXROUTE_BASE_URL = "https://api.mixroute.ai/v1"
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    base_url: str
    model: str
    api_key_env: str
    api_key_fallback_env: str | None = None
    proxy_url: str | None = None
    connect_timeout_seconds: float = 10
    read_timeout_seconds: float = 60
    total_timeout_seconds: float = 90
    http2: bool = False

    def __post_init__(self):
        url = urlsplit(self.base_url)
        if (url.scheme != "https" or not url.hostname or url.username is not None
                or url.password is not None or url.query or url.fragment):
            raise ValueError("base_url must be an HTTPS URL without credentials, query or fragment")
        if not self.model.strip():
            raise ValueError("a model is required")
        if any(not _ENV_NAME.fullmatch(name) for name in self.key_names):
            raise ValueError("invalid API key environment variable name")
        if min(self.connect_timeout_seconds, self.read_timeout_seconds, self.total_timeout_seconds) <= 0:
            raise ValueError("API timeouts must be positive")
        if self.proxy_url:
            proxy = urlsplit(self.proxy_url)
            if proxy.username is not None or proxy.password is not None or proxy.query or proxy.fragment:
                raise ValueError("proxy_url must not contain credentials, query or fragment")

    @property
    def key_names(self):
        return tuple(name for name in (self.api_key_env, self.api_key_fallback_env) if name is not None)

    def key(self):
        for name in self.key_names:
            if value := os.environ.get(name, "").strip():
                return value
        raise ValueError("Missing API key environment variable: " + " or ".join(self.key_names))

    def redact(self, value):
        secrets = tuple(os.environ.get(name, "").strip() for name in self.key_names)
        return redact(value, tuple(secret for secret in secrets if secret))


def redact(value, secrets):
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[REDACTED]")
        return value
    if isinstance(value, dict):
        return {redact(key, secrets): redact(item, secrets) for key, item in value.items()
                if str(key).lower() not in {"authorization", "proxy-authorization", "x-api-key", "api_key"}}
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    return value


def parse_responses_payload(payload):
    """Ignore an incomplete request-format echo without changing generated content."""
    text = payload.get("text") if isinstance(payload, dict) else None
    fmt = text.get("format") if isinstance(text, dict) else None
    if isinstance(fmt, dict) and fmt.get("type") == "json_schema" and "schema" not in fmt:
        payload = {key: value for key, value in payload.items() if key != "text"}
    return Response.model_validate(payload)


class InvalidTransportPayload(RuntimeError):
    def __init__(self, http_status, latency_seconds):
        super().__init__("provider returned an invalid response envelope")
        self.http_status = http_status
        self.latency_seconds = latency_seconds


class CompatibleClient:
    def __init__(self, config, *, transport=None):
        self.config = config
        self.transport = transport

    def send(self, params, *, wire_api="responses"):
        return asyncio.run(self._send(params, wire_api))

    async def _send(self, params, wire_api):
        config = self.config
        key = config.key()
        if config.model == "gpt-6-sol" and wire_api == "responses":
            params = {name: value for name, value in params.items() if name != "temperature"}
        timeout = httpx.Timeout(config.read_timeout_seconds, connect=config.connect_timeout_seconds)
        start = perf_counter()
        async with httpx.AsyncClient(
            timeout=timeout, proxy=config.proxy_url if self.transport is None else None,
            http2=config.http2, trust_env=False, transport=self.transport,
        ) as http:
            async with AsyncOpenAI(
                api_key=key, base_url=config.base_url, http_client=http, timeout=timeout, max_retries=0,
            ) as client:
                if wire_api == "responses":
                    send, envelope = client.responses.with_raw_response.create, Response
                elif wire_api == "chat_completions":
                    send, envelope = client.chat.completions.with_raw_response.create, ChatCompletion
                else:
                    raise ValueError("unsupported OpenAI-compatible wire API")
                raw = await asyncio.wait_for(send(**params), timeout=config.total_timeout_seconds)
                elapsed = perf_counter() - start
                try:
                    payload = raw.http_response.json()
                    response = parse_responses_payload(payload) if envelope is Response else envelope.model_validate(payload)
                except (TypeError, ValueError, AttributeError):
                    raise InvalidTransportPayload(raw.status_code, elapsed) from None
                return response, {
                    "http_status": raw.status_code,
                    "latency_seconds": elapsed,
                    "requested_model": config.redact(config.model),
                    "response_model": config.redact(response.model),
                }


def decode_json(text):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    def invalid_constant(value):
        raise ValueError("non-finite JSON number")

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid_constant)
