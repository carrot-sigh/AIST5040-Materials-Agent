"""Opt-in Responses client for the private gateway used by LLM agents."""
from contextlib import contextmanager
import json
import os
from types import SimpleNamespace

import httpx
from openai import APIError, OpenAI


class _Responses:
    def __init__(self, responses):
        self._responses = responses

    def create(self, **parameters):
        parameters["store"] = False
        return self._responses.create(**parameters)


@contextmanager
def remote_responses_client():
    """Yield an agent client with optional LLM_AGENT_API_KEY Bearer auth."""
    base_url = os.environ["LLM_AGENT_BASE_URL"]
    actor_authorization = os.environ["LLM_AGENT_ACTOR_AUTHORIZATION"]
    api_key = os.environ.get("LLM_AGENT_API_KEY", "").strip()
    timeout = httpx.Timeout(30, connect=5)

    def set_gateway_auth(request):
        for header in ("Authorization", "OpenAI-Organization", "OpenAI-Project"):
            request.headers.pop(header, None)
        if api_key:
            request.headers["Authorization"] = f"Bearer {api_key}"

    with httpx.Client(
        trust_env=False,
        timeout=timeout,
        event_hooks={"request": [set_gateway_auth]},
    ) as http_client:
        with OpenAI(
            base_url=base_url,
            api_key="unused",
            default_headers={"x-openai-actor-authorization": actor_authorization},
            http_client=http_client,
            max_retries=0,
            timeout=timeout,
        ) as client:
            yield SimpleNamespace(responses=_Responses(client.responses))


def main():
    """Send a single plain-text request without starting any experiment."""
    try:
        model = os.environ["LLM_AGENT_MODEL"]
        with remote_responses_client() as client:
            response = client.responses.create(
                model=model, input="Reply with exactly OK.", max_output_tokens=64,
            )
    except KeyError as error:
        print(json.dumps({"ok": False, "missing_env": error.args[0]}))
        return 1
    except APIError as error:
        print(json.dumps({"ok": False, "error": type(error).__name__,
                          "http_status": getattr(error, "status_code", None)}))
        return 1
    ok = response.output_text.strip() == "OK"
    print(json.dumps({"ok": ok, "requested_model": model, "response_model": response.model}))
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
