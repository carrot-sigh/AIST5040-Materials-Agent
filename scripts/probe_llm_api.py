"""Make exactly one request to check strict enum and nullable JSON schema support."""
import argparse
import json
import os
from time import perf_counter

from openai import APIStatusError

from materials_agent.search.openai_compatible_v3 import (
    CompatibleClient, InvalidTransportPayload, MIXROUTE_BASE_URL, OpenAICompatibleConfig, decode_json,
)


def probe_request(model, wire_api="chat_completions", evidence_ids=("E1", "E2", "E3")):
    tokens = list(evidence_ids)
    if len(tokens) < 2 or len(set(tokens)) != len(tokens):
        raise ValueError("the probe needs at least two distinct evidence IDs")
    action = {
        "type": "object",
        "properties": {
            "evidence_id": {"type": "string", "enum": tokens},
            "transfer": {"type": ["string", "null"], "enum": [*tokens, None]},
        },
        "required": ["evidence_id", "transfer"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {"first": action, "second": action},
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    expected = {
        "first": {"evidence_id": tokens[0], "transfer": None},
        "second": {"evidence_id": tokens[1], "transfer": tokens[0]},
    }
    instruction = "Return this exact JSON object as your entire answer: " + json.dumps(expected)
    spec = {"name": "diagnostic_short_id_probe", "strict": True, "schema": schema}
    if wire_api == "responses":
        return {"model": model, "input": instruction, "text": {"format": {"type": "json_schema", **spec}}}, expected
    return {
        "model": model,
        "messages": [{"role": "user", "content": instruction}],
        "response_format": {"type": "json_schema", "json_schema": spec},
    }, expected


def run_probe(client, wire_api):
    config = client.config
    start = perf_counter()
    params, expected = probe_request(config.model, wire_api)
    meta = {"requested_model": config.redact(config.model), "response_model": None, "http_status": None}
    try:
        response, metadata = client.send(params, wire_api=wire_api)
        meta.update(metadata)
        if wire_api == "responses":
            text = response.output_text
        else:
            text = response.choices[0].message.content if response.choices else None
        if not text or not text.strip():
            reason = "empty response"
        else:
            try:
                reason = None if decode_json(text) == expected else "strict enum, null, or property values differed"
            except (TypeError, ValueError):
                reason = "output is not strict JSON"
    except APIStatusError as exc:
        meta["http_status"] = exc.status_code
        reason = "request or schema rejected (HTTP 400)" if exc.status_code == 400 else f"HTTP {exc.status_code}"
    except InvalidTransportPayload as exc:
        meta.update(http_status=exc.http_status, latency_seconds=exc.latency_seconds)
        reason = str(exc)
    except Exception as exc:
        reason = type(exc).__name__
    meta.setdefault("latency_seconds", perf_counter() - start)
    return {**meta, "strict_json_schema_enum_null_honored_verbatim": reason is None,
            "result": "PASS" if reason is None else "FAIL", "diagnostic": reason}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=MIXROUTE_BASE_URL)
    parser.add_argument("--model", default=os.getenv("MIXROUTE_MODEL"), required=not os.getenv("MIXROUTE_MODEL"))
    parser.add_argument("--api-key-env", default="MIXROUTE_API_KEY")
    parser.add_argument("--api-key-fallback-env")
    parser.add_argument("--proxy-url")
    parser.add_argument("--wire-api", choices=("chat_completions", "responses"), default="chat_completions")
    args = parser.parse_args()
    try:
        config = OpenAICompatibleConfig(args.base_url, args.model, args.api_key_env,
                                        args.api_key_fallback_env, args.proxy_url)
        config.key()
    except ValueError as exc:
        parser.error(str(exc))
    result = run_probe(CompatibleClient(config), args.wire_api)
    print(json.dumps(result, indent=2))
    return int(result["result"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
