"""V2.5-only transport: budget every attempt and replay durable round responses."""
import asyncio
import json
import os
from random import uniform
from time import sleep
from types import SimpleNamespace

import httpx
from openai import APIConnectionError, APIResponseValidationError, APIStatusError, AsyncOpenAI
from openai.types.responses import Response

from .correction_v2 import LocalFailure, _pairs
from .journal import Journal, digest, save


def timed_sender(pc, spec):
    """HTTP inactivity timeouts plus an independent total wall-clock deadline."""
    timeout = httpx.Timeout(spec["request_timeout_seconds"], connect=spec["connect_timeout_seconds"])

    async def send(params):
        async with httpx.AsyncClient(http2=spec["http2"], proxy=pc.proxy_url, trust_env=False) as http:
            async with AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"], http_client=http, max_retries=0,
                                   timeout=timeout) as client:
                return await asyncio.wait_for(client.responses.create(**params), timeout=timeout.read)

    return lambda **params: asyncio.run(send(params))


def validate_transport(response, model):
    if response.model != model:
        return "response_model_mismatch"
    if response.status != "completed":
        return "response_not_completed"
    try:
        json.loads(response.output_text, object_pairs_hook=_pairs)
    except (ValueError, TypeError):
        return "response_invalid_json"
    return None


class ResilientDispatch:
    """One directory per trajectory; cache keys add round and correction index.

    A caught ambiguous transport failure may be charged more than once upstream.
    A process crash with only a dispatch intent is not retried automatically.
    """
    def __init__(self, send, folder, config, cap, call_cap=20, max_retries=5, pause=sleep,
                 decode=Response.model_validate):
        if not 0 <= max_retries <= 5:
            raise ValueError("invalid transport retry ceiling")
        self.send, self.folder, self.config = send, folder, config
        self.cap, self.call_cap, self.max_retries = cap, call_cap, max_retries
        self.pause, self.decode = pause, decode
        self.path = folder / "api_ledger.json"

    def for_round(self, round_key):
        index = 0

        def create(**params):
            nonlocal index
            index += 1
            return self._create(round_key, index, params)

        return SimpleNamespace(responses=SimpleNamespace(create=create))

    def _create(self, round_key, index, params):
        pc = self.config
        if (params["model"], params["temperature"], params["max_output_tokens"]) != (
                pc.model, pc.temperature, pc.max_output_tokens):
            raise ValueError("pinned request parameters changed")
        body = len(json.dumps(params, ensure_ascii=False, allow_nan=False).encode())
        if body > 200000:
            raise ValueError("request resource limit exceeded")
        fingerprint = digest(params)
        with Journal(self.folder / "api_lock").lock():
            data = json.loads(self.path.read_text()) if self.path.exists() else {
                "requests": [], "actual_invoice_usd": None,
            }
            rows = data["requests"]

            def checkpoint(row, response):
                row.update(state="response_received", response_id=response.id, model=response.model,
                           response_status=response.status, failure=validate_transport(response, pc.model))
                usage = response.usage
                if usage is not None:
                    cached = getattr(usage.input_tokens_details, "cached_tokens", 0) or 0
                    row.update(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                               cached_input_tokens=cached,
                               estimated_usd=((usage.input_tokens - cached) * .4 + cached * .1
                                              + usage.output_tokens * 1.6) / 1e6)
                save(self.path, data)
                return row["failure"]

            attempts = []
            for number, row in enumerate(rows, 1):
                if "round_key" not in row:
                    raise LocalFailure("legacy_dispatch_not_resumable")
                path = self.folder / "requests" / f"{number:03}.response.json"
                if row["state"] == "dispatch_pending_or_indeterminate" and not path.exists():
                    raise LocalFailure("api_uncertain_dispatch")
                if (row["round_key"], row["correction_index"]) != (round_key, index):
                    continue
                if row["request_sha256"] != fingerprint:
                    raise ValueError("cached round request changed")
                attempts.append(row)
                if path.exists():
                    artifact = json.loads(path.read_text())
                    if artifact["request_sha256"] != fingerprint or artifact["sha256"] != digest(artifact["response"]):
                        raise ValueError("corrupt cached API response")
                    response = self.decode(artifact["response"])
                    failure = row.get("failure") if row["state"] == "response_received" else checkpoint(row, response)
                    if failure is None:
                        return response
                    if failure == "response_model_mismatch":
                        raise LocalFailure(failure)
                elif row["state"] == "http_rejected_no_retry":
                    raise LocalFailure("api_http_rejected")

            reserve = ((body + 8192) * .4 + pc.max_output_tokens * 1.6) / 1e6
            for attempt in range(len(attempts), self.max_retries + 1):
                committed = sum(r["reserved_usd"] if r["estimated_usd"] is None else r["estimated_usd"] for r in rows)
                if len(rows) >= self.call_cap or committed + reserve > self.cap:
                    raise LocalFailure("api_attempt_budget_exhausted")
                if attempt:
                    self.pause(uniform(.5, 1.5) * min(8., .5 * 2**(attempt - 1)))
                path = self.folder / "requests" / f"{len(rows) + 1:03}.json"
                save(path, params)
                row = dict(round_key=round_key, correction_index=index, transport_attempt=attempt + 1,
                           request_sha256=fingerprint, state="dispatch_pending_or_indeterminate",
                           reserved_usd=reserve, estimated_usd=None)
                rows.append(row)
                save(self.path, data)
                try:
                    response = self.send(**params)
                except APIStatusError as exc:
                    status = row["http_status"] = exc.status_code
                    retry = status in (408, 429) or 500 <= status < 600
                    row["state"] = "transient_failure" if retry else "http_rejected_no_retry"
                    if not retry:
                        row["estimated_usd"] = 0.
                    save(self.path, data)
                    if not retry:
                        raise LocalFailure("api_http_rejected") from exc
                except (APIConnectionError, APIResponseValidationError, httpx.TransportError,
                        TimeoutError, asyncio.TimeoutError, json.JSONDecodeError) as exc:
                    row.update(state="transient_failure", transport_error=type(exc).__name__)
                    save(self.path, data)
                else:
                    raw = response.model_dump(mode="json")
                    save(path.with_suffix(".response.json"),
                         {"request_sha256": fingerprint, "sha256": digest(raw), "response": raw})
                    failure = checkpoint(row, response)
                    if failure is None:
                        return response
                    if failure == "response_model_mismatch":
                        raise LocalFailure(failure)
            raise LocalFailure("api_retry_exhausted")


class DecisionReplayJournal(Journal):
    """Only decisions can re-enter their already-durable API cache on resume."""
    def run(self, key, inputs, operation):
        directory = self.root / "operations" / digest(key)
        intent, result = directory / "intent.json", directory / "result.json"
        if key.startswith("decision:") and intent.exists() and not result.exists():
            record = json.loads(intent.read_text())
            if record["key"] != key or record["input_hash"] != digest(inputs):
                raise ValueError("operation identity/configuration changed")
            value = operation()
            save(result, {"value": value, "sha256": digest(value)})
            return value
        return super().run(key, inputs, operation)
