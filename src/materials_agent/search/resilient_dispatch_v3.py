"""V3 request ledger, transport retry policy, and durable response replay."""
import json
from random import uniform
from time import perf_counter, sleep
from types import SimpleNamespace

import httpx
from openai import APIConnectionError, APIResponseValidationError, APIStatusError

from .correction_v2 import LocalFailure
from .journal import Journal, digest, save
from .openai_compatible_v3 import InvalidTransportPayload, decode_json, parse_responses_payload


class V3Dispatch:
    def __init__(self, client, folder, *, snapshot, cap, call_cap=30, max_retries=5, pause=sleep):
        if not 0 <= max_retries <= 5 or cap <= 0 or call_cap <= 0:
            raise ValueError("invalid API attempt budget")
        self.client, self.folder, self.snapshot = client, folder, snapshot
        self.cap, self.call_cap, self.max_retries, self.pause = cap, call_cap, max_retries, pause
        self.path = folder / "api_ledger.json"

    def for_round(self, round_key):
        correction = 0

        def create(**params):
            nonlocal correction
            correction += 1
            return self._create(round_key, correction, params)

        return SimpleNamespace(responses=SimpleNamespace(create=create))

    def _create(self, round_key, correction, params):
        config = self.client.config
        if params["model"] != config.model or not isinstance(params.get("max_output_tokens"), int):
            raise ValueError("request parameters differ from the V3 API plan")
        if config.redact(params) != params:
            raise LocalFailure("api_secret_in_request")
        size = len(json.dumps(params, allow_nan=False).encode())
        if size > 200000:
            raise ValueError("request resource limit exceeded")
        fingerprint = digest(params)
        with Journal(self.folder / "api_lock").lock():
            ledger = json.loads(self.path.read_text()) if self.path.exists() else {
                "requests": [], "actual_invoice_usd": None, "price_basis": "reference estimate, not provider billing",
            }
            rows = ledger["requests"]
            attempts = 0
            for index, row in enumerate(rows, 1):
                path = self.folder / "requests" / f"{index:03}.response.json"
                if row["state"] == "dispatch_pending_or_indeterminate" and not path.exists():
                    raise LocalFailure("api_uncertain_dispatch")
                if (row["round_key"], row["correction_index"]) != (round_key, correction):
                    continue
                if row["request_sha256"] != fingerprint:
                    raise ValueError("cached request changed")
                attempts += 1
                if path.exists():
                    response, metadata = self._restore(path, fingerprint)
                    row.update(metadata)
                    response = self._complete(row, response, ledger)
                    if response is not None:
                        return response
                elif row["state"] == "http_rejected_no_retry":
                    raise LocalFailure("api_http_rejected")
            reserve = ((size + 8192) * .4 + params["max_output_tokens"] * 1.6) / 1e6
            for retry in range(attempts, self.max_retries + 1):
                committed = sum(row["reserved_usd"] if row["estimated_usd"] is None
                                else row["estimated_usd"] for row in rows)
                if len(rows) >= self.call_cap or committed + reserve > self.cap:
                    raise LocalFailure("api_attempt_budget_exhausted")
                if retry:
                    self.pause(uniform(.5, 1.5) * min(8., .5 * 2**(retry - 1)))
                path = self.folder / "requests" / f"{len(rows) + 1:03}.response.json"
                row = dict(round_key=round_key, correction_index=correction, retries=retry,
                           transport_attempt=retry + 1, request_sha256=fingerprint,
                           requested_model=config.redact(config.model), state="dispatch_pending_or_indeterminate",
                           reserved_usd=reserve, estimated_usd=None, http_status=None)
                rows.append(row)
                save(self.path, ledger)
                started = perf_counter()
                try:
                    response, metadata = self.client.send(params)
                except APIStatusError as exc:
                    status = row["http_status"] = exc.status_code
                    retryable = status in (408, 429) or 500 <= status < 600
                    row.update(state="transient_failure" if retryable else "http_rejected_no_retry",
                               latency_seconds=perf_counter() - started)
                    if not retryable:
                        row["estimated_usd"] = 0.
                    save(self.path, ledger)
                    if not retryable:
                        raise LocalFailure("api_http_rejected") from None
                except InvalidTransportPayload as exc:
                    row.update(state="transient_failure", transport_error=type(exc).__name__,
                               http_status=exc.http_status, latency_seconds=exc.latency_seconds)
                    save(self.path, ledger)
                except (APIConnectionError, APIResponseValidationError, httpx.TransportError,
                        TimeoutError, json.JSONDecodeError) as exc:
                    row.update(state="transient_failure", transport_error=type(exc).__name__,
                               latency_seconds=perf_counter() - started)
                    save(self.path, ledger)
                else:
                    metadata = config.redact(metadata)
                    row.update(metadata)
                    safe = config.redact(response.model_dump(mode="json", by_alias=True))
                    receipt = {"metadata": metadata, "response": safe}
                    save(path, {"request_sha256": fingerprint, "sha256": digest(receipt), **receipt})
                    response = self._complete(row, parse_responses_payload(safe), ledger)
                    if response is not None:
                        return response
            raise LocalFailure("api_retry_exhausted")

    def _restore(self, path, fingerprint):
        artifact = json.loads(path.read_text())
        receipt = {key: artifact[key] for key in ("metadata", "response")}
        if artifact["request_sha256"] != fingerprint or artifact["sha256"] != digest(receipt):
            raise ValueError("corrupt cached API response")
        return parse_responses_payload(receipt["response"]), receipt["metadata"]

    def _complete(self, row, response, ledger):
        failure = None
        if row.get("http_status") != 200:
            failure = "response_unexpected_http_status"
        elif response.status != "completed":
            failure = "response_not_completed"
        else:
            try:
                decode_json(response.output_text)
            except (TypeError, ValueError):
                failure = "response_invalid_json"
        row.update(state="response_received", response_id=response.id, model=response.model,
                   response_status=response.status, failure=failure)
        if response.usage is not None:
            usage = response.usage
            cached = getattr(usage.input_tokens_details, "cached_tokens", 0) or 0
            row.update(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, cached_input_tokens=cached,
                       estimated_usd=((usage.input_tokens - cached) * .4 + cached * .1
                                      + usage.output_tokens * 1.6) / 1e6)
        save(self.path, ledger)
        if failure is None:
            self.snapshot(response.model)
            return response
        return None
