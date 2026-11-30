"""Durable, single-dispatch transport boundary; never performs retries."""
import json
from types import SimpleNamespace

import httpx
from openai import APIConnectionError, APIStatusError

from .correction_v2 import LocalFailure
from .journal import Journal, digest, save


class DurableDispatch:
    def __init__(self, raw, path, config, cap, call_cap):
        self.raw, self.path, self.config, self.cap, self.call_cap = raw, path, config, cap, call_cap
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **params):
        pc = self.config
        if (params["model"], params["temperature"], params["max_output_tokens"]) != (
                pc.model, pc.temperature, pc.max_output_tokens):
            raise ValueError("pinned request parameters changed")
        body = len(json.dumps(params, ensure_ascii=False, allow_nan=False).encode())
        if body > 200000:
            raise ValueError("request resource limit exceeded")
        with Journal(self.path.parent / "api_lock").lock():
            data = (json.loads(self.path.read_text()) if self.path.exists()
                    else {"requests": [], "actual_invoice_usd": None})
            rows = data["requests"]
            if any(r["state"] == "dispatch_pending_or_indeterminate" for r in rows):
                raise LocalFailure("api_uncertain_dispatch")
            reserve = ((body + 8192) * .4 + pc.max_output_tokens * 1.6) / 1e6
            committed = sum(r["reserved_usd"] if r["estimated_usd"] is None else r["estimated_usd"]
                            for r in rows)
            if len(rows) >= self.call_cap or committed + reserve > self.cap:
                raise ValueError("API resource limit exceeded; no dispatch")
            path = self.path.parent / "requests" / f"{len(rows)+1:03}.json"
            save(path, params)
            row = dict(request_sha256=digest(params), state="dispatch_pending_or_indeterminate",
                       reserved_usd=reserve, estimated_usd=None)
            rows.append(row)
            save(self.path, data)
            try:
                response = self.raw.responses.create(**params)
            except APIConnectionError as exc:  # includes APITimeoutError
                row["transport_error"] = type(exc).__name__
                save(self.path, data)
                if isinstance(exc.__cause__, (httpx.ConnectError, httpx.ConnectTimeout,
                                             httpx.ProxyError, httpx.PoolTimeout)):
                    raise RuntimeError("shared API connectivity failure") from None
                raise LocalFailure("api_uncertain_dispatch") from None
            except APIStatusError as exc:
                row["http_status"] = status = exc.status_code
                if 400 <= status < 500 and status != 408:
                    row["state"] = "http_rejected_no_retry"
                save(self.path, data)
                if status in (401, 403, 404, 502, 503):
                    raise RuntimeError("shared API infrastructure/configuration failure") from None
                if status == 429:
                    raise LocalFailure("api_rate_limited") from None
                raise LocalFailure("api_http_rejected" if row["state"] == "http_rejected_no_retry"
                                   else "api_uncertain_dispatch") from None
            save(path.with_suffix(".response.json"), response.model_dump(mode="json"))
            state = ("response_received" if response.status in ("completed", "failed", "incomplete", "cancelled")
                     else "dispatch_pending_or_indeterminate")
            row.update(state=state, response_id=response.id, model=response.model,
                       response_status=response.status)
            usage = response.usage
            if usage is not None:
                cached = getattr(usage.input_tokens_details, "cached_tokens", 0) or 0
                row.update(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                           cached_input_tokens=cached)
                row["estimated_usd"] = ((usage.input_tokens - cached) * .4 + cached * .1 + usage.output_tokens * 1.6) / 1e6
            save(self.path, data)
            if response.model != pc.model:
                raise ValueError("response snapshot drift")
            if row["estimated_usd"] is not None and committed + row["estimated_usd"] > self.cap:
                raise ValueError("API resource limit exceeded after dispatch")
            return response
