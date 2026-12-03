"""Map native scoped permissions to ReAct requests at the same admission boundary."""
from contextlib import contextmanager
from time import monotonic

from .protocol import TOOL_LIMIT, TOKEN_LIMIT, WALL_SECONDS, TOOL_WALL_SECONDS

class StopEpisode(BaseException):
    """A host stop must escape DSPy's tool-error and adapter-fallback handlers."""


class Budget:
    def __init__(self, log, *, clock=monotonic, deadline=None, tool_marker=None):
        self.log, self.clock = log, clock
        self.deadline = clock() + WALL_SECONDS if deadline is None else deadline
        self.tool_marker = tool_marker
        self.tool_requests = self.tool_permissions = self.model_calls = 0
        self.tool_dispatches = self.successful_tool_receipts = 0
        self.input_tokens = self.output_tokens = self.total_tokens = 0
        self.usage_known = True

    def stop(self, reason):
        self.log.write("host_stop", reason=reason)
        raise StopEpisode(reason)

    def time_check(self):
        if self.clock() >= self.deadline:
            self.stop("wall_timeout")

    def admit(self, name):
        self.time_check()
        self.tool_requests += 1
        allowed = self.tool_permissions < TOOL_LIMIT
        self.log.write("tool_permission", tool=name, request=self.tool_requests,
                       allowed=allowed)
        if not allowed:
            self.stop("tool_budget_exhausted")
        self.tool_permissions += 1

    @contextmanager
    def tool_window(self):
        self.time_check()
        deadline = self.clock() + TOOL_WALL_SECONDS
        if self.tool_marker is not None:
            transient = self.tool_marker.with_suffix(".tmp")
            transient.write_text(str(deadline))
            transient.replace(self.tool_marker)
        try:
            yield
        finally:
            if self.tool_marker is not None:
                self.tool_marker.unlink(missing_ok=True)
            if self.clock() >= deadline:
                self.stop("tool_timeout")

    def model_request(self):
        self.time_check()
        self.model_calls += 1
        return self.log.write("model_request", call=self.model_calls)

    def model_receipt(self, request, entry):
        usage = entry.get("usage") or {}
        parts = [usage.get(k) for k in ("input_tokens", "output_tokens", "total_tokens")]
        known = all(type(x) is int and x >= 0 for x in parts) and parts[2] == sum(parts[:2])
        if known:
            self.input_tokens += parts[0]
            self.output_tokens += parts[1]
            self.total_tokens += parts[2]
        else:
            self.usage_known = False
        response = entry.get("response")
        self.log.write("model_receipt", request=request,
                       provider_model=entry.get("response_model"),
                       provider_response_id=getattr(response,"id",None),
                       usage=dict(zip(("input_tokens","output_tokens","total_tokens"),parts)),
                       cumulative=self.counts())
        if not known:
            self.stop("provider_usage_missing_or_inconsistent")
        if self.total_tokens >= TOKEN_LIMIT:
            self.stop("cumulative_token_stop")
        self.time_check()

    def counts(self):
        return dict(tool_requests=self.tool_requests, tool_permissions=self.tool_permissions,
                    tool_dispatches=self.tool_dispatches,
                    successful_tool_receipts=self.successful_tool_receipts,
                    model_calls=self.model_calls, input_tokens=self.input_tokens,
                    output_tokens=self.output_tokens, total_tokens=self.total_tokens,
                    all_model_usage_known=self.usage_known)


def metered_model(upstream, budget, expected_provider):
    import dspy
    from openai import APIConnectionError, APITimeoutError, AuthenticationError, PermissionDeniedError

    class Metered(dspy.BaseLM):
        def __init__(self):
            super().__init__(upstream.model, model_type=upstream.model_type, cache=False)
            self.kwargs = dict(upstream.kwargs)

        def __call__(self, *args, **kwargs):
            request = budget.model_request()
            old = upstream.history[-1] if upstream.history else None
            try:
                value = upstream(*args, **kwargs)
            except (AuthenticationError, PermissionDeniedError, APITimeoutError, APIConnectionError) as exc:
                budget.usage_known = False
                budget.log.write("model_error",request=request,error_type=type(exc).__name__)
                if isinstance(exc, APITimeoutError):
                    budget.stop("model_request_timeout")
                if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
                    budget.stop("model_access_denied")
                budget.stop("model_connection_failed")
            except Exception as exc:
                budget.usage_known = False
                budget.log.write("model_error",request=request,error_type=type(exc).__name__)
                budget.stop("model_request_failed")
            entry = upstream.history[-1] if upstream.history else None
            entry = entry if entry is not old and entry is not None else {}
            budget.model_receipt(request,entry)
            if entry.get("response_model") != expected_provider:
                budget.stop("provider_model_identity_changed")
            return value

    return Metered()
