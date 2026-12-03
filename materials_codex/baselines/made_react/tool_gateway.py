"""Expose the native V2 tool schemas and original StudyBuffer receipts."""
import json
from time import monotonic

from pydantic import ValidationError
from materials_codex.made_plus_v2.service import Screen
from materials_codex.multigenerator.server import SCHEMA

from .event_logger import digest


def tool_schema():
    # Native V2 applies this replacement upon entering its own service process.
    return {**SCHEMA, "screen": (
        Screen, "Buy single-point CHGNet for one candidate_id or a batch of 1–8 explicit candidate_ids. Each costs one slot."
    )}


def catalog():
    return [{"name": name, "description": description, "inputSchema": model.model_json_schema()}
            for name, (model, description) in tool_schema().items()]


class ToolLimit(RuntimeError):
    pass


class ToolGateway:
    def __init__(self, session, log, *, max_calls):
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("positive tool limit required")
        self.session = session
        self.log = log
        self.max_calls = max_calls
        self.calls = 0
        self.seal_receipt = None
        self.interrupted = False

    def call(self, name, args):
        if self.interrupted:
            raise RuntimeError("reconcile prior dispatch before further purchases")
        if self.calls >= self.max_calls:
            self.log.write("tool_limit", tool=name, limit=self.max_calls)
            raise ToolLimit("tool_call_limit")
        self.calls += 1
        request = self.log.write("tool_request", tool=name, arguments=args)
        start = monotonic()
        try:
            value = tool_schema()[name][0].model_validate(args).model_dump(exclude_none=True)
            # Do not replay/convert/annotate receipts here. The session owns embargo,
            # budgets, eligibility, original-CIF identity and the structural registry.
            self.interrupted = True
            reply = self.session.call(name, value)
            receipt_hash = digest(reply)
            output = {**reply, "receipt_ref": f"sha256:{receipt_hash}"}
            if name == "seal" and reply["status"] == "ok":
                self.seal_receipt = output
            self.log.write("tool_receipt", request=request, tool=name, receipt=reply,
                           receipt_sha256=receipt_hash, elapsed_seconds=monotonic()-start)
            self.interrupted = False
            return output
        except (KeyError, ValidationError) as exc:
            # Malformed requests use the same validation exception as native MCP.
            if self.interrupted:
                self.log.write("dispatch_error", request=request, error_type=type(exc).__name__)
            else:
                self.log.write("invalid_request", request=request, error_type=type(exc).__name__)
            raise
        except Exception as exc:
            self.log.write("dispatch_error", request=request, error_type=type(exc).__name__)
            raise

    def dspy_tools(self):
        import dspy

        def bind(name):
            def dispatch(**kwargs):
                return self.call(name, kwargs)
            return dispatch

        tools = []
        for item in catalog():
            schema = item["inputSchema"]
            # The fields retain JSON Schema constraints for DSPy. The authoritative
            # Pydantic validator still checks required fields and cross-field rules.
            tools.append(dspy.Tool(bind(item["name"]), name=item["name"],
                                   desc=item["description"] + "\nJSON input schema: "
                                   + json.dumps(schema, sort_keys=True),
                                   args=schema.get("properties", {})))
        return tools

    @property
    def engine(self):
        return self.session.engine
