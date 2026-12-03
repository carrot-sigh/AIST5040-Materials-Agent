"""No implicit provider or model fallback. Construction and inference are separate."""
from dataclasses import dataclass
import os


class ModelLimit(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    model: str = "gpt-6.2-sol"
    effort: str = "medium"
    transport: str = "openai_responses"
    max_output_tokens: int = 4096

    def __post_init__(self):
        if self.transport != "openai_responses" or "/" in self.model or not self.model:
            raise ValueError("unsupported model transport or name")
        if self.effort not in ("low", "medium", "high", "xhigh"):
            raise ValueError("unsupported reasoning effort")
        if type(self.max_output_tokens) is not int or self.max_output_tokens < 16:
            raise ValueError("invalid output token limit")

    @property
    def matches_codex_configuration(self):
        return self.model == "gpt-6.2-sol" and self.effort == "medium"


def create_openai_lm(spec):
    import dspy
    from openai import OpenAI

    # Read only an explicit operator-provided API credential, never Codex auth.
    key = os.environ.get("MADE_REACT_OPENAI_API_KEY")
    if not key:
        raise RuntimeError("explicit MADE_REACT_OPENAI_API_KEY required")
    client = OpenAI(base_url="https://api.openai.com/v1", api_key=key,
                    timeout=120, max_retries=0)

    class OpenAIResponsesLM(dspy.BaseLM):
        def __init__(self):
            super().__init__(spec.model, model_type="responses", temperature=None,
                             max_tokens=spec.max_output_tokens, cache=False)

        def forward(self, prompt=None, messages=None, **kwargs):
            if kwargs:
                raise ValueError("unexpected DSPy model overrides")
            items = messages if messages is not None else [{"role": "user", "content": prompt}]
            return client.responses.create(model=spec.model, input=items,
                                           reasoning={"effort": spec.effort}, store=False,
                                           max_output_tokens=spec.max_output_tokens)

    return OpenAIResponsesLM()


def budgeted_lm(upstream, log, *, max_calls, spec=None):
    """Count DSPy LM invocations including final synthesis, and log provider usage."""
    import dspy

    if type(max_calls) is not int or max_calls < 1:
        raise ValueError("positive model call limit required")

    class BudgetedLM(dspy.BaseLM):
        def __init__(self):
            super().__init__(upstream.model, model_type=upstream.model_type, cache=False)
            # Preserve adapter-visible options from the wrapped LM.
            self.kwargs = dict(upstream.kwargs)
            self.calls = 0

        def __call__(self, *args, **kwargs):
            if self.calls >= max_calls:
                log.write("model_limit", limit=max_calls)
                raise ModelLimit("model_call_limit")
            self.calls += 1
            request = log.write("model_request", call=self.calls,
                                model=spec.model if spec else self.model,
                                effort=spec.effort if spec else None)
            history_size = len(upstream.history)
            prior_entry = upstream.history[-1] if history_size else None
            try:
                response = upstream(*args, **kwargs)
            except Exception as exc:
                log.write("model_error", request=request, error_type=type(exc).__name__)
                raise
            entry = upstream.history[-1] if upstream.history else None
            entry = entry if entry is not prior_entry else None
            raw_usage = (entry or {}).get("usage")
            usage = {k: (v.model_dump() if hasattr(v, "model_dump") else v)
                     for k, v in raw_usage.items()} if raw_usage else None
            response_id = (entry or {}).get("uuid")
            log.write("model_receipt", request=request, usage=usage, trace_id=response_id,
                      response_model=(entry or {}).get("response_model"),
                      provider_response_id=getattr((entry or {}).get("response"), "id", None))
            return response

    return BudgetedLM()
