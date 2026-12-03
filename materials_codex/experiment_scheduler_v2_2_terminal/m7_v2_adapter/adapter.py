"""Reuse the existing ReAct core and V2 science, with M7 host-side controls."""
from materials_codex.baselines.made_react.react_agent import run_react
from materials_codex.baselines.made_react.tool_gateway import ToolGateway, catalog

from .control import StopEpisode
from .protocol import ITERATION_BOUND, TOOL_LIMIT


class CountedSession:
    def __init__(self, session, budget):
        self.session = session
        self.budget = budget

    @property
    def engine(self):
        return self.session.engine

    def call(self, name, args):
        with self.budget.tool_window():
            self.budget.tool_dispatches += 1
            receipt = self.session.call(name,args)
        self.budget.successful_tool_receipts += receipt["status"]=="ok"
        return receipt


class Gateway(ToolGateway):
    def __init__(self, session, budget):
        super().__init__(CountedSession(session,budget),budget.log,max_calls=TOOL_LIMIT)
        self.budget = budget

    def call(self, name, args):
        self.budget.admit(name)
        try:
            return super().call(name,args)
        except Exception:
            if self.interrupted:
                self.budget.stop("ambiguous_scientific_dispatch")
            raise
        finally:
            self.budget.time_check()

    def dspy_tools(self):
        import dspy
        import json

        class AccountedTool(dspy.Tool):
            # Count the scoped request before validating arguments, as native
            # approvals precede MCP schema validation. Gateway applies same schema.
            def __call__(self, **kwargs):
                return self.func(**kwargs)

        def bind(name):
            def dispatch(**kwargs):
                return self.call(name,kwargs)
            return dispatch

        return [
            AccountedTool(bind(i["name"]),name=i["name"],
                          desc=i["description"]+"\nJSON input schema: "+json.dumps(i["inputSchema"],sort_keys=True),
                          args=i["inputSchema"].get("properties",{}))
            for i in catalog()
        ]


def run_search(session, lm, budget, task, *, max_iterations=ITERATION_BOUND):
    gate = Gateway(session,budget)
    observed_iterations = None
    try:
        prediction = run_react("R1",gate,lm,budget.log,max_iterations=max_iterations,task=task)
        actions = {int(k.removeprefix("tool_name_")):n
                   for k,n in prediction.trajectory.items() if k.startswith("tool_name_")}
        observed_iterations = max(actions,default=-1)+1
        if "finish" in actions.values():
            reason = "explicit_finish"
        elif observed_iterations >= max_iterations:
            reason = "iteration_exhausted"
        else:
            reason = "planner_stopped"
    except StopEpisode as exc:
        reason = str(exc)
    except Exception as exc:
        budget.log.write("search_error",error_type=type(exc).__name__)
        reason = "planner_error"
    # Seal remains a paid, model-selected tool. No host fallback purchase.
    return dict(reason=reason, seal_receipt=gate.seal_receipt, counters=budget.counts(),
                trajectory_iterations_when_returned=observed_iterations)
