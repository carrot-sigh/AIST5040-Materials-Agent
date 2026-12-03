"""DSPy owns iterative model decisions, tool execution and observation feedback."""
from importlib.metadata import version

from .guidance import react_instructions


def build_react(method, gateway, *, max_iterations):
    import dspy

    if version("dspy") != "3.2.1":
        raise RuntimeError("DSPy version differs from the offline-verified interface")
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("positive model iteration limit required")
    signature = dspy.Signature("task: str -> answer: str", react_instructions(method))
    return dspy.ReAct(signature, tools=gateway.dspy_tools(), max_iters=max_iterations)


def run_react(method, gateway, lm, log, *, max_iterations, task):
    import dspy

    program = build_react(method, gateway, max_iterations=max_iterations)
    with dspy.context(lm=lm):
        prediction = program(task=task)
    # The gateway already preserves the full observations and evidence receipts.
    actions = {key: value for key, value in prediction.trajectory.items()
               if key.startswith(("tool_name_", "tool_args_"))}
    log.write("react_trajectory", actions=actions, answer=prediction.answer)
    return prediction
