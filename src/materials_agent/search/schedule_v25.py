"""Method-local search and independent evaluation state machine."""
from pathlib import Path
import traceback

from .correction_v2 import LocalFailure
from .isolated_v2 import SeedRunner, TERMINAL_SEARCH, load
from .journal import Journal, save


class IsolatedDevelopmentRunner(SeedRunner):
    def __init__(self, root, seed, methods, launch, check_seal):
        self.root, self.seed, self.methods = Path(root), seed, tuple(methods)
        self.launch, self.verify = launch, check_seal
        if not self.methods or len(self.methods) != len(set(self.methods)):
            raise ValueError("invalid method block")

    def _launch(self, method, stage):
        failure = self.launch(self.seed, method, stage)
        if failure:
            raise LocalFailure(failure)

    def _failed(self, method, state, stage, exc):
        detail = dict(seed=self.seed, method=method, stage=stage, status="FAILED",
                      error_type=type(exc).__name__, error_code=getattr(exc, "code", type(exc).__name__),
                      message=str(exc), traceback=traceback.format_exc())
        save(self.root / method / f"{stage}-failure.json", detail)
        if stage == "search":
            self._put(method, state, search_status="failed", search_failure=detail["error_code"],
                      evaluation_status="ineligible", evaluation_eligible=False)
        else:
            self._put(method, state, evaluation_status="failed", evaluation_failure=detail["error_code"])

    def run(self, *, eval_only=False):
        states = {}
        with Journal(self.root).lock():
            for method in self.methods:
                folder = self.root / method
                if eval_only and not (folder / "status.json").is_file():
                    continue
                state = self._state(method)
                if (state["seed"], state["method"]) != (self.seed, method):
                    raise ValueError("trajectory status identity mismatch")
                states[method] = state
                if not eval_only and state["search_status"] not in TERMINAL_SEARCH:
                    self._put(method, state, search_status="running")
                    try:
                        self._launch(method, "search")
                        self.verify(self.seed, method)
                        self._put(method, state, search_status="completed", seal_status="sealed")
                    except Exception as exc:
                        self._failed(method, state, "search", exc)
                        continue
                if (state["search_status"] != "completed" or state["seal_status"] != "sealed"
                        or state["evaluation_status"] in ("completed", "failed")):
                    continue
                try:
                    self.verify(self.seed, method)
                    self._put(method, state, evaluation_eligible=True, evaluation_status="running")
                    self._launch(method, "mattersim")
                    metrics = load(folder / "summary.json")["methods"][method]["mattersim"]
                    self._put(method, state, evaluation_status="completed",
                              primary_endpoints={k: metrics[k] for k in state["primary_endpoints"]})
                except Exception as exc:
                    self._failed(method, state, "mattersim", exc)
        return states
