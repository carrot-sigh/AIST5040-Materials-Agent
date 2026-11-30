"""Fault-isolated scheduling and on-disk protocol state (no model imports)."""
import json
from pathlib import Path

from .journal import Journal, save

PAIR = ("scalar", "diagnostic")
METHODS = ("random", "linucb", "oneshot", *PAIR, "direct")
NULL_ENDPOINTS = {"operational_sunp": None, "operational_nAUC": None, "conservative_sunp": None}
TERMINAL_SEARCH = {"completed", "failed", "blocked"}


def load(path):
    return json.loads(Path(path).read_text())


def run_study(runners):
    """Global faults propagate; terminal local failures stay in their seed reports."""
    reports = {}
    for runner in runners:
        if runner.seed in reports:
            raise ValueError("duplicate seed in study schedule")
        reports[runner.seed] = runner.run()
    return reports


class SeedRunner:
    """A launcher returns None on success, or an explicitly classified local failure.

    Any other exception propagates to the global supervisor. A fresh invocation
    never clears a terminal failure; checkpoint recovery happens within a live
    supervised run and never retries ambiguous external operations.
    """
    def __init__(self, root, seed, methods, launch, verify):
        self.root, self.seed, self.methods = Path(root), seed, tuple(methods)
        self.launch, self.verify = launch, verify
        if (not self.methods or len(set(self.methods)) != len(self.methods)
                or not set(self.methods) <= set(METHODS)
                or len(set(self.methods) & set(PAIR)) == 1):
            raise ValueError("invalid method selection")
        self.paired = set(PAIR) <= set(self.methods)

    def _state(self, method):
        path = self.root / method / "status.json"
        if path.exists():
            return load(path)
        return {"seed": self.seed, "method": method, "search_status": "pending",
                "seal_status": "not_sealed", "evaluation_eligible": False,
                "evaluation_status": "not_scheduled", "pair_status": "pending" if method in PAIR else "not_applicable",
                "search_failure": None, "evaluation_failure": None,
                "primary_endpoints": dict(NULL_ENDPOINTS)}

    def _put(self, method, state, **delta):
        state.update(delta)
        save(self.root / method / "status.json", state)

    def run(self):
        with Journal(self.root).lock():
            states = {m: self._state(m) for m in self.methods}
            for method, state in states.items():
                self._put(method, state)
            shared_failure = None
            if self.paired:
                shared = self.root / "shared" / "status.json"
                if not shared.exists():
                    failure = self.launch(self.seed, "shared", "initial")
                    save(shared, {"status": "failed" if failure else "completed", "failure": failure})
                shared_failure = load(shared)["failure"]
            for method, state in states.items():
                if state["search_status"] in TERMINAL_SEARCH:
                    continue
                if method in PAIR and shared_failure:
                    self._put(method, state, search_status="blocked", search_failure=shared_failure)
                    continue
                self._put(method, state, search_status="running")
                failure = self.launch(self.seed, method, "search")
                if failure:
                    self._put(method, state, search_status="failed", search_failure=failure)
                else:
                    self.verify(self.seed, method)
                    self._put(method, state, search_status="completed", seal_status="sealed")
            if not all(s["search_status"] in TERMINAL_SEARCH for s in states.values()):
                raise RuntimeError("nonterminal search at evaluation barrier")
            for method, state in states.items():
                eligible = state["search_status"] == "completed" and state["seal_status"] == "sealed"
                if eligible:
                    self.verify(self.seed, method)
                self._put(method, state, evaluation_eligible=eligible)
            if self.paired:
                pair = "search_complete" if all(states[m]["evaluation_eligible"] for m in PAIR) else "incomplete"
                for method in PAIR:
                    self._put(method, states[method], pair_status=pair)
            for method, state in states.items():
                if not state["evaluation_eligible"]:
                    self._put(method, state, evaluation_status="ineligible")
                    continue
                if state["evaluation_status"] in ("completed", "failed"):
                    continue
                self._put(method, state, evaluation_status="running")
                failure = self.launch(self.seed, method, "mattersim")
                if failure:
                    self._put(method, state, evaluation_status="failed", evaluation_failure=failure)
                else:
                    metrics = load(self.root / method / "summary.json")["methods"][method]["mattersim"]
                    self._put(method, state, evaluation_status="completed",
                              primary_endpoints={k: metrics[k] for k in NULL_ENDPOINTS})
            if self.paired:
                pair = "complete" if all(states[m]["evaluation_status"] == "completed" for m in PAIR) else "incomplete"
                for method in PAIR:
                    self._put(method, states[method], pair_status=pair)
            return states
