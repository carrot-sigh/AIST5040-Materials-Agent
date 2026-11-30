"""Six-call maximum real API correction probe with fixed development histories."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from phase42_execute import ROOT, api
from materials_agent.search.correction_v2 import CorrectedPlanner, LocalFailure
from materials_agent.search.dispatch_v2 import DurableDispatch
from materials_agent.search.journal import Journal, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output.resolve()
    if out.parent != ROOT / "results" or not out.name.startswith("phase42_api_dev_"):
        parser.error("choose a fresh results/phase42_api_dev_NAME")
    out.mkdir()
    summary = {}
    with Journal(out).lock(), api() as (config, raw):
        for variant in ("scalar", "diagnostic"):
            path = ROOT / "results/exp006_20261128/inputs" / f"{variant}_4.json"
            data = path.read_bytes()
            payload = json.loads(data)
            root = out / variant
            cfg = replace(config, max_attempts=3)
            live = DurableDispatch(raw, root / "api_ledger.json", cfg, .15, 3)
            calls = 0

            def first_response_mutated(**params):
                nonlocal calls
                response = live.create(**params)
                calls += 1
                if calls != 1 or response.status != "completed":
                    return response
                try:
                    text = json.loads(response.output_text)
                except json.JSONDecodeError:
                    return response
                # Inject one invalid claim into the first genuine response ONLY
                # on the validation side. The genuine raw response is preserved.
                ids = text.get("evidence_ids")
                if not ids:
                    return response
                ids.append(ids[0])
                save(root / "injected_validation_input.json", text)
                return SimpleNamespace(status=response.status, id=response.id, output_text=json.dumps(text))

            planner = CorrectedPlanner(SimpleNamespace(responses=SimpleNamespace(create=first_response_mutated)),
                                       cfg, root)
            try:
                decision = planner.select_system(payload)
                save(root / "accepted.json", decision)
                outcome = "accepted"
            except LocalFailure as exc:
                outcome = exc.code
            summary[variant] = {"history": str(path.relative_to(ROOT)), "history_sha256": sha256(data).hexdigest(),
                                "outcome": outcome, "completed_responses": calls}
            save(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
