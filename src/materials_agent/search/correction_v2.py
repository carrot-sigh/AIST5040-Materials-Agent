"""Evidence-only semantic correction. Transport is a separate boundary."""
from copy import deepcopy
from dataclasses import asdict
import json

from .evidence_v2 import (Outcome, Validation, issue, schema_errors, typed_catalog, expand_references,
                          validate_references, REFERENCE_SCHEMA, LIMITATIONS, obj, enum, array)
from .grounded_planner import evidence_catalog
from .journal import digest, save

MAX_ATTEMPTS = 5
SYSTEM = """Select one chemical system for budget-controlled high-bulk-modulus discovery.
Balance exploration and exploitation; repeated systems are permitted. Do not use outside evidence.
Target element-compliant, novel, unique, near-hull crystals with K > 200 GPa.
Relaxation convergence is not stability. The CHGNet approximate local hull and auxiliary reward
do not establish thermodynamic stability. CHGNet outputs are not experimental measurements.
Use evidence_ids to cite records from evidence_catalog (opaque e-prefixed IDs, NOT system,
candidate ID or metric). Citing an ID asserts exactly the row's recorded kind, value and scope.
Use only the most decision-relevant claims, typically one to three. Do not repeat an ID.
No free-form claims. Use limitations for what is unconfirmed and unverified_hypotheses only for
possibilities about the selected system. Include applicable limitations. If selecting a system
that appears in previous_selected_chemical_systems, cite at least one scoped claim for that system.
For corrections use the original input and diagnostics only, without adding facts."""

ONESHOT_SYSTEM = ("Plan the entire chemical-system sequence before receiving physical feedback. "
                  "Repeated systems are allowed. Return only the requested sequence.")


class LocalFailure(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _pairs(pairs):
    value = {}
    for k, v in pairs:
        if k in value:
            raise ValueError("duplicate JSON key")
        value[k] = v
    return value


def correct(send, params, context, check, record, attempts=MAX_ATTEMPTS):
    """Only completed HTTP responses with unusable decisions trigger correction."""
    if type(attempts) is not int or not 1 <= attempts <= MAX_ATTEMPTS:
        raise ValueError("invalid correction ceiling")
    correction = None
    for attempt in range(1, attempts + 1):
        request = {**params, "input": json.dumps(
            context if correction is None else {**context, "validation_feedback": correction},
            sort_keys=True, allow_nan=False, separators=(",", ":"))}
        response = send(**request)  # transport exceptions do not enter correction
        if response.status != "completed":
            raise LocalFailure("api_response_not_completed")
        parsed = None
        try:
            parsed = json.loads(response.output_text, object_pairs_hook=_pairs)
        except (ValueError, TypeError):
            result = Validation(Outcome.REJECT, (issue("invalid_json", "",
                                                       "Return the required JSON object."),))
        else:
            result = check(parsed)
        diagnostics = [asdict(x) for x in result.diagnostics]
        record({"attempt": attempt, "response_id": response.id, "request_sha256": digest(request),
                "outcome": result.outcome.value, "diagnostics": diagnostics})
        if result.outcome is Outcome.PASS:
            return parsed
        rows = context.get("evidence_catalog", {})
        catalog = {r["evidence_id"]: r for r in rows} if isinstance(rows, list) else rows
        safe_diagnostics = []
        for d in diagnostics:
            scope = d["claimed_scope"]
            if scope and not any(scope == r["scope"] for r in catalog.values()):
                # Claimed strings may originate from an invalid response.
                scope = {k: v for k, v in scope.items() if k == "chemical_system"
                         and v in context.get("allowed_action_pool", [])}
            safe_diagnostics.append({**d, "claimed_scope": scope or None})
        correction = {"outcome": result.outcome.value, "diagnostics": safe_diagnostics,
                      "existing_evidence": {key: catalog[key] for d in result.diagnostics
                                            for key in d.required_evidence if key in catalog}}
    raise LocalFailure("validation_exhausted")


class CorrectedPlanner:
    def __init__(self, client, config, root, *, oneshot_rounds=None):
        self.client, self.config, self.root = client, config, root
        self.oneshot_rounds = oneshot_rounds
        self.log_key = "development"

    def select_system(self, payload):
        if (payload["source_backend"] != "chgnet"
                or digest(evidence_catalog(payload)) != digest(payload["evidence_catalog"])):
            raise ValueError("planner input integrity failure")
        pool = payload["allowed_action_pool"]
        history = payload["previous_selected_chemical_systems"]
        if self.oneshot_rounds is not None:
            plan = self.root / "complete_plan.json"
            identity = digest([pool, self.oneshot_rounds, self.config.public_dict()])
            if plan.exists():
                saved = json.loads(plan.read_text())
                if saved["identity"] != identity or saved["sequence_sha256"] != digest(saved["sequence"]):
                    raise ValueError("One-Shot plan integrity failure")
                return {"selected_chemical_system": saved["sequence"][len(history)],
                        "decision_source": "gpt_one_shot"}
            if history or payload["feedback_history"]:
                raise ValueError("One-Shot must be decided before feedback")
            schema = obj({"chemical_system_sequence": {
                **array(enum(*pool)), "minItems": self.oneshot_rounds, "maxItems": self.oneshot_rounds}})
            context = {"objective": payload["objective"], "allowed_action_pool": pool, "rounds": self.oneshot_rounds}
            def check(value):
                errors = tuple(schema_errors(value, schema))
                if not errors and len(value["chemical_system_sequence"]) != self.oneshot_rounds:
                    errors = (issue("invalid_sequence_length", "/chemical_system_sequence",
                                    "Return the original requested number of actions."),)
                return Validation(Outcome.REJECT if errors else Outcome.PASS, errors)
            instructions = ONESHOT_SYSTEM
        else:
            schema = deepcopy(REFERENCE_SCHEMA)
            schema["properties"]["selected_chemical_system"]["enum"] = pool
            if history:
                schema["properties"]["limitations"]["items"] = enum(
                    *(label for label in LIMITATIONS if label != "no_prior_search_observations"))
            # Short stable aliases permit strict enum enforcement even for a
            # full Diagnostic history without exceeding schema enum byte limits.
            full = typed_catalog(payload)
            rows = [{"evidence_id": "e" + digest(k)[:10], "metric": k, **v}
                    for k, v in full.items()]
            catalog = {r["evidence_id"]: r for r in rows}
            if len(catalog) != len(full) or len(catalog) > 950:
                raise ValueError("evidence schema size/collision limit exceeded")
            if catalog:
                schema["properties"]["evidence_ids"]["items"] = enum(*catalog)
            else:
                schema["properties"]["evidence_ids"]["maxItems"] = 0
            context = {key: payload[key] for key in (
                "objective", "allowed_action_pool", "remaining_generation_budget", "remaining_evaluation_budget",
                "previous_selected_chemical_systems", "action_reference_coverage", "feedback_variant")}
            context["evidence_catalog"] = rows
            def check(value):
                return validate_references(value, payload, catalog)
            instructions = SYSTEM
        params = dict(model=self.config.model, temperature=self.config.temperature,
                      max_output_tokens=self.config.max_output_tokens, instructions=instructions,
                      text={"format": {"type": "json_schema", "name": "phase42_decision",
                                       "strict": True, "schema": schema}})
        def record(row):
            save(self.root / "validation" / self.log_key / f"{row['attempt']}.json", row)
        decision = correct(self.client.responses.create, params, context, check, record,
                           attempts=self.config.max_attempts)
        if self.oneshot_rounds is not None:
            sequence = decision["chemical_system_sequence"]
            save(plan, {"identity": identity, "sequence": sequence, "sequence_sha256": digest(sequence)})
            return {"selected_chemical_system": sequence[0], "decision_source": "gpt_one_shot"}
        decision = expand_references(decision, catalog)
        return {**decision, "intent": "revisit" if decision["selected_chemical_system"] in history else "explore",
                "claims": [{**claim, "evidence_id": catalog[claim["evidence_id"]]["metric"]}
                                       for claim in decision["claims"]], "decision_source": "gpt"}
