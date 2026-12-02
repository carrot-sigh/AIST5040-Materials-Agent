"""Diagnostic-only scoped wire aliases; canonical evidence stays local."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json

from .correction_v2 import correct
from .evidence_v2 import Outcome, Validation, enum, issue
from .hybrid_diagnostic_v26 import INSTRUCTIONS, context_v2, schema_v2, validate_v2
from .journal import save
from .prior_differentiation import RULE, active_arms, check_spread


SCOPE_RULE = """
Use only the E-number tokens in the per-arm lists. For evidence_ids use
local_evidence_ids for that arm. Never copy a transfer token into evidence_ids.
For transfer.source_evidence_id use the arm's transfer_eligibility and keep the
listed mechanism. If that list is empty, output transfer=null. Do not guess tokens.
"""


class ScopedEvidence:
    def __init__(self, context):
        if (context.get("source_backend") != "chgnet" or context.get("feedback_mode") != "diagnostic"
                or context.get("diagnostic_prompt_version") != "falsification_v2"):
            raise ValueError("short evidence wire requires CHGNet falsification_v2 context")
        self.context = context_v2(context)
        entries = sorted(self.context["evidence_catalog"], key=lambda r: (
            r["scope"]["chemical_system"], r["scope"]["round"], r["metric"], r["evidence_id"]))
        self.catalog = {r["evidence_id"]: r for r in entries}
        if len(self.catalog) != len(entries):
            raise ValueError("duplicate canonical evidence ID")
        self.aliases = {f"E{i}": k for i, k in enumerate(self.catalog, 1)}
        self.reverse = {k: a for a, k in self.aliases.items()}
        local = {a: [] for a in context["allowed_action_pool"]}
        presentation = []
        for token, identity in self.aliases.items():
            row = self.catalog[identity]
            transfer_only = row["metric"].startswith("latest_failure_")
            if not transfer_only:
                local[row["scope"]["chemical_system"]].append(token)
            value = row["value"]
            if row["metric"] == "competing_phases":
                counts = Counter()
                for phase, count in json.loads(value).items():
                    counts[phase.split(":", 1)[0]] += count
                value = dict(counts)
            elif transfer_only:
                value = json.loads(value)
            presentation.append({**row, "evidence_id": token, "value": value,
                                 "citation_role": "transfer_only" if transfer_only else "local_only"})
        transfers = {a: [{**r, "source_evidence_id": self.reverse[r["source_evidence_id"]]} for r in rows]
                     for a, rows in self.context["transfer_eligibility"].items()}
        # Do not forward arbitrary fields or historical correction payloads into a new request.
        fields = ("source_backend", "feedback_mode", "diagnostic_prompt_version", "allowed_action_pool",
                  "previous_selected_chemical_systems", "evaluation_slots_per_round",
                  "remaining_generation_budget", "remaining_evaluation_budget")
        self.wire = {k: self.context[k] for k in fields if k in self.context}
        self.wire.update(evidence_catalog=presentation, local_evidence_ids=local, transfer_eligibility=transfers)
        self.local, self.transfers = local, transfers

    def schema(self):
        schema = schema_v2(self.wire)
        props = schema["properties"]["action_priors"]["items"]["properties"]
        local = {v for vv in self.local.values() for v in vv}
        transfer = {r["source_evidence_id"] for rows in self.transfers.values() for r in rows}
        if local:
            props["evidence_ids"]["items"] = enum(*(a for a in self.aliases if a in local))
        else:
            props["evidence_ids"].update(items={"type": "null"}, maxItems=0)
        if transfer:
            props["transfer"]["anyOf"][0]["properties"]["source_evidence_id"] = enum(
                *(a for a in self.aliases if a in transfer))
        return schema

    def validate(self, value):
        normalized = deepcopy(value)
        errors = []
        if isinstance(normalized, dict) and isinstance(normalized.get("action_priors"), list):
            for i, row in enumerate(normalized["action_priors"]):
                if not isinstance(row, dict) or not isinstance(row.get("chemical_system"), str):
                    continue
                arm = row["chemical_system"]
                if arm not in self.local:
                    continue
                path = f"/action_priors/{i}"
                ids = row.get("evidence_ids")
                if isinstance(ids, list):
                    allowed = self.local[arm]
                    count = len(errors)
                    for j, token in enumerate(ids):
                        if not isinstance(token, str) or token not in allowed:
                            errors.append(issue("invalid_local_evidence_token", f"{path}/evidence_ids/{j}",
                                                f"Allowed evidence IDs for {arm}: {json.dumps(allowed)}. "
                                                "Never cite transfer evidence here."))
                    if len(errors) == count:
                        row["evidence_ids"] = [self.aliases[token] for token in ids]
                link = row.get("transfer")
                options = self.transfers[arm]
                ids = [r["source_evidence_id"] for r in options]
                if isinstance(link, dict) and link.get("source_evidence_id") not in ids:
                    fix = (f"Allowed transfer IDs for {arm}: {json.dumps(ids)}; use the listed mechanism."
                           if ids else f"Allowed transfer IDs for {arm}: []; set transfer to JSON null.")
                    errors.append(issue("invalid_transfer_evidence_token", f"{path}/transfer/source_evidence_id", fix))
                elif isinstance(link, dict):
                    link["source_evidence_id"] = self.aliases[link["source_evidence_id"]]
        if errors:
            return normalized, Validation(Outcome.REJECT, tuple(errors))
        normalized, result = validate_v2(normalized, self.context, self.catalog)
        # Correction inputs/diagnostics may carry short tokens only, including existing_evidence.
        diagnostics = tuple(replace(d, required_evidence=tuple(
            self.reverse[k] for k in d.required_evidence if k in self.reverse)) for d in result.diagnostics)
        return normalized, replace(result, diagnostics=diagnostics)


class ShortEvidenceReasoner:
    def __init__(self, dispatch, config, folder, scope, *, require_non_flat):
        self.dispatch, self.config, self.folder, self.scope = dispatch, config, folder, scope
        self.require_non_flat = require_non_flat

    def assess(self, context, key):
        evidence = ScopedEvidence(context)
        active = active_arms(context, self.scope)
        instructions = INSTRUCTIONS
        if self.require_non_flat:
            instructions = instructions.replace(
                "Never invent rank differences to break a tie.\nCompare scores within the unvisited arms when evidence supports a distinction;\n"
                "scores on visited arms cannot break a tie among unvisited arms.",
                "Do not invent observations to justify a rank difference.",
            ) + RULE
        path = self.folder / "validation" / key / "evidence_aliases.json"
        if path.exists() and json.loads(path.read_text()) != evidence.aliases:
            raise ValueError("diagnostic alias table changed on resume")
        if not path.exists():
            save(path, evidence.aliases)
        pc = self.config
        params = dict(model=pc.model, temperature=pc.temperature, max_output_tokens=pc.max_output_tokens,
                      instructions=instructions + SCOPE_RULE, text={"format": {
                          "type": "json_schema", "name": "crn_diagnostic_short_ids_v1",
                          "strict": True, "schema": evidence.schema(),
                      }})

        def validate(value):
            n, result = evidence.validate(value)
            return check_spread(n, result, active) if self.require_non_flat else result

        def record(row):
            save(path.parent / f"{row['attempt']}.json", row)

        wire = {**evidence.wire, "active_arms": active}
        result = correct(self.dispatch.for_round(key).responses.create, params, wire, validate, record,
                         attempts=pc.max_attempts)
        canonical, _ = evidence.validate(result)
        return sorted(({**r, "claims": [evidence.catalog[k] for k in r["evidence_ids"]]}
                       for r in canonical["action_priors"]), key=lambda r: r["chemical_system"])
