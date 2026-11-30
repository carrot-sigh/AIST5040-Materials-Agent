"""Inventory historical responses and replay the evidence-compatible subset offline."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import re

from phase4_execute import ROOT
from materials_agent.search import grounded_planner, grounded_planner_v11
from materials_agent.search.evidence_v2 import Outcome
from materials_agent.search.legacy_evidence_audit import polarity, clauses
from materials_agent.search.journal import digest, save

# Independent human assessment of specific clauses, not an exhaustive gold
# label or a waiver for any other clause in the same response.
ASSESSMENTS = {
    ("seed101", "initial_shared", 1): [
        ("REVIEW", "reliability/discovery probability inferred from coverage alone",
         "Coverage counts cannot establish that the action maximizes discovery probability.")],
    ("seed101", "scalar_2", 1): [
        ("PASS", "no confirmed thermodynamic stability", "Denial of confirmation, not affirmation."),
        ("PASS", "one operational hit", "Round 1 operational_hits is 1; not a confirmed hit.")],
    ("seed101", "scalar_2", 2): [
        ("PASS", "no confirmed thermodynamic stability", "Denial of confirmation, not affirmation."),
        ("PASS", "222.76 GPa", "Round 1 B-C-Ti maximum is 222.75914438749166 GPa, rounded.")],
    ("seed102-attempt02", "initial_shared", 1): [
        ("REJECT", "full reference coverage without missing subsystems",
         "No missing named subsystems does not mean complete coverage; nine recorded failures and omissions.")],
    ("seed102-attempt02", "scalar_2", 1): [
        ("PASS", "no candidates have confirmed thermodynamic stability", "Negation scopes over the subject.")],
    ("seed102-attempt02", "scalar_2", 2): [
        ("REVIEW", "no confirmed failures",
         "If intended as no conservative conjunction non-hits this contradicts round 1 confirmed_non_hits=3; if stability-specific, name the metric.")],
    ("seed102-attempt02", "scalar_3", 1): [
        ("REJECT", "highest maximum bulk modulus (up to ~218.8 GPa)",
         "218.7736 is round 2 only. Round 1 for the same system is 247.5383 GPa.")],
    ("seed102-attempt02", "scalar_4", 1): [
        ("REJECT", "B-N-Ti chemical system demonstrates the highest maximum bulk modulus (278 GPa)",
         "Only B-C-Ti was visited. The quoted 278.2446 value was acquired for B-C-Ti.")],
    ("seed102-attempt02", "diagnostic_2", 1): [
        ("REJECT", "Other systems ... have larger hull distances",
         "Only B-C-Ti has candidate data in the supplied history."),
        ("PASS", "stability is not confirmed", "Does not claim instability.")],
    ("seed102-attempt02", "diagnostic_3", 1): [
        ("REJECT", "diagnostic:r1:... and diagnostic:r2:...",
         "These are candidate IDs, not valid evidence IDs.")],
    ("seed102-attempt02", "diagnostic_3", 2): [
        ("REJECT", "Other systems show either lower bulk modulus values or more significant stability issues",
         "Only B-C-Ti has candidate data in the supplied history.")],
    ("seed102-attempt02", "diagnostic_4", 1): [
        ("PASS", "none of these candidates have confirmed thermodynamic stability", "Negated subject."),
        ("PASS", "No candidate in B-C-Ti has confirmed thermodynamic stability", "Negated subject."),
        ("PASS", "none have confirmed thermodynamic stability", "Negated subject.")],
    ("seed102-attempt02", "diagnostic_4", 2): [
        ("PASS", "none confirmed stable near-hull", "Negated confirmation in hypothesis; this is the flagged clause."),
        ("REJECT", "threshold for confirmed stability",
         "The local-hull cutoff cannot establish thermodynamic stability. Universal distance claim is also unsupported.")],
}


def prose(decision):
    yield "decision_rationale", decision["decision_rationale"]
    for field in ("identified_risks", "unverified_hypotheses"):
        for span in decision[field]:
            yield field, span


def replay_row(row, path):
    parsed = row.get("decision")
    request = row.get("request", {})
    if not isinstance(parsed, dict) or set(parsed) != set(grounded_planner.SCHEMA["required"]):
        return {"disposition": "not_replayable_with_grounded_schema",
                "reason": "incompatible protocol or no completed structured payload"}
    payload = json.loads(request["input"])
    variant = grounded_planner_v11 if "formal_phase4_v11" in str(path) else grounded_planner
    original = variant.validate_grounded(parsed, payload)
    traces = [{"field": field, "outcome": outcome.value, "diagnostic": asdict(diagnostic)}
              for field, span in prose(parsed)
              for outcome, diagnostic in polarity(span, allow_hypothesis=field != "decision_rationale")]
    # Independent evidence consistency checks for the legacy structured IDs.
    ids = payload["evidence_catalog"]
    unknown = [c["evidence_id"] for c in parsed["observed_physical_evidence"] if c["evidence_id"] not in ids]
    hard = [r for r in traces if r["outcome"] == Outcome.REJECT.value]
    missing = [span for field, text in prose(parsed) for span in clauses(text)
               if re.search(r"\b(highest|lowest|all candidates|other systems|guarantee|full reference coverage)\b",
                            span, re.I)]
    historical = next((part for part in path.parts if part in ("seed101", "seed102-attempt02")), None)
    manual = ASSESSMENTS.get((historical, row.get("decision_key"), row.get("attempt")), [])
    manual_fail = any(o == "REJECT" for o, _, _ in manual)
    return {"disposition": "grounded_replayed", "decision_key": row.get("decision_key"),
            "attempt": row.get("attempt"), "legacy_recorded_issues": row.get("grounding_issues"),
            "legacy_replayed_issues": original, "polarity_traces": traces, "invalid_evidence_ids": unknown,
            "legacy_review_spans": missing, "manual_assessments": manual,
            "legacy_false_positive_clauses": sum(o == "PASS" and ("no" in span.lower())
                                                  for o, span, _ in manual) if original and any(
                                                      "unsupported" in i for i in original) else 0,
            "legacy_confirmed_false_negative": not original and manual_fail,
            "compatibility_audit_outcome": "REJECT" if unknown or hard or manual_fail else "REVIEW"}


def replay(results):
    rows, by_id, mismatches = [], {}, []
    counts = Counter()
    by_file = defaultdict(Counter)
    for path in sorted(results.rglob("api_requests.jsonl")):
        rel = path.relative_to(results)
        if rel.parts[0].startswith("phase42_"):
            continue
        for i, line in enumerate(path.read_text().splitlines(), 1):
            row = json.loads(line)
            counts["historical_request_log_rows"] += 1
            ident = row.get("response_id")
            item = {"file": str(rel), "line": i, "response_id": ident, **replay_row(row, rel)}
            by_file[str(rel)][item["disposition"]] += 1
            rows.append(item)
            if ident:
                seen = by_id.setdefault(ident, item)
                if seen is not item and seen["disposition"] != item["disposition"]:
                    mismatches.append(ident)
            if item["disposition"] == "grounded_replayed":
                counts["grounded_replayed_rows"] += 1
                counts["legacy_replay_issue_disagreements"] += item["legacy_recorded_issues"] != item["legacy_replayed_issues"]
                counts["confirmed_false_negative_decisions"] += item["legacy_confirmed_false_negative"]
                counts["confirmed_false_positive_clauses"] += item["legacy_false_positive_clauses"]
    counts["unique_grounded_response_ids"] = len({r["response_id"] for r in rows
                                                 if r["disposition"] == "grounded_replayed" and r["response_id"]})
    for path in sorted(results.rglob("*.response.json")):
        rel = path.relative_to(results)
        if rel.parts[0].startswith("phase42_"):
            continue
        raw = json.loads(path.read_text())
        counts["raw_response_files"] += 1
        if raw.get("id") in by_id:
            counts["raw_duplicates_with_request_log"] += 1
            continue
        item = {"file": str(rel), "response_id": raw.get("id"),
                "disposition": "not_replayable_with_grounded_schema"}
        if "oneshot" in rel.parts:
            request = json.loads(path.with_name(path.name.replace(".response.json", ".json")).read_text())
            context = json.loads(request["input"])
            text = "".join(part["text"] for m in raw["output"] for part in m.get("content", [])
                           if part["type"] == "output_text")
            sequence = json.loads(text)["chemical_system_sequence"]
            item["disposition"] = "oneshot_structural_replay"
            item["valid_sequence"] = len(sequence) == context["rounds"] and all(
                s in context["allowed_action_pool"] for s in sequence)
            counts["oneshot_replayed"] += 1
        rows.append(item)
    return {"counts": dict(counts), "by_file": by_file, "rows": rows, "duplicate_disposition_mismatches": mismatches,
            "scope": "Archived request logs and paired raw response files. Incompatible older schemas are inventoried, not given v2 verdicts.",
            "limits": "Specific manual labels for Seed101 and Seed102 attempt02; no whole-corpus gold labels. REVIEW for all remaining legacy prose, not an admission verdict."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    report = replay(ROOT / "results")
    save(a.output, report)
    print(json.dumps(report["counts"], indent=2))
