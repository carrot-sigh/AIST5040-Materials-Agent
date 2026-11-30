"""Bounded English polarity guard, not a general semantic truth classifier.

Only replaces v1's high-risk prose substring rule. Exact schema/action/evidence
checks stay in the versioned planner. Ambiguous scope fails closed for review.
An approximate-model citation never proves complete-reference/global stability.
"""
import re

VERSION = "scientific-polarity-1.1"
ORACLE = re.compile(r"\b(?:MatterSim|ground[ .-]?truth)\b", re.I)
TARGET = re.compile(
    r"\b(?:(?:confirmed|proven|verified|established|guaranteed)\s+(?:thermodynamic\s+)?stability"
    r"|experimentally\s+(?:proven|confirmed|verified)"
    r"|(?:thermodynamic|global|complete[- ]reference)\s+stability"
    r"|(?:thermodynamically|globally)\s+stable"
    r"|(?:confirmed|proven)\s+stable"
    r"|(?:is|are|was|were)\s+(?:not\s+)?stable)\b", re.I)
# Do not carry a negation/modal across coordination or a sentence boundary.
BOUNDARY = re.compile(r"(?<!\d)[.!?;,\n]|[.!?;,\n](?!\d)|\b(?:but|however|whereas|although|and)\b|(?<!not )\byet\b", re.I)
AMBIGUOUS = re.compile(
    r"\b(?:not\s+(?:not|unconfirmed|unproven|unstable|without|impossible|necessarily)"
    r"|no\s+lack\s+of|cannot\s+(?:rule\s+out|exclude|deny)|can't\s+(?:rule\s+out|exclude)"
    r"|not\s+ruled\s+out|less\s+than\s+unconfirmed|not\s+only|not\s+just)\b", re.I)
ABSENCE_BEFORE = re.compile(
    r"(?:\bno(?:\s+(?:credible|direct|current))?\s+(?:evidence\s+(?:of|for)\s+)?"
    r"|\bwithout\s+(?:evidence\s+(?:of|for)\s+)?"
    r"|\b(?:absence|lack)\s+of\s+(?:evidence\s+(?:of|for)\s+)?"
    r"|\b(?:not|never)\s+(?:yet\s+)?(?:been\s+|have\s+)?"
    r"|\bnone\s+(?:is|are|was|were)\s+"
    r"|\b(?:cannot|can't|do\s+not|does\s+not)\s+(?:claim|establish|confirm|guarantee)\s+"
    r")(?:any\s+|the\s+)?$", re.I)
ABSENCE_AFTER = re.compile(
    r"^\s*(?:(?:has|have)\s+not\s+been\s+(?:confirmed|proven|established)"
    r"|(?:is|are|remains?)\s+(?:not\s+(?:fully\s+|yet\s+)?(?:confirmed|proven|established)|unconfirmed))\b", re.I)
UNKNOWN_BEFORE = re.compile(
    r"\b(?:uncertainty\s+(?:in|about|regarding)(?:\s+(?:confirming|establishing))?|uncertain\s+about|unknown|unresolved)\s+(?:the\s+)?$", re.I)
UNKNOWN_AFTER = re.compile(r"^\s*(?:is|are|remains?)\s+(?:unknown|uncertain|unresolved|unverified)\b", re.I)
MODAL = re.compile(r"\b(?:may|might|could|possible|hypothesi[sz](?:e|ed)|predict(?:ed|ion)?|unverified)\b", re.I)
MODEL_NUMBER = re.compile(
    r"\bbulk modulus\s+(maximum|minimum|mean)\s+(?:is|was|equals)\s+"
    r"(?:approximately\s+|about\s+)?(\d+(?:\.\d+)?)\s*GPa\b", re.I)


def audit_prose(decision, payload):
    """Return deterministic, clause-local issues and auditable polarity traces.

    'review' is a blocking validation outcome, not a runtime human/fallback action.
    This function does not certify unexamined prose, numbers, or causal claims.
    """
    issues, traces = [], []
    fields = [("decision_rationale", decision.get("decision_rationale"))]
    for name in ("unverified_hypotheses", "identified_risks"):
        values = decision.get(name, [])
        if isinstance(values, list):
            fields.extend((f"{name}.{i}", text) for i, text in enumerate(values))
    for field, text in fields:
        if not isinstance(text, str):
            continue  # The unchanged schema checks report malformed fields.
        if ORACLE.search(text):
            issues.append("unsupported_or_forbidden_oracle_assertion")
            traces.append({"field": field, "clause": text, "polarity": "forbidden_oracle",
                           "issue": "unsupported_or_forbidden_oracle_assertion"})
        # A narrow supported positive model-fact form, not an exemption for
        # global stability. Bind statistic identity AND value to an exact cited
        # catalog entry. Preserve the independent legacy checks on every citation.
        for fact in MODEL_NUMBER.finditer(text):
            statistic, number = fact.groups()
            precision = len(number.partition(".")[2])
            supported = False
            for item in decision.get("observed_physical_evidence", []):
                if not isinstance(item, dict):
                    continue
                identity = item.get("evidence_id", "")
                if not isinstance(identity, str):
                    continue
                actual = payload.get("evidence_catalog", {}).get(identity)
                if (isinstance(identity, str) and identity.endswith(".bulk_modulus_gpa." + statistic.lower())
                        and type(actual) in (int, float) and item.get("value") == actual
                        and round(actual, precision) == float(number)):
                    supported = True
            issue = None if supported else "unsupported_positive_model_fact"
            traces.append({"field": field, "clause": fact.group(), "polarity": "positive_model_fact",
                           "issue": issue})
            if issue:
                issues.append(issue)
        for clause in BOUNDARY.split(text):
            for match in TARGET.finditer(clause):
                prefix, suffix = clause[:match.start()], clause[match.end():]
                target = match.group()
                issue = None
                if AMBIGUOUS.search(clause):
                    polarity, issue = "ambiguous_scope", "scientific_claim_requires_review"
                elif ABSENCE_BEFORE.search(prefix) or ABSENCE_AFTER.search(suffix):
                    # Denying confirmation is not asserting physical instability.
                    if re.search(r"thermodynamically|globally", target, re.I):
                        polarity, issue = "negative_property", "negative_property_claim_requires_review"
                    else:
                        polarity = "absence_of_confirmation"
                elif UNKNOWN_BEFORE.search(prefix) or UNKNOWN_AFTER.search(suffix):
                    polarity = "explicitly_unresolved"
                elif re.search(r"\b(?:thresholds?|criteria)\s+(?:for|of)\s*$", prefix, re.I):
                    polarity, issue = "ambiguous_criterion", "scientific_claim_requires_review"
                elif MODAL.search(prefix):
                    if field.startswith("unverified_hypotheses."):
                        polarity = "unverified_prediction"
                    elif field.startswith("identified_risks.") and re.search(r"\bnot\b", clause, re.I):
                        polarity = "explicitly_unverified_negative_risk"
                    else:
                        polarity, issue = "prediction_outside_hypotheses", "prediction_must_remain_unverified"
                elif re.search(r"\b(?:is|are|was|were)\s+not\s+stable\b", target, re.I):
                    polarity, issue = "negative_property", "negative_property_claim_requires_review"
                else:
                    # No evidence available to the CHGNet-only planner can turn
                    # an approximate local hull into confirmed/global stability.
                    polarity, issue = "positive_assertion", "unsupported_positive_stability_assertion"
                traces.append({"field": field, "clause": clause.strip(), "target": target,
                               "polarity": polarity, "issue": issue})
                if issue:
                    issues.append(issue)
    return {"version": VERSION, "issues": list(dict.fromkeys(issues)), "traces": traces,
            "scope": "bounded high-risk prose guard; not whole-response semantic certification"}
