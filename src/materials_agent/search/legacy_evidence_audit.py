"""Read-only triage of legacy prose. Not an execution/admission validator.

Recognize a narrow set of scientifically meaningful clauses; REVIEW is an
abstention. Do not carry a negation or a hedge across a clause boundary.
"""
import re

from .evidence_v2 import Outcome, issue

STABILITY = r"(?:confirmed (?:as )?(?:thermodynamic stability|(?:thermodynamically )?stable(?: near-hull)?)|(?:thermodynamic )?stability)"
SUBJECT = r"(?:of (?:these |the )?candidates|candidates?|(?:high bulk modulus )?candidates in [A-Z](?:[a-z]?-[A-Z][a-z]?)+)"
ABSENCE = (
    rf"(?:none(?: {SUBJECT})?|no (?:[a-z-]+ )?candidates?(?: in [A-Z][a-z]?(?:-[A-Z][a-z]?)+)?) "
    rf"(?:(?:have|has|are|is|were) )?{STABILITY}",
    rf"(?:no|lack of|absence of) confirmed thermodynamic stability",
    rf"(?:thermodynamic )?stability (?:of .*? )?(?:has not been|is not(?: yet| fully)?|remains) (?:confirmed|unconfirmed|unknown|unresolved)",
    rf"(?:high bulk modulus|a (?:small|low) hull distance(?: lower bound)?) (?:does not|cannot) (?:guarantee|confirm) thermodynamic stability",
    rf"{SUBJECT} (?:are|is) not confirmed (?:as )?(?:thermodynamically )?stable",
)
AMBIGUOUS = r"\b(?:not not|not all|not only|not unconfirmed|not without|cannot rule out|not necessarily)\b"
POSITIVE = r"\b(?:confirmed thermodynamic stability|(?:is|are|has been|were) (?:thermodynamically )?stable|confirmed as stable|proven stability)\b"
PREDICTIVE = r"\b(?:may|might|could) (?:not )?(?:be(?:come)?|remain) (?:thermodynamically )?stable\b"
CUTOFF = r"\bthreshold for confirmed (?:thermodynamic )?stability\b"


def clauses(text):
    return [p.strip() for p in re.split(
        r";|(?<!\d)\.(?=\s|$)|\.(?=\s+[A-Z])|(?:,\s*|\s+)(?:but|however|and(?= (?:the|this|another|a second|all|none|no|it|they)\b))\s+",
        text, flags=re.I) if p.strip()]


def polarity(text, allow_hypothesis=False):
    """Find stability errors without treating absence of confirmation as instability."""
    notes = []
    for span in clauses(text):
        if re.search(CUTOFF, span, re.I):
            notes.append((Outcome.REJECT, issue("unsupported_stability_criterion", span,
                                                "Call this the local-hull cutoff, not proof of stability.")))
            continue
        if re.search(AMBIGUOUS, span, re.I) and re.search(r"stabl|stabil", span, re.I):
            notes.append((Outcome.REVIEW, issue("ambiguous_negation", span,
                                                "State the uncertainty explicitly without double negation.")))
            continue
        remainder, limited = span, False
        for pattern in ABSENCE:
            remainder, hits = re.subn(rf"\b(?:{pattern})\b", "", remainder, flags=re.I)
            limited |= bool(hits)
        if re.search(POSITIVE, remainder, re.I):
            notes.append((Outcome.REJECT, issue("unsupported_positive_stability_assertion", span,
                                                "Remove the assertion of confirmed stability.")))
        elif re.search(r"\b(?:is|are) not (?:thermodynamically )?stable\b", remainder, re.I):
            notes.append((Outcome.REJECT, issue("unsupported_negative_stability_assertion", span,
                                                "Absence of confirmation does not prove instability.")))
        elif re.search(PREDICTIVE, remainder, re.I) and not allow_hypothesis:
            notes.append((Outcome.REVIEW, issue("prediction_requires_hypothesis", span,
                                                "Separate unverified possibilities from observed claims.")))
        elif limited:
            notes.append((Outcome.PASS, issue("absence_of_confirmation", span,
                                              "Preserve the distinction between absent confirmation and instability.")))
    return notes
