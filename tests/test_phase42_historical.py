import pytest
from materials_agent.search.evidence_v2 import Outcome
from materials_agent.search.legacy_evidence_audit import polarity


# Permanent excerpts, not tied to the continued availability of run directories.
@pytest.mark.parametrize("text", [
    # Seed101 scalar_2 attempts 1 and 2.
    "Despite no confirmed thermodynamic stability (near-hull local pass rate 0%), the system has one operational hit indicating promising candidates near the hull.",
    "Despite no confirmed thermodynamic stability (near_hull_local pass rate 0.0), the system has one operational hit and a high auxiliary reward maximum, indicating potential near-hull novel candidates worth further exploration.",
    # Seed102 attempt02 scalar_2/1 and diagnostic_4/1,2.
    "Although no candidates have confirmed thermodynamic stability (near-hull pass rate is 0%), the presence of an operational hit and unresolved potential hit suggests promising near-hull candidates that merit further evaluation.",
    "Although none of these candidates have confirmed thermodynamic stability due to missing or incomplete reference calculations, some are classified as unresolved near-hull candidates with relatively low hull distance lower bounds (~0.047 eV/atom).",
    "No candidate in B-C-Ti has confirmed thermodynamic stability",
    "Several candidates in B-C-Ti are novel and unique, but none have confirmed thermodynamic stability due to missing or incomplete reference calculations",
    "showing bulk modulus values exceeding 200 GPa but none confirmed as stable near-hull due to missing or incomplete reference calculations",
    "High bulk modulus candidates in B-C-Ti are not confirmed stable",
])
def test_confirmed_historical_clause_false_positives(text):
    assert [outcome for outcome, _ in polarity(text)] == [Outcome.PASS]


@pytest.mark.parametrize(("text", "expected"), [
    ("No candidates have confirmed thermodynamic stability, but the second candidate is stable.",
     [Outcome.PASS, Outcome.REJECT]),
    ("Thermodynamic stability is not confirmed and the second candidate is stable.",
     [Outcome.PASS, Outcome.REJECT]),
    ("The candidate is not thermodynamically stable.", [Outcome.REJECT]),
    ("Not all candidates lack confirmed thermodynamic stability.", [Outcome.REVIEW]),
    ("We cannot rule out that it is not stable.", [Outcome.REVIEW]),
    ("The candidate is not without confirmed thermodynamic stability.", [Outcome.REVIEW]),
    ("The crystal may be thermodynamically stable.", [Outcome.REVIEW]),
    ("All B-C-Ti candidates with bulk modulus >200 GPa have signed hull distances above the threshold for confirmed stability.",
     [Outcome.REJECT]),
])
def test_uncertainty_and_independent_positive_assertions(text, expected):
    assert [outcome for outcome, _ in polarity(text)] == expected
