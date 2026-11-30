"""Configurable elemental constraints for the S.U.N.P. benchmark."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


# Defaults are an explicit policy, not a claim that excluded elements cannot
# form useful materials. Projects can replace either set in a JSON config.
DEFAULT_FORBIDDEN_ELEMENTS = frozenset(
    # Precious metals (common strict-cost / critical-element exclusion).
    "Ru Rh Pd Ag Os Ir Pt Au".split()
    # Rare earths, including Sc and Y under the broad project convention.
    + "Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu".split()
    # Selected toxic elements and radioactive elements.
    + "Be As Cd Hg Tl Pb Tc Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
)


@dataclass(frozen=True)
class ElementConstraintConfig:
    forbidden_elements: frozenset[str] = DEFAULT_FORBIDDEN_ELEMENTS
    allowed_elements: frozenset[str] | None = None

    @classmethod
    def from_mapping(cls, value: dict | None = None) -> "ElementConstraintConfig":
        value = value or {}
        forbidden = frozenset(value.get("forbidden_elements", DEFAULT_FORBIDDEN_ELEMENTS))
        allowed = value.get("allowed_elements")
        allowed = None if allowed is None else frozenset(allowed)
        return cls(forbidden, allowed)


def check_elements(elements: Iterable[str], config: ElementConstraintConfig | None = None) -> dict:
    """Return an auditable pass/fail record for element symbols."""
    config = config or ElementConstraintConfig()
    present = frozenset(str(symbol) for symbol in elements)
    # Reject malformed symbols instead of silently interpreting them.
    from pymatgen.core import Element
    invalid = sorted(symbol for symbol in present if symbol not in Element.__members__)
    forbidden = sorted(present & config.forbidden_elements)
    outside_allowlist = sorted(present - config.allowed_elements) if config.allowed_elements is not None else []
    passed = not invalid and not forbidden and not outside_allowlist
    failures = []
    if invalid:
        failures.append("invalid element symbols: " + ", ".join(invalid))
    if forbidden:
        failures.append("forbidden elements present: " + ", ".join(forbidden))
    if outside_allowlist:
        failures.append("elements outside allowlist: " + ", ".join(outside_allowlist))
    return {
        "elemental_constraint_pass": passed,
        "forbidden_elements": forbidden,
        "failure_reason": "; ".join(failures) or None,
        "elements_outside_allowlist": outside_allowlist,
        "invalid_elements": invalid,
    }


def prescreen_structures(candidates, element_getter, config: ElementConstraintConfig | None = None):
    """Split candidate records before expensive property evaluation.

    `element_getter(candidate)` must return the candidate's element symbols;
    the input objects are passed through unchanged for ID/provenance safety.
    """
    accepted, excluded = [], []
    for candidate in candidates:
        result = check_elements(element_getter(candidate), config)
        record = {"candidate": candidate, **result}
        (accepted if result["elemental_constraint_pass"] else excluded).append(record)
    return accepted, excluded
