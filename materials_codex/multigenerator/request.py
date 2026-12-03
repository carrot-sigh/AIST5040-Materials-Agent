"""Compile explicit research clauses. Ambiguous or unsupported clauses require clarification."""
import re
from pymatgen.core import Composition,Element
from .contracts import Limits,Objective

def compile_request(text,limits):
    """One clause per semicolon. Numeric thresholds keep the original strict inequalities."""
    data={"include":[],"exclude":[],"limits":limits}
    seen=set()
    def assign(name,value):
        if name in seen:raise ValueError("duplicate_request_clause:"+name)
        seen.add(name);data[name]=value
    for raw in text.strip().rstrip(".").split(";"):
        clause=raw.strip()
        m=re.fullmatch(r"(allow systems|require elements|exclude elements)\s+(.+)",clause,re.I)
        if m:
            value=re.split(r"\s*(?:,|\band\b)\s*",m[2].strip())
            key={"allow systems":"systems","require elements":"include","exclude elements":"exclude"}[m[1].lower()]
            if key!="systems" and not all(Element.is_valid_symbol(v) for v in value):raise ValueError("invalid_element")
            assign(key,value);continue
        m=re.fullmatch(r"exact composition\s+([A-Za-z0-9()]+)",clause,re.I)
        if m:
            Composition(m[1],strict=True);assign("exact_formula",m[1]);continue
        m=re.fullmatch(r"(?:EOS )?bulk modulus\s*>\s*(\d+(?:\.\d+)?)\s*(GPa|TPa)",clause,re.I)
        if m:
            assign("min_gpa",float(m[1])*(1000 if m[2].lower()=="tpa" else 1));continue
        m=re.fullmatch(r"(?:relaxed )?signed local hull\s*<\s*(-?\d+(?:\.\d+)?)\s*eV/atom",clause,re.I)
        if m:
            assign("max_hull",float(m[1]));continue
        raise ValueError("uninterpreted_request_clause:"+clause)
    if "systems" not in data:raise ValueError("explicit_system_scope_required")
    return Objective.model_validate(data)

def assess(finding,objective):
    """Separate task qualification, backend trajectory credit, and absence of evidence."""
    if not finding or "discovery_credited" not in finding:return {"hull":"unknown","stiffness":"unknown","qualified":None,"credit":None}
    h=finding["relaxed_hull"]["value"];k=finding["bulk_modulus"]["value"]
    hv=None if h is None else h<objective.max_hull
    kv=None if k is None else k>objective.min_gpa
    tests=[hv,kv]+[{"pass":True,"fail":False,"unknown":None}[finding["criteria"][name]] for name in ("element","novel","unique")]
    return {"hull":"unknown" if hv is None else "pass" if hv else "fail","stiffness":"unknown" if kv is None else "pass" if kv else "fail",
            "qualified":False if False in tests else None if None in tests else True,"credit":finding["discovery_credited"]}

