"""Pre-purchase measurements only. Packing is a structural proxy, not a modulus prediction."""
from dataclasses import dataclass
from functools import lru_cache
from math import dist, isfinite, inf
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

@lru_cache(maxsize=8192)
def geometry(path, expected):
    from materials_agent.search.crn_pool import sha
    path = Path(path)
    if sha(path) != expected:
        raise ValueError("input_identity_mismatch")
    s = Structure.from_file(path)
    length = (s.volume / len(s)) ** (1/3)
    # Normalized nearest-neighbour quantiles and per-site volume distinguish geometries
    # without treating a CIF serialization hash as structural distance.
    distances = s.distance_matrix.copy()
    np.fill_diagonal(distances, min(s.lattice.abc))
    nearest = np.min(distances, axis=1)
    features = [float(q/length) for q in np.quantile(nearest, [0,.25,.5,.75,1])]
    features += [float(np.log(length))]
    return len(s)/s.volume, tuple(features)

@dataclass(frozen=True)
class Feature:
    cid: str
    formula: str
    system: str
    composition: tuple
    packing: float
    shape: tuple
    hull: float | None
    force: float | None
    baseline: float | None

    @classmethod
    def from_candidate(cls,c,descriptor):
        spe=c.get("spe") or {}
        def value(name):
            x=spe.get(name)
            return x if spe.get("spe_status")=="success" and x is not None and isfinite(x) else None
        amounts=c["canonical_composition"]
        fractions=tuple(sorted((k,v/sum(amounts.values())) for k,v in amounts.items()))
        return cls(c["candidate_id"],c["formula"],c["chemical_system"],fractions,*descriptor,
                   value("spe_signed_hull_distance_ev_atom"),value("spe_max_force_ev_ang"),value("funnel_score"))

def separation(f,used):
    if not used:
        return 0.,0.
    def composition_distance(other):
        a,b=dict(f.composition),dict(other.composition)
        return sum(abs(a.get(k,0)-b.get(k,0)) for k in a.keys()|b.keys())
    return min(map(composition_distance,used)),min(dist(f.shape,u.shape) for u in used)

def rank(features, policy, used=()):
    """Stable front peeling; compare unpurchased items to the same already-purchased set."""
    if policy=="original":
        return sorted(features,key=lambda f:(f.baseline is None,f.baseline if f.baseline is not None else inf,f.cid))
    if policy=="stability":
        return sorted(features,key=lambda f:(f.hull is None,f.hull if f.hull is not None else inf,f.force if f.force is not None else inf,f.cid))
    if policy!="pareto":
        raise ValueError("unknown_policy")
    active={f.cid:f for f in features if f.hull is not None and f.force is not None}
    missing=[f for f in features if f.cid not in active]
    def vector(f):
        return f.hull,f.force,-f.packing
    def dominates(a,b):
        return a!=b and all(x<=y for x,y in zip(a,b))
    def tie(f):
        comp,shape=separation(f,used)
        return -comp,-shape,f.hull if f.hull is not None else inf,f.cid
    output=[]
    while active:
        vectors={k:vector(f) for k,f in active.items()}
        front=[f for k,f in active.items() if not any(dominates(v,vectors[k]) for v in vectors.values())]
        output.extend(sorted(front,key=tie))
        for f in front:
            del active[f.cid]
    return output+sorted(missing,key=tie)

