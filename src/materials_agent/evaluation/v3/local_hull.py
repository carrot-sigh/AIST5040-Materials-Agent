"""Model-specific reference-only convex hulls with traceable atom-fraction decomposition."""
import math

from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition

from .local_reference import digest


def classify_sunp(components):
    """Conclusive false dominates unknown; unresolved only if a hit is still possible."""
    if not components or any(v is not True and v is not False and v is not None for v in components.values()):
        raise ValueError('nonempty boolean-or-null constraint results required')
    if any(v is False for v in components.values()):
        return {'status': 'non_hit', 'sunp': False, 'rejections': [k for k,v in components.items() if v is False]}
    if any(v is None for v in components.values()):
        return {'status': 'unresolved', 'sunp': None, 'missing': [k for k,v in components.items() if v is None]}
    return {'status': 'hit', 'sunp': True, 'rejections': []}


def summarize_sunp(rows):
    hits = sum(r['status'] == 'hit' for r in rows)
    unresolved = sum(r['status'] == 'unresolved' for r in rows)
    return {'confirmed_hits': hits, 'non_hits': sum(r['status'] == 'non_hit' for r in rows),
            'unresolved_candidates': unresolved, 'sunp_count': None if unresolved else hits}


def evaluate_local_hull(records, candidate, *, requested_elements, coverage=None, allowed_step_limits=None):
    """All energies are raw totals from one exact calculator/relaxation identity."""
    coverage = coverage or {}
    valid = [r for r in records if r.get('status') == 'success']
    if any(any(key not in r for key in ('composition','total_energy_ev','calculation_identity','cache_key','source_id'))
           for r in valid + ([candidate] if candidate.get('status') == 'success' else [])):
        return {'valid': False, 'signed_reference_hull_distance_ev_atom': None,
                'energy_above_hull_ev_atom': None, 'decomposition': None,
                'error': 'incomplete successful calculation record', 'approximate': True}
    if any(not isinstance(r['total_energy_ev'], (int, float)) or not math.isfinite(r['total_energy_ev'])
           for r in valid + ([candidate] if candidate.get('status') == 'success' else [])):
        return {'valid': False, 'signed_reference_hull_distance_ev_atom': None,
                'energy_above_hull_ev_atom': None, 'decomposition': None,
                'error': 'nonfinite or missing total energy', 'approximate': True}
    elements = set(requested_elements)
    available = {next(iter(Composition(r['composition']).elements)).symbol for r in valid
                 if Composition(r['composition']).is_element}
    missing = sorted(elements - available)
    result = {'valid': False, 'signed_reference_hull_distance_ev_atom': None,
              'energy_above_hull_ev_atom': None, 'decomposition': None,
              'coefficient_convention': 'atom fractions summing to 1; entry formula units per candidate cell also provided',
              'missing_elemental_terminals': missing, 'failed_or_missing_references': len(records)-len(valid),
              'coverage': coverage, 'approximate': True,
              'reference_hull_version': digest(sorted(
                  ({k: r.get(k) for k in ('cache_key', 'status', 'total_energy_ev', 'composition', 'reference_version')}
                   for r in records), key=lambda r: str(r['cache_key'])))}
    if missing:
        result['error'] = 'missing or failed elemental terminal reference calculations'
        return result
    if candidate.get('status') != 'success':
        result['error'] = 'candidate calculation missing, nonfinite, or unconverged'
        return result
    all_used = valid + [candidate]
    # A bounded retry may increase only the optimization stopping cap. Preserve
    # the actual identity in every record; never normalize forces/models/filters.
    from copy import deepcopy
    identities = set()
    for record in all_used:
        identity = deepcopy(record['calculation_identity'])
        if allowed_step_limits is not None:
            relaxation = identity.get('relaxation', {})
            if relaxation.get('max_ionic_steps') not in allowed_step_limits:
                result['error'] = 'unapproved optimization step limit'
                return result
            relaxation.pop('max_ionic_steps')
        identities.add(digest(identity))
    if allowed_step_limits is not None:
        result['allowed_convergence_step_limits'] = list(allowed_step_limits)
    if len(identities) != 1:
        result['error'] = 'incompatible model/checkpoint/relaxation energy conventions'
        return result
    if len({r.get('reference_version') for r in all_used}) != 1:
        result['error'] = 'incompatible reference dataset versions'
        return result
    if any(not math.isfinite(r['total_energy_ev']) for r in all_used):
        result['error'] = 'nonfinite total energy'
        return result
    if not set(e.symbol for e in Composition(candidate['composition']).elements) <= elements:
        result['error'] = 'candidate outside requested reference coverage'
        return result
    if any(not set(e.symbol for e in Composition(r['composition']).elements) <= elements for r in valid):
        result['error'] = 'reference outside requested chemical system'
        return result
    entries = [PDEntry(r['composition'], r['total_energy_ev'], name=r['cache_key']) for r in valid]
    pd = PhaseDiagram(entries)
    entry = PDEntry(candidate['composition'], candidate['total_energy_ev'])
    decomposition, signed = pd.get_decomp_and_e_above_hull(entry, allow_negative=True, check_stable=False)
    by_key = {r['cache_key']: r for r in valid}
    result.update(valid=True, signed_reference_hull_distance_ev_atom=float(signed),
                  energy_above_hull_ev_atom=max(0.0, float(signed)),
                  below_reference_hull=bool(signed < -1e-8),
                  decomposition=[{'reference_id': by_key[e.name]['source_id'], 'cache_key': e.name,
                                  'formula': e.composition.formula, 'atomic_fraction': float(weight),
                                  'formula_units_per_candidate_cell': float(weight*entry.composition.num_atoms/e.composition.num_atoms)}
                                 for e,weight in decomposition.items()],
                  model_stable_reference_ids=sorted(by_key[e.name]['source_id'] for e in pd.stable_entries),
                  coverage_status='incomplete_computation' if len(valid)!=len(records) else
                                  'missing_subsystems' if coverage.get('missing_subsystems') else 'evaluated_selected_local_reference_set',
                  error=None)
    return result
