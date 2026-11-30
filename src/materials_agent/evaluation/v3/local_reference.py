"""Local reference extraction; DFT metadata is provenance, never ML hull energy."""
from itertools import combinations
from hashlib import sha256
import json
import math

from pymatgen.core import Element

REFERENCE_VERSION = '5244495dd9a979ff71abc7548a0b14b9deb0069a'


def provenance_metadata(value):
    """Retain NaN/Inf metadata explicitly as strings in strict JSON, never as zero."""
    if isinstance(value, dict):
        return {k: provenance_metadata(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [provenance_metadata(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {'nonfinite_metadata': repr(value)}
    return value


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def subsystems(elements):
    symbols = sorted(set(elements.split('-') if isinstance(elements, str) else elements))
    if not symbols or any(s not in Element.__members__ for s in symbols):
        raise ValueError('nonempty valid element symbols required')
    return ['-'.join(c) for size in range(1, len(symbols)+1) for c in combinations(symbols, size)]


def structure_identity(structure):
    # Exact decorated structure identity, independent of incidental structure properties.
    return digest({'species': [str(s.species) for s in structure],
                   'lattice': structure.lattice.matrix.tolist(),
                   'fractional_coordinates': structure.frac_coords.tolist()})


def extract_reference(reference, elements, *, version=REFERENCE_VERSION, allowed_elements=None):
    systems = subsystems(elements)
    symbols = systems[0:len(set(elements.split('-') if isinstance(elements, str) else elements))]
    if allowed_elements is not None and not set(symbols) <= set(allowed_elements):
        raise ValueError('requested chemical system violates configured allowed elements')
    records, by_hash, counts = [], {}, {}
    for system in systems:
        entries = list(reference.entries_by_chemsys.get(system, []))
        counts[system] = len(entries)
        for index, entry in enumerate(sorted(entries, key=lambda e: (str(e.entry_id), structure_identity(e.structure)))):
            sh = structure_identity(entry.structure)
            provenance = {'entry_id': str(entry.entry_id), 'chemical_system': system,
                          'uncorrected_total_energy_ev': float(entry.uncorrected_energy),
                          'corrected_dft_total_energy_ev': float(entry.energy),
                          'energy_adjustments': provenance_metadata([a.as_dict() for a in entry.energy_adjustments]),
                          'parameters': provenance_metadata(entry.parameters), 'data': provenance_metadata(entry.data)}
            if sh in by_hash:
                by_hash[sh]['provenance'].append(provenance)
                continue
            record = {'reference_id': str(entry.entry_id), 'structure_sha256': sh,
                      'reference_version': version, 'chemical_system': system,
                      'reduced_formula': entry.composition.reduced_formula,
                      'structure': entry.structure.as_dict(),
                      'dft_total_energy_ev': float(entry.energy), 'provenance': [provenance]}
            by_hash[sh] = record
            records.append(record)
    missing = [symbol for symbol in symbols if counts.get(symbol, 0) == 0]
    coverage = {'subsystem_counts': counts, 'missing_subsystems': [s for s,n in counts.items() if not n],
                'missing_elemental_terminals': missing, 'raw_count': sum(counts.values()),
                'unique_exact_structure_count': len(records), 'deduplication': 'exact decorated geometry SHA256; all entry aliases retained',
                'reference_version': version, 'coverage_status': 'local_corpus_only_no_claim_of_global_completeness'}
    return records, coverage


def dft_nested_sets(records, cutoffs=(0.0, 0.1, 0.2)):
    from pymatgen.analysis.phase_diagram import PhaseDiagram, PDEntry
    from pymatgen.core import Structure
    entries = [PDEntry(Structure.from_dict(r['structure']).composition, r['dft_total_energy_ev'],
                       name=r['structure_sha256']) for r in records]
    pd = PhaseDiagram(entries)
    distances = {e.name: float(pd.get_e_above_hull(e)) for e in entries}
    # Elemental polymorphs are deliberately retained at every cutoff.
    sets = {str(c): [r['structure_sha256'] for r,e in zip(records,entries)
                    if e.is_element or distances[e.name] <= c+1e-8] for c in cutoffs}
    sets['expanded_all'] = [r['structure_sha256'] for r in records]
    return sets, distances
