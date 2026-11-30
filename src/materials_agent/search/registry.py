"""Persistent, model-specific first-qualifying structural-cluster accounting."""
from copy import deepcopy
from pathlib import Path
import json
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from .journal import save, digest


class StructuralRegistry:
    def __init__(self, path, matcher_config, backend):
        self.path = Path(path); self.matcher = StructureMatcher(**matcher_config)
        self.data = {'schema_version': 1, 'backend': backend, 'matcher': matcher_config,
                     'clusters': [], 'events': {}}
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            if self.data['backend'] != backend or self.data['matcher'] != matcher_config:
                raise ValueError('registry model or matching protocol changed')

    def register(self, event_id, structure, *, qualifying):
        """qualifying maps endpoint name to True/False/None, excluding uniqueness.

        First sighting and first qualifying sighting are different. An earlier
        failed-property sighting does not prevent a later qualifying discovery.
        """
        identity = digest({'structure': structure.as_dict(), 'qualifying': qualifying})
        if event_id in self.data['events']:
            old = self.data['events'][event_id]
            if old['input_sha256'] != identity: raise ValueError('registry event changed')
            return deepcopy(old)
        formula = structure.composition.reduced_formula
        cluster = next((c for c in self.data['clusters'] if c['reduced_formula'] == formula
                        and self.matcher.fit(structure, Structure.from_dict(c['structure']))), None)
        first = cluster is None
        if first:
            cluster = {'cluster_id': f"{self.data['backend']}-{len(self.data['clusters'])+1:04d}",
                       'reduced_formula': formula, 'structure': structure.as_dict(),
                       'first_seen': event_id, 'discovery_credit': {}, 'potential_first': None}
            self.data['clusters'].append(cluster)
        credits = {}
        for endpoint, value in qualifying.items():
            credits[endpoint] = value is True and endpoint not in cluster['discovery_credit']
            if credits[endpoint]: cluster['discovery_credit'][endpoint] = event_id
        # Potential conservative hits are counted once per structural cluster.
        potential = qualifying.get('conservative') is None and cluster['potential_first'] is None
        if potential: cluster['potential_first'] = event_id
        result = {'input_sha256': identity, 'cluster_id': cluster['cluster_id'],
                  'first_seen': cluster['first_seen'], 'structurally_first': first,
                  'discovery_credit': credits, 'first_unresolved_potential': potential,
                  'qualifying': qualifying}
        self.data['events'][event_id] = result
        save(self.path, self.data)
        return deepcopy(result)
