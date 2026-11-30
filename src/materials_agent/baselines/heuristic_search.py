"""Distance-kernel adaptive relaxation-success proxy, without stability labels."""
from hashlib import sha256
from math import exp, isfinite, sqrt
from statistics import median

from materials_agent.contracts import Action, State


class ClassicalAdaptivePlanner:
    def __init__(self, seed=42, exploration=0.5):
        if not isfinite(exploration) or exploration < 0:
            raise ValueError('exploration must be finite and non-negative')
        self.seed, self.exploration = seed, exploration
        self.last_rationale = ''
        self.last_scores = {}

    def _tie(self, candidate_id):
        return sha256(f'{self.seed}|{candidate_id}'.encode()).hexdigest()

    @staticmethod
    def _features(candidate):
        from pymatgen.core import Composition
        features = candidate.features
        fractions = features.get('element_fractions')
        if fractions is None:
            # Formula is always public; do not open candidate CIF files.
            amounts = Composition(candidate.formula).get_el_amt_dict()
            total = sum(amounts.values())
            fractions = {key: value/total for key, value in amounts.items()}
        values = {f'element:{key}': float(value) for key, value in fractions.items()}
        for name in ('num_atoms', 'num_elements', 'volume_angstrom3', 'density_g_cm3'):
            if name in features:
                values[name] = float(features[name])
        for name, value in features.get('lattice_parameters', {}).items():
            values['lattice:' + name] = float(value)
        if candidate.initial_max_force_ev_ang is not None:
            values['initial_force'] = candidate.initial_max_force_ev_ang
        return values

    @staticmethod
    def _quality(observation):
        if observation.status == 'failed':
            return -1.0
        force = observation.final_max_force_ev_ang
        if observation.status == 'converged':
            return 1.0 if force is None else 1 / (1 + force / 0.05)
        return -0.25 if force is None else -0.25 - 0.75 * force / (0.05 + force)

    def select_action(self, state: State) -> Action:
        seen = {o.candidate_id for o in state.history}
        available = [c for c in state.candidates if c.candidate_id not in seen]
        if not available or state.remaining_relaxations <= 0:
            return Action('stop')
        if not state.history:
            chosen = max(available, key=lambda c: self._tie(c.candidate_id))
            self.last_rationale = 'Seeded cold start; no observed physics yet.'
            return Action('relax', chosen.candidate_id)
        raw = {c.candidate_id: self._features(c) for c in state.candidates}
        keys = sorted({key for values in raw.values() for key in values})
        vectors = {cid: [] for cid in raw}
        for key in keys:
            present = [values[key] for values in raw.values() if key in values]
            if not all(isfinite(v) for v in present):
                raise ValueError('nonfinite public descriptor')
            elemental = key.startswith('element:')
            fill = 0.0 if elemental else median(present)
            population = [values.get(key, fill) for values in raw.values()]
            low, high = min(population), max(population)
            scale = 1.0 if elemental else (high-low or 1.0)
            for cid, values in raw.items():
                vectors[cid].append((values.get(key, fill) - (0 if elemental else low))/scale)
                if not elemental:
                    vectors[cid].append(float(key not in values))
        def distance(a, b):
            x, y = vectors[a], vectors[b]
            return sqrt(sum((u-v)**2 for u, v in zip(x, y))/max(1, len(x)))
        scores = {}
        for c in available:
            distances = [distance(c.candidate_id, o.candidate_id) for o in state.history]
            weights = [exp(-4*d*d) for d in distances]
            proxy = sum(w*self._quality(o) for w, o in zip(weights, state.history))/(1+sum(weights))
            scores[c.candidate_id] = proxy + self.exploration * min(distances)
        self.last_scores = scores
        chosen = max(available, key=lambda c: (scores[c.candidate_id], self._tie(c.candidate_id)))
        self.last_rationale = (f'Updated distance-kernel relaxation-success proxy from {len(state.history)} attempts; '
                               f'exploration={self.exploration:g}, score={scores[chosen.candidate_id]:.6g}. '
                               'Convergence is not thermodynamic stability; energies are unused.')
        return Action('relax', chosen.candidate_id)
