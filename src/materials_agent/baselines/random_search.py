"""Seeded uniform selection, independent of chemistry and physics feedback."""
import hashlib
import random

from materials_agent.contracts import Action, State


class RandomPlanner:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.last_rationale = ''

    def select_action(self, state: State) -> Action:
        seen = {o.candidate_id for o in state.history}
        available = sorted(c.candidate_id for c in state.candidates if c.candidate_id not in seen)
        if state.remaining_relaxations <= 0 or not available:
            return Action('stop')
        # A fresh PRNG per attempt permits replay from State without mutable RNG state.
        payload = f'{self.seed}|{len(state.history)}'.encode()
        rng = random.Random(int.from_bytes(hashlib.sha256(payload).digest(), 'big'))
        self.last_rationale = 'Uniform random choice among unevaluated candidates; no physics ranking.'
        return Action('relax', rng.choice(available))
