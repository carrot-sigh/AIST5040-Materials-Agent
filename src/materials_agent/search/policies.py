"""Minimal compatible policies; no baseline experiments are launched here."""
import random
import numpy as np


class RandomSystem:
    def __init__(self, seed=44): self.seed = seed
    def select_system(self, payload):
        rng = random.Random(self.seed + len(payload['previous_selected_chemical_systems']))
        return {'selected_chemical_system': rng.choice(payload['allowed_action_pool']), 'decision_source': 'random_system'}


class MatterGenDirect:
    def __init__(self, system): self.system = system
    def select_system(self, payload):
        if self.system not in payload['allowed_action_pool']: raise ValueError('system outside action pool')
        return {'selected_chemical_system': self.system, 'decision_source': 'direct'}


class GPTOneShot:
    def __init__(self, planner): self.planner = planner; self.decision = None
    def select_system(self, payload):
        if self.decision is None: self.decision = self.planner.select_system(payload)
        if self.decision['selected_chemical_system'] not in payload['allowed_action_pool']: raise ValueError('changed action pool')
        return dict(self.decision)


class LinUCB:
    """Small disjoint linear UCB on intercept + round fraction, observed rewards only."""
    def __init__(self, alpha=1.): self.alpha = alpha
    def select_system(self, payload):
        actions = payload['allowed_action_pool']; history = payload.get('round_summaries', [])
        x = np.array([1., len(history)/4.])
        scores = []
        for action in actions:
            a = np.eye(2); b = np.zeros(2)
            for i, row in enumerate(history):
                if row['chemical_system'] == action:
                    z = np.array([1., i/4.]); a += np.outer(z, z); b += row['mean_reward']*z
            inv = np.linalg.inv(a)
            scores.append(float(x @ inv @ b + self.alpha*np.sqrt(x @ inv @ x)))
        return {'selected_chemical_system': actions[int(np.argmax(scores))], 'decision_source': 'linucb'}
