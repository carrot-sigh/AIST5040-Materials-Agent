import json

from materials_agent.agent.mock_experiment import synthetic_pool
from materials_agent.agent.mock_evaluator import MockPhysicsEvaluator
from materials_agent.agent.runtime import RunConfig, run_agent
from materials_agent.baselines.random_search import RandomPlanner
from materials_agent.contracts import State


def test_random_replay_seed_budget_and_failures(tmp_path):
    sequences = []
    for index, seed in enumerate([42, 42, 43]):
        root = tmp_path / str(index)
        summary = run_agent(synthetic_pool(), RandomPlanner(seed), MockPhysicsEvaluator(), RunConfig(root))
        sequence = json.loads((root / 'selected_candidates.json').read_text())
        sequences.append(sequence)
        assert len({r['candidate_id'] for r in sequence}) == 8
        assert summary['relaxation_attempts'] == 8
    assert sequences[0] == sequences[1]
    assert sequences[0] != sequences[2]


def test_random_empty_and_exhausted():
    assert RandomPlanner().select_action(State([], [], 8)).action_type == 'stop'
    assert RandomPlanner().select_action(State(synthetic_pool(), [], 0)).action_type == 'stop'


def test_budget_32(tmp_path):
    result = run_agent(synthetic_pool(), RandomPlanner(), MockPhysicsEvaluator(),
                       RunConfig(tmp_path / 'run', relaxation_budget=32))
    assert result['relaxation_attempts'] == 32

from dataclasses import replace
import pytest
from materials_agent.baselines.heuristic_search import ClassicalAdaptivePlanner
from materials_agent.contracts import Candidate, Observation, validate_action
from materials_agent.agent.runtime import visible_candidate_pool, ScreeningCosts


def test_classical_feedback_changes_next_action():
    planner = ClassicalAdaptivePlanner(seed=42, exploration=0.1)
    pool = [Candidate(cid, 'Na', cid+'.cif') for cid in ('a', 'b', 'c')]
    first = planner.select_action(State(pool, [], 8)).candidate_id
    others = [c.candidate_id for c in pool if c.candidate_id != first]
    coordinates = {first: 1, others[0]: 1.01, others[1]: 10}
    pool = [replace(c, features={'num_atoms': coordinates[c.candidate_id]}) for c in pool]
    assert planner.select_action(State(pool, [], 8)).candidate_id == first
    good = Observation(first, 'converged', -5, 0.001, 0)
    bad = Observation(first, 'failed', None, None, 0, 'fixture')
    good_action = planner.select_action(State(pool, [good], 7))
    bad_action = planner.select_action(State(pool, [bad], 7))
    assert good_action.candidate_id == others[0]
    assert bad_action.candidate_id == others[1]


@pytest.mark.parametrize('planner_type', [RandomPlanner, ClassicalAdaptivePlanner])
def test_failure_attempts_and_deterministic_runtime(tmp_path, planner_type):
    class Failure:
        def relax(self, c):
            raise RuntimeError('fixture failure')
    sequences = []
    for i in range(2):
        root = tmp_path / str(i)
        summary = run_agent(synthetic_pool(), planner_type(42), Failure(), RunConfig(root))
        assert summary['relaxation_failures'] == summary['relaxation_attempts'] == 8
        sequences.append(json.loads((root/'selected_candidates.json').read_text()))
    assert sequences[0] == sequences[1]


@pytest.mark.parametrize('planner_type', [RandomPlanner, ClassicalAdaptivePlanner])
def test_visibility_missing_features_and_duplicate_prevention(tmp_path, planner_type):
    candidate = Candidate('a', 'NaCl', 'a.cif', initial_max_force_ev_ang=12,
                          features={'num_atoms': 2})
    config = RunConfig(tmp_path/'x')
    hidden = visible_candidate_pool([candidate], config)[0]
    assert hidden.features == {} and hidden.initial_max_force_ev_ang is None
    shown = visible_candidate_pool([candidate], replace(config, allow_structure_features=True,
                                     allow_initial_max_force=True))[0]
    assert shown.features == candidate.features and shown.initial_max_force_ev_ang == 12
    pool = [hidden, Candidate('b', 'LiF', 'b.cif')]
    planner = planner_type(42)
    first = planner.select_action(State(pool, [], 8))
    observation = Observation(first.candidate_id, 'failed', None, None, 0, 'fixture failure')
    state = State(pool, [observation], 7)
    action = planner.select_action(state)
    validate_action(state, action)
    assert action.candidate_id != first.candidate_id
    assert planner.select_action(State(pool, [observation], 0)).action_type == 'stop'
    assert planner.select_action(State([], [], 8)).action_type == 'stop'


def test_random_ignores_feedback_and_visible_features():
    pool = synthetic_pool()
    planner = RandomPlanner()
    first = planner.select_action(State(pool, [], 8))
    history = [Observation(first.candidate_id, 'converged', -1, 0.01, 0)]
    changed = [Observation(first.candidate_id, 'failed', None, None, 0, 'fixture failure')]
    assert planner.select_action(State(pool, history, 7)) == planner.select_action(State(pool, changed, 7))


def test_classical_ignores_energy_across_compositions():
    pool = synthetic_pool()
    planner = ClassicalAdaptivePlanner()
    first = planner.select_action(State(pool, [], 8))
    h = Observation(first.candidate_id, 'converged', -1, 0.01, 0)
    assert planner.select_action(State(pool, [h], 7)) == planner.select_action(State(pool, [replace(h, final_energy_ev_atom=-9999)], 7))
