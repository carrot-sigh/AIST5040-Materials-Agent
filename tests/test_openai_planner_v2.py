import json
import types

from materials_agent.agent.mock_evaluator import MockPhysicsEvaluator
from materials_agent.agent.mock_experiment import synthetic_pool
from materials_agent.agent.openai_planner import PlannerConfig
from materials_agent.agent.openai_planner_v2 import OpenAIPlannerV2
from materials_agent.agent.openai_v2_experiment import run_v2_experiment
from materials_agent.agent.prompts_v2 import ACTION_SCHEMA_V2, SYSTEM_PROMPT_V2
from materials_agent.agent.prompts_v2 import prompt_v2
from materials_agent.agent.runtime import RunConfig
from materials_agent.contracts import Action, Candidate, Observation, State


class Response:
    def __init__(self, payload):
        self.output_text = json.dumps(payload)
        self.id = 'v2-response'
        self._request_id = 'v2-request'
        self.model = 'mock-v2'
        self.status = 'completed'
        self.usage = types.SimpleNamespace(input_tokens=20, output_tokens=10, total_tokens=30)


class FakeResponses:
    def __init__(self, choose):
        self.choose = choose
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        selected, reflection, mode = self.choose(json.loads(kwargs['input']))
        return Response({
            'action_type': 'relax', 'candidate_id': selected,
            'justification': 'Selected to test the V2 decision protocol.',
            'decision_mode': mode, 'feedback_reflection': reflection,
            'uncertainty': 'Sparse observations; this is a relaxation proxy only.',
        })


class FakeClient:
    def __init__(self, choose):
        self.responses = FakeResponses(choose)


def make_state(history=()):
    candidates = [Candidate(
        f'candidate-{i}', f'Li{i + 1}FeO2', f'private/{i}.cif',
        initial_max_force_ev_ang=force,
        features={
            'structure_feature_version': 'geometry-v1', 'num_atoms': 4 + i,
            'num_elements': 3, 'volume_angstrom3': 20.0 + i,
            'density_g_cm3': 2.0 + i,
            'element_fractions': {'Li': 0.2 + i * 0.01, 'Fe': 0.2, 'O': 0.6 - i * 0.01},
            'lattice_parameters': {'a_angstrom': 3.0 + i, 'b_angstrom': 3.2, 'c_angstrom': 4.0,
                                   'alpha_degree': 90, 'beta_degree': 90, 'gamma_degree': 90},
        },
    ) for i, force in enumerate((0.001, 0.05, 0.3))]
    return State(candidates, list(history), 8 - len(history))


def test_v2_schema_prompt_and_decision_details():
    current = make_state()
    chosen = current.candidates[1].candidate_id
    client = FakeClient(lambda _payload: (chosen, 'No observations yet; explore a different force range.', 'explore'))
    planner = OpenAIPlannerV2(PlannerConfig('mock-v2'), client=client)
    action = planner.select_action(current)
    assert action == Action('relax', chosen)
    call = client.responses.calls[0]
    assert call['instructions'] == SYSTEM_PROMPT_V2
    assert call['text']['format']['schema']['required'] == ACTION_SCHEMA_V2['required']
    assert call['text']['format']['schema']['properties']['candidate_id']['enum'] == [
        c.candidate_id for c in current.candidates
    ] + [None]
    assert 'do not' in SYSTEM_PROMPT_V2.lower() and 'explore' in SYSTEM_PROMPT_V2.lower()
    assert planner.last_decision_details['decision_mode'] == 'explore'
    assert 'No observations yet' in planner.last_rationale
    assert 'private/' not in call['input']
    assert 'geometry-v1' in call['input']
    assert 'initial_max_force_ev_ang' in call['input']


def test_v2_does_not_require_fixed_force_rank_overlap():
    current = make_state()
    fixed_force_pick = min(current.candidates, key=lambda c: c.initial_max_force_ev_ang)
    selected = current.candidates[2].candidate_id
    assert selected != fixed_force_pick.candidate_id
    client = FakeClient(lambda _payload: (selected, 'Initial forces alone are insufficient; explore.', 'explore'))
    planner = OpenAIPlannerV2(PlannerConfig('mock-v2'), client=client)
    assert planner.select_action(current).candidate_id == selected


def test_v2_changed_history_is_visible_and_changes_replay_decision():
    pool = make_state().candidates
    first_history = [Observation(pool[0].candidate_id, 'converged', -2.0, 0.01, 1.0)]
    changed_history = [Observation(pool[0].candidate_id, 'failed', None, None, 1.0, 'synthetic failure')]

    def response_for(payload):
        prior = payload['completed_observations'][0]
        if prior['status'] == 'failed':
            return pool[2].candidate_id, 'The only prior trial failed; avoid overgeneralizing and explore another region.', 'explore'
        return pool[1].candidate_id, 'The prior trial converged; test a related point cautiously.', 'exploit'

    planner_a = OpenAIPlannerV2(PlannerConfig('mock-v2'), client=FakeClient(response_for))
    planner_b = OpenAIPlannerV2(PlannerConfig('mock-v2'), client=FakeClient(response_for))
    action_a = planner_a.select_action(State(pool, first_history, 7))
    action_b = planner_b.select_action(State(pool, changed_history, 7))
    assert action_a.candidate_id == pool[1].candidate_id
    assert action_b.candidate_id == pool[2].candidate_id
    assert action_a != action_b
    assert planner_a.last_decision_details['decision_mode'] == 'exploit'
    assert planner_b.last_decision_details['decision_mode'] == 'explore'


def test_v2_mock_eight_round_run_records_reflection_and_keeps_budget(tmp_path):
    pool = synthetic_pool()

    def choose(payload):
        # Deliberately sample from the end of the currently available list, not
        # from a fixed initial-force ranking; the history changes each request.
        selected = payload['available_candidates'][-1]['candidate_id']
        history_count = len(payload['completed_observations'])
        mode = 'explore' if history_count % 2 == 0 else 'balanced'
        return selected, f'Replay reflection over {history_count} previous outcomes.', mode

    client = FakeClient(choose)
    output = tmp_path / 'v2-run'
    summary = run_v2_experiment(
        pool, MockPhysicsEvaluator(seed=42), RunConfig(output, seed=42),
        planner_config=PlannerConfig('mock-v2'), client=client,
    )
    assert summary['relaxation_attempts'] == 8
    assert summary['remaining_relaxations'] == 0
    records = [json.loads(line) for line in (output / 'api_requests.jsonl').read_text().splitlines()]
    assert [r['history_count'] for r in records] == list(range(8))
    assert all(r['decision_details']['feedback_reflection'] for r in records)
    assert len({r['action']['candidate_id'] for r in records}) == 8
    assert json.loads((output / 'api_usage.json').read_text())['accepted_count'] == 8


def test_ablation_switches_change_only_their_intended_channel():
    full_prompt = prompt_v2(exploration_enabled=True)
    no_exploration = prompt_v2(exploration_enabled=False)
    assert 'Choose exactly one available candidate' in no_exploration
    assert 'Do not add an exploration or diversity bonus' in no_exploration
    assert full_prompt.replace(
        '2. EXPLORE/EXPLOIT:', '2. EXPLOIT ONLY:', 1
    ).split('3. DECIDE:')[1] == no_exploration.split('3. DECIDE:')[1]

    history = [Observation('candidate-0', 'converged', -1.5, 0.01, 1.0)]
    state_with_history = State(make_state().candidates, history, 7)
    selected = 'candidate-1'
    payloads = []

    def choose(payload):
        payloads.append(payload)
        return selected, 'Use the available observations cautiously.', 'balanced'

    planner = OpenAIPlannerV2(
        PlannerConfig('mock-v2'), client=FakeClient(choose), feedback_enabled=False,
        exploration_enabled=False,
    )
    planner.select_action(state_with_history)
    assert payloads[0]['completed_observations'] == []
    assert [c['candidate_id'] for c in payloads[0]['available_candidates']] == [
        'candidate-1', 'candidate-2'
    ]
    assert payloads[0]['remaining_relaxations'] == 7
    assert all('features' in c and 'initial_max_force_ev_ang' in c
               for c in payloads[0]['available_candidates'])
    schema = planner.client.responses.calls[0]['text']['format']['schema']
    assert schema['properties']['decision_mode']['enum'] == ['exploit', 'balanced']
