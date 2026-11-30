"""Versioned v1.1 planner: only the prose-polarity validator differs from v1."""
from copy import deepcopy
import json
import math
import os
import re
from time import perf_counter
from materials_agent.agent.openai_planner import OpenAIPlanner
from .journal import save, digest
from .semantic_polarity_v11 import audit_prose

PROMPT_VERSION = 'chemical-system-v3.1-evidence-1'
SYSTEM_PROMPT = '''You select one chemical system in a budget-controlled high-bulk-modulus discovery search.
Use only the supplied CHGNet evidence from this run. There is no historical pilot knowledge in this task.
A converged relaxation is not thermodynamic stability. Raw energies across compositions are not stability scores.
Operational S.U.N.P. is relative to a frozen approximate model-consistent hull. Conservative unresolved stability
must remain unresolved; a small hull-distance lower bound is not confirmed stability. Reward is an auxiliary
optimistic proxy, not a discovery claim. Target: element-compliant, novel unique near-hull crystals with K>200 GPa.
Balance exploration and exploitation without an imposed action preference. Repeated systems are permitted.
Observed physical evidence MUST be a list of exact evidence_id/value copies from evidence_catalog. Each item
asserts ONLY that recorded value; metric identity and chemical-system scope are defined by that identifier.
All explanations, chemical extrapolations, expected advantages and causal statements belong in
unverified_hypotheses, NEVER in observed_physical_evidence. Empty evidence is correct before round one.
Decision rationale and risks must acknowledge uncertainty. Do not invent prior outcomes for unvisited systems.
Scalar and Diagnostic have identical objectives, budgets, schema and rules. Diagnostic may additionally use
supplied candidate diagnostics. No tools, code, shell commands, external labels or hidden observations.
Return the strict JSON schema. Numerical statements in rationale/risks/hypotheses must be either a supplied
number, a configured budget/threshold, or explicitly qualitative without fabricated measurements.'''

OBSERVED = {'type': 'object', 'properties': {'evidence_id': {'type': 'string'},
             'value': {'type': ['number', 'string', 'boolean', 'null']}},
             'required': ['evidence_id', 'value'], 'additionalProperties': False}
SCHEMA = {'type': 'object', 'properties': {
    'selected_chemical_system': {'type': 'string'},
    'observed_physical_evidence': {'type': 'array', 'items': OBSERVED},
    'unverified_hypotheses': {'type': 'array', 'items': {'type': 'string'}},
    'decision_rationale': {'type': 'string'}, 'identified_risks': {'type': 'array', 'items': {'type': 'string'}}},
    'required': ['selected_chemical_system', 'observed_physical_evidence', 'unverified_hypotheses',
                 'decision_rationale', 'identified_risks'], 'additionalProperties': False}


def evidence_catalog(payload):
    """Only caller-curated public feedback, never paths, raw model records or oracle labels."""
    facts = {}
    def walk(value, prefix):
        if isinstance(value, dict):
            for key in sorted(value): walk(value[key], prefix + '.' + key)
        elif isinstance(value, list):
            for i, item in enumerate(value): walk(item, prefix + f'.{i}')
        elif value is None or isinstance(value, (bool, str, int, float)):
            facts[prefix] = value
    walk(payload.get('feedback_history', []), 'history')
    return facts


def validate_grounded(decision, payload):
    issues = []
    if not isinstance(decision, dict) or set(decision) != set(SCHEMA['required']):
        return ['missing_or_extra_fields']
    if decision['selected_chemical_system'] not in payload['allowed_action_pool']: issues.append('outside_action_pool')
    for name in ['observed_physical_evidence', 'unverified_hypotheses', 'identified_risks']:
        if not isinstance(decision[name], list): issues.append('malformed_' + name)
    if issues: return issues
    if not isinstance(decision['decision_rationale'], str) or not decision['decision_rationale'].strip(): issues.append('missing_rationale')
    for name in ['unverified_hypotheses', 'identified_risks']:
        if any(not isinstance(s, str) or not s.strip() for s in decision[name]): issues.append('malformed_' + name)
    catalog = payload['evidence_catalog']
    for item in decision['observed_physical_evidence']:
        if not isinstance(item, dict) or set(item) != {'evidence_id', 'value'}:
            issues.append('malformed_evidence'); continue
        identity = item['evidence_id']
        if not isinstance(identity, str) or identity not in catalog:
            issues.append('unknown_evidence_identifier'); continue
        expected = catalog[identity]; actual = item['value']
        if type(expected) is not type(actual) and not (type(expected) in (int, float) and type(actual) in (int, float)):
            issues.append('evidence_type_mismatch')
        elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
            if not math.isclose(expected, actual, rel_tol=1e-6, abs_tol=1e-8): issues.append('numerical_inconsistency:' + identity)
        elif expected != actual: issues.append('evidence_value_mismatch:' + identity)
    if not catalog and decision['observed_physical_evidence']: issues.append('invented_empty_history_evidence')
    issues.extend(audit_prose(decision, payload)['issues'])
    return issues


class GroundedPlanner(OpenAIPlanner):
    def __init__(self, config, **kwargs):
        if config.max_attempts > 2: raise ValueError('at most one retry')
        super().__init__(config, **kwargs)

    def select_system(self, payload):
        if payload['remaining_generation_budget'] < 16 or payload['remaining_evaluation_budget'] < 4:
            raise ValueError('insufficient budget before API')
        if payload['source_backend'] != 'chgnet': raise ValueError('CHGNet only')
        if evidence_catalog(payload) != payload['evidence_catalog']: raise ValueError('evidence catalog mismatch')
        serialized = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
        if len(serialized.encode()) > 180000: raise ValueError('bounded context exceeded')
        schema = deepcopy(SCHEMA)
        schema['properties']['selected_chemical_system']['enum'] = payload['allowed_action_pool']
        params = {'model': self.config.model, 'instructions': SYSTEM_PROMPT, 'input': serialized,
                  'text': {'format': {'type': 'json_schema', 'name': 'grounded_system_action', 'strict': True, 'schema': schema}},
                  'max_output_tokens': self.config.max_output_tokens}
        if self.config.temperature is not None: params['temperature'] = self.config.temperature
        if self.config.reasoning_effort: params['reasoning'] = {'effort': self.config.reasoning_effort}
        for attempt in range(1, self.config.max_attempts + 1):
            started = perf_counter(); response = None
            record = {'attempt': attempt, 'prompt_version': PROMPT_VERSION,
                      'config': self.config.public_dict(), 'request': params, 'request_sha256': digest(params)}
            try:
                response = self.client.responses.create(**params)
                record.update(response_model=getattr(response, 'model', None), response_id=getattr(response, 'id', None),
                              raw_output_text=response.output_text, **self._usage_record(response))
                if hasattr(response, 'model_dump'): record['raw_response'] = response.model_dump(mode='json')
                if getattr(response, 'status', 'completed') != 'completed': raise ValueError('incomplete response/refusal')
                parsed = json.loads(response.output_text)
                record['grounding_issues'] = validate_grounded(parsed, payload)
                record['decision'] = parsed
                if record['grounding_issues']: raise ValueError('evidence/schema validation failed')
                record['outcome'] = 'accepted'
            except Exception as exc:
                message = f'{type(exc).__name__}: {exc}'
                key = os.getenv('OPENAI_API_KEY')
                record.update(outcome='rejected_or_api_error', error=message.replace(key, '[REDACTED]') if key else message)
            record['elapsed_seconds'] = perf_counter() - started
            self._record(record)
            if self.request_log_path:
                with self.request_log_path.open('a') as handle: handle.flush(); os.fsync(handle.fileno())
            if record['outcome'] == 'accepted': return {**parsed, 'decision_source': 'gpt'}
        previous = payload['previous_selected_chemical_systems']
        chosen = min(payload['allowed_action_pool'], key=lambda s: (previous.count(s), s))
        return {'selected_chemical_system': chosen, 'observed_physical_evidence': [],
                'unverified_hypotheses': [], 'decision_rationale': 'Deterministic least-visited fallback after bounded failures.',
                'identified_risks': ['No successful grounded GPT decision.'], 'decision_source': 'deterministic_fallback'}


class NoFallbackPlanner(GroundedPlanner):
    """Same formal no-fallback/logging boundary, using the v1.1 validator."""
    def _record(self, record):
        record['decision_key'] = self.log_key
        super()._record(record)

    def select_system(self, payload):
        from .api_reliability import CleanDecisionUnavailable
        decision = super().select_system(payload)
        if decision['decision_source'] != 'gpt':
            raise CleanDecisionUnavailable('Required GPT decision unavailable after permitted attempts; pair incomplete, no fallback substitution')
        return decision
