"""CPU-only final integration gates; no API, downloads or model execution."""
import json
from types import SimpleNamespace

import pytest

from materials_agent.search.api_reliability import run_trials
from materials_agent.search.journal import Journal, AmbiguousOperation, digest, save


def frozen():
    return {'sequence':['scalar','diagnostic']*10,
            'payloads':{'scalar':{},'diagnostic':{}},
            'payload_sha256':{'scalar':digest({}),'diagnostic':digest({})}}


def planner(root, outcomes):
    calls=[]
    obj=SimpleNamespace()
    def select(payload):
        calls.append(obj.log_key)
        good=outcomes[len(calls)-1]
        record={'decision_key':obj.log_key,'outcome':'accepted' if good else 'rejected_or_api_error',
                'error':'' if good else 'APITimeoutError: fixture',
                'total_cost_usd':.01 if good else None,'total_tokens':100 if good else None}
        with (root/'api_requests.jsonl').open('a') as handle:handle.write(json.dumps(record)+'\n')
        return {'decision_source':'gpt' if good else 'deterministic_fallback'}
    obj.select_system=select
    return obj,calls


def test_reliability_first_failure_stops_and_replay_does_not_dispatch(tmp_path):
    p,calls=planner(tmp_path,[True,False]);j=Journal(tmp_path)
    result=run_trials(tmp_path,frozen(),p,j)
    assert len(result)==2 and len(calls)==2
    summary=json.loads((tmp_path/'summary.json').read_text())
    assert summary['status']=='failed' and summary['successes']==1
    assert summary['not_started_trials']==18 and summary['timeout_count']==1
    assert summary['unknown_cost_requests']==1 and summary['total_estimated_cost_usd'] is None
    assert summary['known_usage_estimate_usd']==.01 and summary['fallbacks']==0
    run_trials(tmp_path,frozen(),p,j)
    assert len(calls)==2


def test_reliability_twenty_valid_responses_gate_and_usage(tmp_path):
    p,calls=planner(tmp_path,[True]*20)
    run_trials(tmp_path,frozen(),p,Journal(tmp_path))
    summary=json.loads((tmp_path/'summary.json').read_text())
    assert summary['trials']==summary['successes']==20 and len(calls)==20
    assert summary['readiness_gate_passed'] is True
    assert summary['token_usage']['total_tokens']==2000
    assert summary['total_estimated_cost_usd']==pytest.approx(.2)
    assert summary['actual_invoice_cost_usd'] is None
    assert ['scalar' if i%2==0 else 'diagnostic' for i in range(20)]==[k.rsplit('_',1)[1] for k in calls]


def test_reliability_ambiguous_request_never_reissued(tmp_path):
    key='reliability_01_scalar'
    save(tmp_path/'operations'/digest(key)/'intent.json',
         {'key':key,'input_hash':digest({'variant':'scalar','payload_sha256':digest({})})})
    p,calls=planner(tmp_path,[])
    with pytest.raises(AmbiguousOperation):run_trials(tmp_path,frozen(),p,Journal(tmp_path))
    summary=json.loads((tmp_path/'summary.json').read_text())
    assert not calls and summary['status']=='interrupted'
    assert summary['unknown_cost_requests']==1 and summary['pending_request_keys']==[key]


def test_reliability_failed_preflight_prevents_paid_client(tmp_path,monkeypatch):
    from materials_agent.search import api_reliability as module
    from materials_agent.agent.openai_planner import PlannerConfig
    monkeypatch.setattr(module,'prepare',lambda root:{'config':PlannerConfig(model='mock').public_dict()})
    monkeypatch.setattr(module,'preflight',lambda *args,**kwargs:{'status_code':None,'error_type':'ReadError'})
    monkeypatch.setattr('openai.OpenAI',lambda **kwargs:pytest.fail('paid client must not be initialized'))
    monkeypatch.setattr('sys.argv',['test','--stage','run','--approved-paid-test','--output-dir',str(tmp_path)])
    with pytest.raises(RuntimeError,match='no paid request dispatched'):module.main()
    assert not (tmp_path/'operations').exists()
