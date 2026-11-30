"""Authorization accounting only; no real API or physics."""
import json
from types import SimpleNamespace

import pytest

from materials_agent.agent.openai_planner import PlannerConfig
from materials_agent.search.authorized_client import AuthorizationLimit, BudgetedClient
from materials_agent.search.authorized_validation import passing_gate


def parameters():return {'model':'gpt-4.1-mini','input':'fixture','max_output_tokens':2600}


def test_budget_prices_usage_and_enforces_oneshot_call_count(tmp_path):
    response=SimpleNamespace(id='test',model='test',usage=SimpleNamespace(input_tokens=100,output_tokens=10,total_tokens=110,input_tokens_details=SimpleNamespace(cached_tokens=20)))
    calls=[]
    raw=SimpleNamespace(responses=SimpleNamespace(create=lambda **kw:(calls.append(kw) or response)))
    path=tmp_path/'budget.json';client=BudgetedClient(raw,path,PlannerConfig(model='gpt-4.1-mini'),'oneshot')
    assert client.responses.create(**parameters()) is response
    assert json.loads(path.read_text())['known_estimated_cost_usd']==pytest.approx(.00005)
    with pytest.raises(AuthorizationLimit,match='count'):client.responses.create(**parameters())
    assert len(calls)==1


def test_unknown_request_retains_reservation_and_counts_on_resume(tmp_path):
    calls=[]
    def fail(**kw):calls.append(1);raise TimeoutError('fixture')
    raw=SimpleNamespace(responses=SimpleNamespace(create=fail));path=tmp_path/'budget.json';cfg=PlannerConfig(model='gpt-4.1-mini')
    with pytest.raises(TimeoutError):BudgetedClient(raw,path,cfg,'oneshot').responses.create(**parameters())
    data=json.loads(path.read_text())
    assert data['unknown_cost_requests']==1 and data['committed_upper_bound_usd']>0
    assert data['known_estimated_cost_usd']==0 and data['actual_invoice_cost_usd'] is None
    with pytest.raises(AuthorizationLimit):BudgetedClient(raw,path,cfg,'oneshot').responses.create(**parameters())
    assert len(calls)==1


def test_one_dollar_limit_checked_before_dispatch(tmp_path):
    raw=SimpleNamespace(responses=SimpleNamespace(create=lambda **kw:pytest.fail('must not dispatch')))
    client=BudgetedClient(raw,tmp_path/'budget.json',PlannerConfig(model='gpt-4.1-mini'),'reliability')
    with pytest.raises(AuthorizationLimit,match='USD 1'):client.responses.create(**{**parameters(),'input':'x'*2600000})
    assert not (tmp_path/'budget.json').exists()


@pytest.mark.parametrize('params',[{**parameters(),'model':'other'},{**parameters(),'max_output_tokens':2601}])
def test_no_unapproved_model_or_output_limit(tmp_path,params):
    raw=SimpleNamespace(responses=SimpleNamespace(create=lambda **kw:pytest.fail('must not dispatch')))
    with pytest.raises(AuthorizationLimit):BudgetedClient(raw,tmp_path/'budget.json',PlannerConfig(model='gpt-4.1-mini'),'reliability').responses.create(**params)


def test_reliability_gate_required(tmp_path):
    path=tmp_path/'summary.json'
    with pytest.raises(ValueError):passing_gate(path)
    path.write_text(json.dumps({'trials':20,'successes':19,'fallbacks':0,'readiness_gate_passed':False}))
    with pytest.raises(ValueError):passing_gate(path)
    path.write_text(json.dumps({'trials':20,'successes':20,'fallbacks':0,'readiness_gate_passed':True}))
    passing_gate(path)


def test_validation_requires_explicit_launch_flag(monkeypatch):
    from materials_agent.search.authorized_validation import main
    monkeypatch.setattr('sys.argv',['test','--stage','reliability'])
    with pytest.raises(SystemExit):main()
