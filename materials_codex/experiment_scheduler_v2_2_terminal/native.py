"""One native ephemeral turn. Only operator-authorized materials elicitations are eligible."""
# Adapted from run_5voKGNpX/native.py; same JSON-RPC loop and scoped per-call grants.
import json,os
from pathlib import Path
from .config import ROOT,CLI,PACKAGE,PY,atomic as put
from .skill_selection import stage as stage_skill, turn_payload
from .channels import codex_env,codex_gate
from .science import session
from .worker import task_text

import queue,threading,subprocess,time,signal
from datetime import datetime,timezone
TOOLS={'capabilities','generate','screen','evaluate','buffer','seal'}
def cli_settings(room):
    settings = {
        "default_permissions": '"materials_eval"',
        "permissions.materials_eval.filesystem": '{":minimal"="read",'+json.dumps(str(room))+'="read"}',
        "permissions.materials_eval.network.enabled": "false",
        "model_provider": '"openai"',
        "web_search": '"disabled"',
        "features.shell_tool": "false",
        "features.multi_agent": "false",
        "features.multi_agent_v2": "false",
        "features.plugins": "false",
        "features.hooks": "false",
        "apps._default.enabled": "false",
        "shell_environment_policy.inherit": '"none"',
        "shell_environment_policy.set.PATH": '"/usr/local/bin:/usr/bin:/bin"',
        "mcp_servers.materials.command": json.dumps(str(PY)),
        "mcp_servers.materials.cwd": json.dumps(str(ROOT)),
        "mcp_servers.materials.tool_timeout_sec": "3600",
        "mcp_servers.materials.startup_timeout_sec": "60",
    }
    return [arg for key,value in settings.items() for arg in ("-c",f"{key}={value}")]


def run(root,b,m,seed,dest):
    room=dest/"room";room.mkdir()
    subprocess.run(["git","init","-q",str(room)],check=True,timeout=10,env=codex_env())
    reason=codex_gate(room)
    if reason:raise RuntimeError(reason)
    skill=stage_skill(room,m)
    start=time.monotonic(); log=(dest/'events.jsonl').open('x')
    settings=cli_settings(room)
    def assign(key,value):
        flag=key+"="+value
        for i,item in enumerate(settings):
            if item.startswith(key+"="):
                settings[i]=flag;return
        settings.extend(["-c",flag])
    assign("forced_login_method",json.dumps("chatgpt"))
    assign("mcp_servers.materials.args",json.dumps(["-B",str(PACKAGE/"entry.py"),"_service",str(root),str(b),m,str(seed)]))
    for key in ("CUDA_VISIBLE_DEVICES","TMPDIR","MPLCONFIGDIR","HF_HUB_OFFLINE","WANDB_MODE","TRANSFORMERS_OFFLINE"):
        assign("mcp_servers.materials.env."+key,json.dumps(os.environ[key]))
    cmd=[CLI,'app-server',*settings]
    p=subprocess.Popen(cmd,cwd=room,env=codex_env(),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(dest/'stderr.log').open('x'),text=True,start_new_session=False)
    put(dest/'launch.json',{'argv':cmd,'pid':p.pid,'time':datetime.now(timezone.utc).isoformat()})
    q=queue.Queue(); approved=0;turn_submitted=False;tid=None;stage='initializing';error=None;model_fail=False
    def reader():
        for line in p.stdout:q.put(json.loads(line))
        q.put(None)
    threading.Thread(target=reader,daemon=True).start()
    def record(e):log.write(json.dumps(e,ensure_ascii=False)+'\n');log.flush()
    def send(x):p.stdin.write(json.dumps(x)+'\n');p.stdin.flush()
    def next_event():
        nonlocal approved,model_fail
        msg=q.get(timeout=max(.01,7200-(time.monotonic()-start)))
        if msg is None:raise RuntimeError('app_server_exited')
        method=msg.get('method','');param=msg.get('params',{})
        if method=="thread/tokenUsage/updated" and param["tokenUsage"]["total"]["totalTokens"]>=8000000:
            record(msg)
            model_fail=True
            raise ValueError("cumulative_token_stop")
        if method and 'id' in msg:
            if method != 'mcpServer/elicitation/request' or param.get('serverName')!='materials':
                record({'denied_request_type':method})
                send({'id':msg['id'],'error':{'code':-32601,'message':'not admitted'}})
                raise RuntimeError('unexpected_native_permission_request')
            meta=param.get('_meta',{}); name=meta.get('tool_name')
            if meta.get('codex_approval_kind')!='mcp_tool_call' or param.get('threadId')!=tid or name not in TOOLS or param.get('mode')!='form':
                raise RuntimeError('unscoped_approval')
            record(msg)
            approved+=1
            if approved>150:
                send({'id':msg['id'],'result':{'action':'decline','content':None}})
                model_fail=True;raise ValueError('tool_budget_exhausted')
            # Server is launched live on the allocated card, single-execution with the task's hard budget.
            # Permission is for this actual call, never persist a grant.
            send({'id':msg['id'],'result':{'action':'accept','content':None}})
            record({'operator_grant':'this_call_only','id':msg['id'],'tool':name})
        elif method in ('item/started','item/completed','turn/completed','thread/tokenUsage/updated','error',
                        'thread/status/changed','turn/started'):record(msg)
        if method=='item/completed' and param['item']['type']=='mcpToolCall':
            i=param['item']
            if i['server']!='materials':raise RuntimeError('unexpected_server')
            if i.get('error'):raise RuntimeError(str(i['error'])[:400])
            content=i.get('result',{}).get('content',[])
            if not content:raise RuntimeError('missing_mcp_receipt')
            receipt=json.loads(content[0]['text'])
            if receipt['status'] in ('integrity_error','execution_failed','replay_unavailable') and not (receipt['reason']=='no_admitted_pool'):
                raise RuntimeError('science_environment:'+str(receipt['reason']))
        return msg
    def rpc(i,method,params):
        send(dict(id=i,method=method,params=params))
        while True:
            x=next_event()
            if x.get('id')==i and 'method' not in x:
                if 'error' in x:raise RuntimeError(str(x['error'])[:450])
                return x['result']
    try:
        rpc(1,'initialize',{'clientInfo':{'name':'materials-eval','version':'1'},'capabilities':{'experimentalApi':True}})
        send({'method':'initialized'})
        skills=rpc(2,'skills/list',{'cwds':[str(room)],'forceReload':True})
        domain,payload=turn_payload(room,skill,skills,task_text(b),'medium')
        thread=rpc(3,'thread/start',{'cwd':str(room),'model':'gpt-6.2-sol','ephemeral':True})
        tid=thread['thread']['id']
        put(dest/'identity.json',{'thread':tid,'domain_skills':domain,**{k:thread.get(k) for k in ('model','sandbox','approvalPolicy','approvalsReviewer','modelProvider')}})
        if thread['model']!='gpt-6.2-sol' or thread['sandbox']['type']!='readOnly' or thread['sandbox'].get('networkAccess') is not False or thread.get('modelProvider')!='openai' or thread.get('approvalPolicy')!='on-request' or thread.get('approvalsReviewer')!='user':raise RuntimeError('permission_or_model_drift')
        args={'threadId':tid,**payload};put(dest/'turn-input.json',args)
        allocation,_=session(root,b,m,seed)
        try:allocation.checked('decision',{})
        finally:allocation.engine.close()
        turn_submitted=True;stage='running'
        rpc(4,'turn/start',args)
        while True:
            x=next_event()
            if x.get('method')=='item/completed':
                i=x['params']['item']
                if i['type']=='agentMessage' and i.get('phase')=='final_answer':(dest/'final.txt').write_text(i['text'])
            if x.get('method')=='turn/completed':
                turn=x['params']['turn']
                if turn['status']!='completed':raise RuntimeError(str(turn.get('error') or turn['status'])[:500])
                stage='completed';break
    except Exception as e:stage='model_failure' if model_fail else 'environment_blocked';error=f'{type(e).__name__}: {e}'
    finally:
        p.stdin.close()
        try:p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        log.close()
        put(dest/'native_status.json',{'status':stage,'error':error,'outer_decisions':int(turn_submitted),'wall_seconds':time.monotonic()-start,
                                'exit_code':p.returncode,'per_call_grants':approved})


    if stage!="completed":raise RuntimeError("NATIVE_"+stage.upper())

