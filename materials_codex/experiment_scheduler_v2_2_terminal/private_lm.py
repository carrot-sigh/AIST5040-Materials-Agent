"""DSPy 3.2.1 BaseLM adapter for the registered private Responses transport."""
import time
from importlib.metadata import version
from .config import BASE, EFFORT, MODEL,  ROOT, PACKAGE, sha
from .channels import error_code

def signature():
    return {"model":MODEL,"base":BASE,"reasoning_effort":EFFORT,"dspy":version("dspy"),
            "openai_sdk":version("openai"),"httpx":version("httpx"),"client_sha256":sha(ROOT/"src/materials_agent/agent/remote_responses.py"),
            "lm_sha256":sha(PACKAGE/"private_lm.py"),"gateway_sha256":sha(PACKAGE/"m7_v2_adapter/adapter.py")}

def responses_lm(client,budget,*,max_requests=456,sleep=time.sleep,smoke=False,observer=None):
    import dspy
    if version("dspy")!="3.2.1":
        budget.stop("M7_DSPY_VERSION")
    class PrivateLM(dspy.BaseLM):
        def __init__(self):
            super().__init__(MODEL,model_type="responses",cache=False,max_tokens=4096)
        def forward(self,prompt=None,messages=None,**kwargs):
            if kwargs.get("n",1)!=1:
                budget.stop("M7_INVALID_TOOL_CALL")
            inputs=messages or [{"role":"user","content":prompt}]
            if observer:
                observer(inputs)
            for attempt in range(1,2 if smoke else 4):
                if budget.model_calls>=max_requests:
                    budget.stop("M7_REQUEST_LIMIT")
                req=budget.model_request()
                try:
                    r=client.responses.create(model=MODEL,input=inputs,reasoning={"effort":EFFORT},
                                              max_output_tokens=1024 if smoke else 4096,store=False)
                except Exception as exc:
                    code=error_code(exc)
                    budget.log.write("gateway_error",request=req,reason=code,attempt=attempt,usage=None,cost=None)
                    if not smoke and attempt<3 and code in {"M7_RATE_LIMIT","BLOCKED_TUNNEL","M7_TIMEOUT","M7_GATEWAY_TEMPORARY"}:
                        sleep(min(2**(attempt-1),4))
                        continue
                    budget.stop(code)
                usage=r.usage.model_dump() if r.usage is not None else {}
                details=usage.get("input_tokens_details") or {}
                extra=getattr(r,"model_extra",None) or {}
                budget.log.write("gateway_receipt",request=req,attempt=attempt,response_id=r.id,model=r.model,
                                 requested_effort=EFFORT,returned_effort=getattr(getattr(r,"reasoning",None),"effort",None),
                                 usage=usage,cached_input=details.get("cached_tokens"),reported_cost=extra.get("cost"),
                                 currency=extra.get("currency"),status=r.status)
                budget.model_receipt(req,{"usage":usage,"response":r,"response_model":r.model})
                if r.model!=MODEL or getattr(getattr(r,"reasoning",None),"effort",None) not in (None,EFFORT):
                    budget.stop("M7_ROUTE_MISMATCH")
                if r.status!="completed" or not r.output_text:
                    budget.stop("M7_INVALID_TOOL_CALL")
                return r
    return PrivateLM()

def smoke_check(client,log,budget,session):
    import dspy, json
    from .m7_v2_adapter.adapter import Gateway
    from materials_codex.baselines.made_react.event_logger import digest
    receipts=[];received=[]
    class ReadOnly:
        def call(self,name,args):
            if name!="capabilities" or args:
                budget.stop("M7_INVALID_TOOL_CALL")
            reply=session.call(name,args)
            if reply["status"]!="ok":
                budget.stop("M7_SMOKE_FAILED")
            receipts.append("sha256:"+digest(reply))
            return reply
    gate=Gateway(ReadOnly(),budget)
    tools=[tool for tool in gate.dspy_tools() if tool.name=="capabilities"]
    def observe(messages):
        received.append(any(ref in json.dumps(messages) for ref in receipts))
    lm=responses_lm(client,budget,max_requests=3,smoke=True,observer=observe)
    program=dspy.ReAct("task -> answer",tools=tools,max_iters=2)
    with dspy.context(lm=lm,adapter=dspy.ChatAdapter(use_json_adapter_fallback=False),disable_history=True):
        result=program(task="Call capabilities once. Read its receipt_ref and finish. Return that receipt_ref.")
    if len(receipts)!=1 or not any(received) or receipts[0] not in str(result.answer):
        return False
    log.write("smoke_verified",tool="capabilities",observation_seen_in_later_lm_input=True,
              returned_receipt_id=True,model_requests=budget.model_calls)
    return True
