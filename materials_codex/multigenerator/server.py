"""Restricted native MCP transport. A deployment supplies a pre-bound single Buffer."""
import json,sys
from contextlib import redirect_stdout
from typing import Literal
from materials_codex.contracts import Model
from materials_codex.server import VERSIONS
from .contracts import Generation

class Empty(Model):pass
class Candidate(Model):candidate_id:str
class Query(Model):backend:Literal["chgnet","mattersim"]|None=None
SCHEMA={"capabilities":(Empty,"Inspect installed, checkpoint-verified or unavailable generation modes; budgets and constraints."),
        "generate":(Generation,"Submit the declared number of bounded draws. MatterGen chemical_system; Chemeleon exact_composition or navigate. Defaults exact max_factor=1; n_samples per factor. Read actual retained CIFs."),
        "buffer":(Query,"Inspect all retained candidates and purchased research evidence across batches."),
        "screen":(Candidate,"Buy one CHGNet single-point score for an eligible original CIF."),
        "evaluate":(Candidate,"Buy one full CHGNet relaxation, hull and EOS on this eligible original CIF. Direct evaluation is allowed."),
        "seal":(Empty,"End search and independently validate the ordered CHGNet input identities with MatterSim.")}
def serve(factory):
    wire=sys.stdout;active=None
    with redirect_stdout(sys.stderr):
        try:
            for line in sys.stdin:
                msg=json.loads(line)
                if "id" not in msg:continue
                try:
                    if msg["method"]=="initialize":
                        v=msg["params"]["protocolVersion"]
                        data={"protocolVersion":v if v in VERSIONS else VERSIONS[0],"capabilities":{"tools":{}},"serverInfo":{"name":"materials","version":"2"}}
                    elif msg["method"]=="tools/list":
                        data={"tools":[{"name":n,"description":d,"inputSchema":c.model_json_schema()} for n,(c,d) in SCHEMA.items()]}
                    elif msg["method"]=="ping":data={}
                    elif msg["method"]=="tools/call":
                        name=msg["params"]["name"];args=SCHEMA[name][0].model_validate(msg["params"].get("arguments",{}))
                        if active is None:active=factory()
                        r=active.call(name,args.model_dump(exclude_none=True))
                        data={"content":[{"type":"text","text":json.dumps(r,allow_nan=False)}],"isError":r["status"]!="ok"}
                    else:raise ValueError("unknown_method")
                    out={"result":data}
                except Exception as e:out={"error":{"code":-32602,"message":type(e).__name__+": "+str(e)}}
                print(json.dumps({"jsonrpc":"2.0","id":msg["id"],**out}),file=wire,flush=True)
        finally:
            if active:active.engine.close()

