"""Engineering check using native Codex app-server and its interactive approval channel."""
from pathlib import Path
import json
import queue
import subprocess
import sys
import threading
import time
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[2]
VERIFY = ROOT / "results/codex_materials_agent_mvp/verification"
VERIFY.mkdir(parents=True, exist_ok=True)
dest = Path(mkdtemp(prefix="interactive-", dir=VERIFY))
skill = ROOT / ".agents/skills/materials-discovery/SKILL.md"
prompt = (Path(__file__).with_name("replay_request.txt")).read_text()
cmd = ["/bin/sh","materials_codex/start.sh","app-server","--disable","shell_tool","--disable","multi_agent",
       "-c",'web_search="disabled"']
print(dest, flush=True)
start = time.monotonic()
with (dest / "stderr.log").open("w") as err, (dest / "events.jsonl").open("w") as log:
    p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True)
    stream = queue.Queue()
    def reader():
        for line in p.stdout:
            stream.put(json.loads(line))
        stream.put(None)
    threading.Thread(target=reader, daemon=True).start()
    def send(obj):
        p.stdin.write(json.dumps(obj)+"\n")
        p.stdin.flush()
    def record(obj):
        log.write(json.dumps(obj)+"\n")
        log.flush()
    def next_event():
        msg = stream.get(timeout=180)
        if msg is None:
            raise RuntimeError("app-server exited")
        method = msg.get("method")
        if method in ("account/chatgptAuthTokens/refresh","attestation/generate"):
            raise RuntimeError("unexpected account request")
        if method and "id" in msg:
            params = msg["params"]
            record({"server_request":msg})
            # Only a real operator response can approve. No default approval, no sticky grants.
            if method == "mcpServer/elicitation/request" and params.get("serverName") == "materials":
                print("MCP APPROVAL",json.dumps(params,ensure_ascii=False),flush=True)
                answer = input("Respond with exactly 'yes' for this request: ")
                reply = {"action":"accept" if answer=="yes" else "decline","content":None}
                send({"id":msg["id"],"result":reply})
                record({"operator_response":reply,"request_id":msg["id"]})
            else:
                send({"id":msg["id"],"error":{"code":-32601,"message":"Not admitted in this engineering test"}})
        elif method in ("item/started","item/completed","turn/completed","thread/tokenUsage/updated","error"):
            record(msg)
        return msg
    def rpc(i, method, params):
        send({"id":i,"method":method,"params":params})
        while True:
            msg = next_event()
            if msg.get("id") == i and "method" not in msg:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]
    try:
        rpc(1,"initialize",{"clientInfo":{"name":"materials-engineering","version":"1.0"},"capabilities":{"experimentalApi":True}})
        send({"method":"initialized"})
        skills=rpc(2,"skills/list",{"cwds":[str(ROOT)]})
        admitted=next(s for group in skills["data"] for s in group["skills"]
                      if s["path"]==str(skill) and s["enabled"])
        settings=rpc(3,"thread/start",{"cwd":str(ROOT),"model":"gpt-6.2-sol","ephemeral":True})
        tid=settings["thread"]["id"]
        (dest / "launch.json").write_text(json.dumps({"command":cmd,"pid":p.pid,"skill":admitted,
            "thread_id":tid,**{k:settings.get(k) for k in ("approvalPolicy","approvalsReviewer","model","sandbox")}},indent=2))
        args={"threadId":tid,"effort":"medium","input":[{"type":"skill","name":admitted["name"],"path":str(skill)},
                                                         {"type":"text","text":prompt}]}
        (dest / "turn-input.json").write_text(json.dumps(args,indent=2))
        rpc(4,"turn/start",args)
        while True:
            msg=next_event()
            if msg.get("method")=="item/completed":
                item=msg["params"]["item"]
                if item["type"]=="agentMessage":
                    (dest / "final.txt").write_text(item["text"])
                if item["type"]=="mcpToolCall":
                    print(item.get("tool"),item.get("status"),flush=True)
            if msg.get("method")=="turn/completed":
                break
    finally:
        p.stdin.close()
        try:
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait(timeout=8)
        (dest / "runtime.json").write_text(json.dumps({"wall_seconds":time.monotonic()-start,"exit_code":p.returncode}))

