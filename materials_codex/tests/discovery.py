"""Read Codex's actual skill catalog and per-workdir config without reading credentials."""
import json
from pathlib import Path
import queue
import subprocess
import threading

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "results/codex_materials_agent_mvp/verification"
DEST.mkdir(parents=True, exist_ok=True)
q = queue.Queue()
with (DEST / "app-server.stderr").open("w") as err:
    p = subprocess.Popen(["/usr/local/bin/codex", "app-server"], cwd=ROOT, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=err, text=True)
    def read():
        for line in p.stdout:
            q.put(json.loads(line))
    threading.Thread(target=read, daemon=True).start()
    def rpc(n, method, params):
        p.stdin.write(json.dumps({"id": n, "method": method, "params": params})+"\n")
        p.stdin.flush()
        while True:
            result = q.get(timeout=30)
            if result.get("id") == n:
                if "error" in result:
                    raise RuntimeError(result["error"])
                return result["result"]
    try:
        init = rpc(1, "initialize", {"clientInfo":{"name":"materials-readiness","version":"1.0"},
                                     "capabilities":{"experimentalApi":True}})
        p.stdin.write('{"method":"initialized"}\n')
        p.stdin.flush()
        skills = rpc(2, "skills/list", {"cwds":[str(ROOT)],"forceReload":True})
        cfg = rpc(3, "config/read", {"cwd":str(ROOT),"includeLayers":True})
        from_config = cfg.get("config",{}).get("mcp_servers",{}).get("materials")
        report = {"cli_version":subprocess.check_output(["/usr/local/bin/codex","--version"], text=True).strip(),
                  "skill": [s for group in skills["data"] for s in group["skills"] if s["name"]=="materials-discovery"],
                  "materials_project_server":from_config,
                  "config_layers": [{"name":l.get("name"),"disabledReason":l.get("disabledReason")}
                                    for l in cfg.get("layers",[]) if "project" in str(l.get("name","")).lower()]}
        (DEST / "codex-discovery.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report,indent=2))
    finally:
        p.stdin.close()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait()

