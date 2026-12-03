"""One real, ephemeral Codex CLI execution. No experiment runner, score or automatic retry."""
from pathlib import Path
from datetime import datetime, timezone
import json
import subprocess
import sys
import time
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/codex_materials_agent_mvp/verification"
OUT.mkdir(parents=True, exist_ok=True)
dest = Path(mkdtemp(prefix="model-", dir=OUT))
prompt = (Path(__file__).with_name("replay_request.txt")).read_bytes()
(dest / "prompt.txt").write_bytes(prompt)
cmd = ["/bin/sh", "materials_codex/start.sh", "exec", "--ephemeral", "--color", "never", "--json",
       "-m", "gpt-6.2-sol", "-c", 'model_reasoning_effort="medium"', "--disable", "multi_agent",
       "--disable", "shell_tool", "-c", 'web_search="disabled"', "-o", str(dest / "final.txt"), "-"]
start = time.monotonic()
info = {"command":cmd, "started_utc":datetime.now(timezone.utc).isoformat(), "purpose":"engineering_replay"}
(dest / "launch.json").write_text(json.dumps(info, indent=2))
print(dest, flush=True)
with (dest / "stdout.jsonl").open("wb") as out, (dest / "stderr.log").open("wb") as err:
    proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=out, stderr=err, start_new_session=True)
    info["pid"] = proc.pid
    (dest / "launch.json").write_text(json.dumps(info, indent=2))
    try:
        proc.communicate(prompt, timeout=480)
    except subprocess.TimeoutExpired:
        import os, signal
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        info["timed_out"] = True
info.update(exit_code=proc.returncode, wall_seconds=time.monotonic()-start)
(dest / "launch.json").write_text(json.dumps(info, indent=2))
print(info["exit_code"], flush=True)
sys.exit(proc.returncode)

