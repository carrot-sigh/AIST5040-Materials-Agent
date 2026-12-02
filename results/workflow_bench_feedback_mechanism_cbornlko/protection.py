import sys
from pathlib import Path
from materials_agent.search.journal import digest, save
from workflow_bench.cli import protected
from workflow_bench.archive import load
base = Path(__file__).resolve().parent
mode, name = sys.argv[1:]
files = protected(exclude_results={base.name})
snapshot = {"count": len(files), "digest": digest(files), "scope": "frozen CLI protected(), excluding only this supplement directory"}
if mode == "after":
    before = load(base / "protection-before.json")
    snapshot["unchanged"] = before["count"] == snapshot["count"] and before["digest"] == snapshot["digest"]
path = base / ("protection-" + name + ".json")
assert not path.exists()
save(path, snapshot)
print(snapshot)
if snapshot.get("unchanged") is False:
    raise SystemExit("protected_inputs_changed")
