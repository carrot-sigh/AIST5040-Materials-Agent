"""Read lifecycle and method receipts without changing the original crash evidence."""
import json
import math
from .config import MODEL, TERMINAL, read

AMBIGUOUS = "INCOMPLETE_NEEDS_RECONCILIATION"
NATIVE = {"M4", "M5", "M8"}


def record(path):
    try:
        value = read(path)
    except (OSError, ValueError, UnicodeError):
        return None
    return value if isinstance(value, dict) else None


def lifecycle(row):
    return (isinstance(row, dict) and isinstance(row.get("state"), str)
            and row["state"] in TERMINAL | {"RUNNING","PENDING"}
            and (row.get("reason") is None or isinstance(row["reason"], str))
            and all(isinstance(row.get(key,{}),dict) for key in ("cost","metrics")))


def status_path(out):
    old = out/"status.json"
    # A legacy native (or unreadable) receipt remains byte-for-byte intact.
    if (out/"lifecycle.json").exists() or (old.exists() and not lifecycle(record(old))):
        return out/"lifecycle.json"
    return old


def state(out):
    path = status_path(out)
    row = record(path)
    if lifecycle(row) and row["state"] != "PENDING":
        return {"reason":None, **row}
    # Even a missing intent must never turn existing scientific work into a fresh job.
    if (path.exists() and not lifecycle(row)) or any((out/name).exists() for name in (
            "intent.json", "worker_claim", "process.json", "worker.log", "work_exit.json", "events.jsonl",
            "native_status.json", "science", "verified.json", "room")) or ((out/"status.json").exists() and path != out/"status.json"):
        return {"state":"RUNNING", "reason":AMBIGUOUS}
    return {"state":"PENDING", "reason":(row or {}).get("reason")}


def native_returned(out, metrics):
    """Require the method's terminal receipt and matching session/turn and scientific seal."""
    receipt_path = out/"native_status.json"
    if not receipt_path.exists():
        receipt_path = out/"status.json"
    receipt = record(receipt_path) or {}
    identity = record(out/"identity.json") or {}
    args = record(out/"turn-input.json") or {}
    thread = identity.get("thread")
    wall = receipt.get("wall_seconds")
    grants = receipt.get("per_call_grants")
    if not (receipt.get("status") == "completed" and "error" in receipt and receipt["error"] is None
            and type(receipt.get("exit_code")) is int and receipt["exit_code"] == 0
            and type(receipt.get("outer_decisions")) is int and receipt["outer_decisions"] == 1
            and type(wall) in (int,float) and math.isfinite(wall) and wall >= 0
            and type(grants) is int and 1 <= grants <= 150 and metrics["logical"].get("decisions") == 1
            and isinstance(thread,str) and thread and args.get("threadId") == thread
            and identity.get("model") == MODEL and args.get("effort") == "medium"):
        return False
    turn = None
    sealed = ended = False
    count = 0
    try:
        with (out/"events.jsonl").open() as events:
            for line in events:
                msg = json.loads(line)
                if msg.get("operator_grant") == "this_call_only":
                    count += 1
                method = msg.get("method")
                params = msg.get("params", {})
                if method in ("turn/started", "turn/completed"):
                    t = params.get("turn", {})
                    if params.get("threadId") != thread or not isinstance(t.get("id"), str) or not t["id"]:
                        return False
                    if method == "turn/started":
                        if turn is not None:
                            return False
                        turn = t["id"]
                    else:
                        if not sealed or ended or t["id"] != turn or t.get("status") != "completed" or t.get("error"):
                            return False
                        ended = True
                if method != "item/completed":
                    continue
                item = params.get("item", {})
                if item.get("type") != "mcpToolCall" or item.get("tool") != "seal":
                    continue
                if item.get("status") != "completed" or item.get("error"):
                    continue
                value = json.loads(item["result"]["content"][0]["text"])
                if value.get("status") != "ok":
                    continue
                if (not turn or params.get("threadId") != thread or params.get("turnId") != turn
                        or item.get("server") != "materials" or ended
                        or value.get("data", {}).get("seal") != metrics["seal_sha256"]
                        or value.get("ledger") != metrics["logical"]):
                    return False
                sealed = True
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return False
    return ended and count == grants
