"""CPU-only tests of the reused systemd resource and supervisor-loss boundary."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
from uuid import uuid4

import psutil

from phase42_execute import PRIOR_SUPERVISOR
from materials_agent.search.journal import save


def test_case(out, mode):
    root = out / mode
    root.mkdir()
    unit = f"phase42-supervision-{mode}-{uuid4().hex[:8]}"
    py = sys.executable
    command = ["systemd-run", "--user", "--wait", "--unit", unit,
               "-p", "Type=notify", "-p", "NotifyAccess=main", "-p", "WatchdogSec=3s",
               "-p", "WatchdogSignal=SIGKILL", "-p", "KillMode=control-group",
               "-p", "TimeoutStopSec=3s", "-p", "RuntimeMaxSec=20s", "-p", "Restart=no",
               "-p", f"ExecStopPost={py} {PRIOR_SUPERVISOR} stop-post {root}",
               py, str(PRIOR_SUPERVISOR), "supervise", str(root), mode,
               "--rss", str(45_000_000 if mode == "limit" else 100_000_000)]
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
    if fd < 0:
        raise OSError(ctypes.get_errno())
    try:
        if libc.inotify_add_watch(fd, os.fsencode(root), 0x80) < 0:  # atomic artifact moved into place
            raise OSError(ctypes.get_errno())
        with (root / "submit.log").open("w") as log, subprocess.Popen(command, stdout=log,
                                                                      stderr=subprocess.STDOUT) as proc:
            if mode == "loss":
                identity = root / "synthetic-identity.json"
                while not identity.exists():
                    if not select.select([fd], [], [], 5)[0]:
                        raise RuntimeError("synthetic worker did not become active")
                    os.read(fd, 65536)
                subprocess.run(["systemctl", "--user", "kill", "--kill-whom=main",
                                f"--signal={signal.SIGKILL.name}", unit], check=True)
            proc.wait(timeout=30)
            assert proc.returncode != 0
    finally:
        os.close(fd)
    exit_state = json.loads((root / "systemd-exit.json").read_text())
    expected = {"limit": "exit-code", "stall": "watchdog", "loss": "signal"}[mode]
    assert exit_state["SERVICE_RESULT"] == expected, exit_state
    if mode == "limit":
        assert json.loads((root / "status.json").read_text())["cause"] == "rss limit"
    identity = json.loads((root / "synthetic-identity.json").read_text())
    for pid, start in identity.items():
        try:
            proc = psutil.Process(int(pid))
            assert proc.create_time() != start or proc.status() == psutil.STATUS_ZOMBIE, (mode, pid)
        except psutil.NoSuchProcess:
            pass
    return {"mode": mode, "unit": unit, "result": expected, "live_worker_or_grandchild": False}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    out = p.parse_args().out.resolve()
    out.mkdir()
    rows = [test_case(out, mode) for mode in ("limit", "stall", "loss")]
    save(out / "summary.json", rows)
    print(json.dumps(rows))
