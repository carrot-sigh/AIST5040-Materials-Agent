"""Host-only event receipts. A dispatched request is durable before execution."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class EventLog:
    def __init__(self, path: Path, *, provenance):
        self.stream = path.open("x", encoding="utf-8")
        self.index = 0
        self.provenance = provenance

    def write(self, event, **fields):
        self.index += 1
        row = dict(sequence=self.index, timestamp=datetime.now(timezone.utc).isoformat(),
                   provenance=self.provenance, event=event, **fields)
        self.stream.write(canonical(row) + "\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())
        return self.index

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stream.close()
