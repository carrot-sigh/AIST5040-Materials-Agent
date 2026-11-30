"""Single-writer, durable, idempotent operation journal.

An interrupted external operation without a saved result is ambiguous. Resume
fails closed instead of repeating a potentially paid request or calculation.
Completed results, including failures, are immutable and checksum-verified.
"""
import fcntl
import json
import os
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import time


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


class AmbiguousOperation(RuntimeError):
    pass


class Journal:
    def __init__(self, root):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def lock(self):
        with (self.root / 'runner.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try: yield
            finally: fcntl.flock(handle, fcntl.LOCK_UN)

    def run(self, key, inputs, operation):
        directory = self.root / 'operations' / digest(key)
        directory.mkdir(parents=True, exist_ok=True)
        output = directory / 'result.json'; intent = directory / 'intent.json'
        fingerprint = digest(inputs)
        if intent.exists():
            old = json.loads(intent.read_text())
            if old['input_hash'] != fingerprint or old['key'] != key:
                raise ValueError('operation identity/configuration changed')
        if output.exists():
            result = json.loads(output.read_text())
            if digest(result['value']) != result['sha256']:
                raise ValueError('corrupt journal result')
            return result['value']
        if intent.exists():
            raise AmbiguousOperation(f'{key}: in-flight operation has no durable result; inspect provider/cache/artifacts, never automatically repeat')
        save(intent, {'key': key, 'input_hash': fingerprint, 'started_unix': time()})
        value = operation()
        save(output, {'value': value, 'sha256': digest(value), 'completed_unix': time()})
        return value
