"""The sampler receives only eligible IDs and a domain-separated RNG key."""

from hashlib import sha256
import json


RNG_NAMESPACE = "codex-made-plus-v2/random-selector/v1"


def rng_key(method, seed):
    payload = json.dumps([RNG_NAMESPACE, method, seed], separators=(",", ":"))
    return sha256(payload.encode("ascii")).hexdigest()


def choose(eligible_ids, key, decision):
    """Use counter-based SHA-256 with rejection to avoid modulo bias."""
    ids = sorted(eligible_ids)
    if not ids:
        return None
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate_eligible_ids")
    size = len(ids)
    limit = 2**256 - (2**256 % size)
    counter = 0
    while True:
        message = bytes.fromhex(key) + decision.to_bytes(8, "big") + counter.to_bytes(8, "big")
        value = int.from_bytes(sha256(message).digest(), "big")
        if value < limit:
            return ids[value % size]
        counter += 1
