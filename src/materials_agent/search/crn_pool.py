"""Immutable raw MatterGen pools. No screening, evaluator, or policy dependencies."""
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from .journal import digest, save


POOL_SIZE = 16


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
        return h.hexdigest()


@dataclass(frozen=True)
class PoolKey:
    seed: int
    chemical_system: str
    pull_index: int
    generator_config_hash: str

    def __post_init__(self):
        parts = self.chemical_system.split("-")
        if (type(self.seed) is not int or self.seed < 0 or type(self.pull_index) is not int
                or not 0 <= self.pull_index < 4 or sorted(set(parts)) != parts
                or any(not re.fullmatch("[A-Z][a-z]?", part) for part in parts)
                or not re.fullmatch("[0-9a-f]{64}", self.generator_config_hash)):
            raise ValueError("invalid CRN pool key")

    @property
    def identifier(self):
        return digest({"schema": "mattergen-pool-v1", **asdict(self)})

    @property
    def generation_seed(self):
        # Stable for the same sampling opportunity even if generator settings change.
        h = digest(["mattergen-seed-v1", self.seed, self.chemical_system, self.pull_index])
        return 1 + int(h, 16) % (2**31 - 1)


def read(path):
    return json.loads(path.read_text())


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(source, target):
    for p in source.rglob("*"):
        if p.is_file():
            with p.open("rb") as f:
                os.fsync(f.fileno())
    for p in sorted((p for p in source.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
        sync_dir(p)
    sync_dir(source)
    source.rename(target)
    sync_dir(target.parent)


def verify_raw(directory, rows):
    if (not isinstance(rows, list) or len(rows) != POOL_SIZE
            or [r["generation_index"] for r in rows] != list(range(POOL_SIZE))
            or len({r["candidate_id"] for r in rows}) != POOL_SIZE):
        raise ValueError("CRN requires exactly 16 indexed raw candidates")
    names = set()
    for row in rows:
        name = row["cif_path"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.cif", name) or name in names:
            raise ValueError("invalid or repeated CRN CIF name")
        names.add(name)
        p = directory / "candidate_pool" / name
        if not p.is_file() or p.is_symlink() or sha(p) != row["cif_sha256"]:
            raise ValueError("CRN CIF hash mismatch")
    if {p.name for p in (directory / "candidate_pool").iterdir()} != names:
        raise ValueError("unexpected CRN raw files")


def verify_pool(directory, key):
    manifest = directory / "pool_manifest.json"
    seal = read(directory / "seal.json")
    fingerprint = sha(manifest)
    data = read(manifest)
    if (seal != {"pool_manifest_sha256": fingerprint}
            or data["crn_pool_key"] != asdict(key) or data["generation_seed"] != key.generation_seed
            or sha(directory / "generation_metadata.json") != data["generation_metadata_sha256"]):
        raise ValueError("CRN pool seal mismatch")
    verify_raw(directory, data["candidates"])
    return fingerprint, data


class ImmutableCandidatePoolStore:
    def __init__(self, root):
        self.root = Path(root)

    def get_or_create(self, key, build):
        pools, locks = self.root / "pools", self.root / "locks"
        for p in (pools, locks):
            p.mkdir(parents=True, exist_ok=True)
        target = pools / key.identifier
        with (locks / f"{key.identifier}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # Interrupted builders can leave staging directories, never published pools.
            for abandoned in pools.glob(f".{key.identifier}-*"):
                shutil.rmtree(abandoned)
            hit = target.exists()
            if not hit:
                with TemporaryDirectory(prefix=f".{key.identifier}-", dir=pools) as tmp:
                    staging = Path(tmp)
                    # Keep producer work (archives/logs) out of the shared published pool.
                    generated = staging / "producer"
                    build(generated, key)
                    rows = read(generated / "candidate_manifest.json")
                    verify_raw(generated, rows)
                    metadata = read(generated / "generation_metadata.json")
                    if (metadata["actual_generated_count"] != POOL_SIZE or metadata["status"] != "success"
                            or metadata["config"]["seed"] != key.generation_seed
                            or metadata["config"]["chemical_system"] != key.chemical_system):
                        raise ValueError("CRN generator metadata mismatch")
                    clean = staging / "publish"
                    clean.mkdir()
                    shutil.copytree(generated / "candidate_pool", clean / "candidate_pool")
                    metadata.pop("command", None)  # Command points to discarded temporary files.
                    save(clean / "generation_metadata.json", metadata)
                    save(clean / "pool_manifest.json", {
                        "crn_pool_key": asdict(key), "generation_seed": key.generation_seed,
                        "candidates": rows, "generation_metadata_sha256": sha(clean / "generation_metadata.json"),
                    })
                    save(clean / "seal.json", {"pool_manifest_sha256": sha(clean / "pool_manifest.json")})
                    verify_pool(clean, key)
                    publish(clean, target)
            fingerprint, data = verify_pool(target, key)
            return target, fingerprint, data, hit
