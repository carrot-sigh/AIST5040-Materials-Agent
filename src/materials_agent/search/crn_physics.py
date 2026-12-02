"""Search-only adapter that copies verified raw pools into method-local workspaces."""
from dataclasses import asdict
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from materials_agent.tools.mattergen_conditioned import ConditionedGenerationConfig, generate_conditioned
from .crn_pool import ImmutableCandidatePoolStore, POOL_SIZE, publish, read, sha, verify_pool
from .journal import save


def generation_config(system, seed, prefix, options):
    return ConditionedGenerationConfig(chemical_system=system, seed=seed, candidate_prefix=prefix,
                                       generation_budget=POOL_SIZE, **options)


class CRNPhysicalAdapter:
    """Composition keeps every evaluation operation on the unmodified CheckedPhysics."""
    def __init__(self, checked, root, store, checkpoint, options, *, builder=generate_conditioned):
        self.checked, self.root, self.store = checked, Path(root), ImmutableCandidatePoolStore(store)
        self.checkpoint, self.options, self.builder = checkpoint, options, builder

    def generate_reserved(self, key, reservation, expected):
        if not reservation.is_file() or read(reservation) != expected:
            raise ValueError("reserve CRN logical slots before requesting generation")
        if expected["generation_slots"] != POOL_SIZE or expected["crn_pool_key"] != asdict(key):
            raise ValueError("CRN reservation/key mismatch")
        directory = self.root / "physical" / key.identifier
        local = directory / "generation"
        receipt = local / "crn_receipt.json"
        if not local.exists():
            def build(output, pool_key):
                config = generation_config(pool_key.chemical_system, pool_key.generation_seed,
                                           "crn_" + pool_key.identifier[:24], self.options)
                self.builder(output, self.checkpoint, config)

            source, fingerprint, data, hit = self.store.get_or_create(key, build)
            directory.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".materialize-", dir=directory) as tmp:
                stage = Path(tmp) / "generation"
                shutil.copytree(source, stage)
                save(stage / "candidate_manifest.json", data["candidates"])
                save(stage / "crn_receipt.json", {"crn_pool_key": asdict(key), "pool_manifest_sha256": fingerprint,
                                                 "cache_hit": hit, "cache_miss": not hit,
                                                 "physical_generation_slots": 0 if hit else POOL_SIZE})
                publish(stage, local)
        fingerprint, data = verify_pool(local, key)
        crn = read(receipt)
        if (crn["pool_manifest_sha256"] != fingerprint or crn["crn_pool_key"] != asdict(key)
                or read(local / "candidate_manifest.json") != data["candidates"]
                or crn["cache_hit"] is not (not crn["cache_miss"])
                or crn["physical_generation_slots"] != (0 if crn["cache_hit"] else POOL_SIZE)):
            raise ValueError("CRN materialization receipt mismatch")
        return {"directory": str(directory), "key": key.identifier, "crn": crn,
                "metadata": read(local / "generation_metadata.json")}

    def screen(self, generation, system):
        return self.checked.screen(generation, system)

    def evaluate(self, generation, system, screening, backend):
        return self.checked.evaluate(generation, system, screening, backend)
