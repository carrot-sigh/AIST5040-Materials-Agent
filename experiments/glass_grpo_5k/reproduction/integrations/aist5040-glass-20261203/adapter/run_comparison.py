"""Run the pinned Phase 4.3 physical workflow with a fixed paired system schedule."""

import argparse
import json
from pathlib import Path
from time import perf_counter, sleep
from types import SimpleNamespace
from zipfile import ZipFile

from pymatgen.core import Structure
from materials_agent.search.journal import Journal, save
from materials_agent.search.physics import PhysicalPipeline
from materials_agent.search.worker_v2 import CheckedPhysics, MethodRunner, sha
from materials_agent.tools.mattergen_conditioned import parse_outputs

PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / "upstream"
FROZEN = UPSTREAM / "benchmark/phase4-v2/frozen"
SYSTEMS = ("B-C-Ti", "B-C-V", "B-N-Ti", "B-N-V")
STUDY = PROJECT / "runs/seed103"
GENERATION = 16
SELECTED = 4
SEED = 103000
ARMS = ("mattergen", "glass")


def read(path):
    return json.loads(path.read_text())


class FixedSchedule:
    def select_system(self, payload):
        return {
            "selected_chemical_system": SYSTEMS[len(payload["previous_selected_chemical_systems"])],
            "decision_source": "paired_fixed_system_schedule",
        }


class CandidatePoolPipeline(PhysicalPipeline):
    def __init__(self, root, pool, config, paths, journal, arm, novelty):
        super().__init__(root, pool, config, paths, journal)
        self.arm = arm
        self.reference = SimpleNamespace(entries_by_chemsys=novelty)

    def close(self):
        self.reference = None
        super().close()

    def generate(self, system, seed):
        number = seed - SEED + 1
        if not 1 <= number <= len(SYSTEMS) or SYSTEMS[number - 1] != system:
            raise ValueError("Generation request does not match the fixed paired schedule")
        source = PROJECT / "candidates" / self.arm / f"round-{number}"
        meta = source / "generation_metadata.json"
        for _ in range(360):
            if meta.is_file():
                break
            sleep(2)
        native = read(meta)
        source_config = native.get("config", native)
        for field, expected in (("chemical_system", system), ("seed", seed),
                                ("generation_budget", GENERATION)):
            if source_config.get(field) != expected:
                raise ValueError(f"Generator identity mismatch for {self.arm} round {number}: {field}")
        if native.get("status") != "success":
            raise ValueError(f"Generator did not report success: {self.arm} round {number}")
        config = {"system": system, "seed": seed, "round": number, "attempts": GENERATION,
                  "arm": self.arm, "native_metadata_sha256": sha(meta)}
        key = self.round_key(system, seed)
        out = self.root / "physical" / key
        generation = out / "generation"

        def import_generated():
            start = perf_counter()
            generation.mkdir(parents=True, exist_ok=False)
            input_cifs = list((source / "raw").glob("gen_*.cif"))
            by_index = {int(p.stem.removeprefix("gen_")): p for p in input_cifs}
            if len(by_index) != len(input_cifs) or not set(by_index) <= set(range(GENERATION)):
                raise ValueError("Generation input contains duplicate or out-of-budget indices")
            if self.arm == "mattergen" and len(by_index) != GENERATION:
                raise ValueError("Native MatterGen output count does not match its budget")
            raw_archive = generation / "budgeted_inputs.zip"
            original_hashes = {}
            with ZipFile(raw_archive, "w") as archive:
                for i in range(GENERATION):
                    path = by_index.get(i)
                    if path is None:
                        archive.writestr(f"gen_{i}.cif", "# Decode failed for this allocated generation slot.\n")
                    else:
                        original_hashes[i] = sha(path)
                        archive.write(path, f"gen_{i}.cif")
            rows = parse_outputs(raw_archive, generation / "candidate_pool", GENERATION,
                                 candidate_prefix=f"exp006_{system.replace('-', '')}_{seed}")
            for row in rows:
                i = row["generation_index"]
                if i in original_hashes and row["cif_sha256"] != original_hashes[i]:
                    raise ValueError("CIF changed during import")
            save(generation / "candidate_manifest.json", rows)
            metadata = {
                **config,
                "actual_generated_count": len(rows),
                "exported_originals": len(by_index),
                "failed_decode_slots": sorted(set(range(GENERATION)) - set(by_index)),
                "native_metadata": native,
            }
            save(generation / "generation_metadata.json", metadata)
            return {"key": key, "directory": str(out), "metadata": metadata,
                    "wall_seconds": perf_counter() - start}

        return self.journal.run("import_generation:" + key, config, import_generated)


def load_study(arm, stage):
    root = STUDY / arm
    root.mkdir(parents=True, exist_ok=True)
    benchmark = read(FROZEN / "benchmark.json")
    ref = read(FROZEN / "references.json")
    config = {
        "experiment_id": "phase43-seed103-paired-generator-substitution",
        "variants": ["fixed"], "rounds": 4,
        "generation_per_round": GENERATION, "evaluation_per_round": SELECTED,
        "seed": SEED, "physical": benchmark["physical"],
    }
    config["physical"]["element_config"] = str(UPSTREAM / config["physical"]["element_config"])
    actions = {entry["chemical_system"]: entry["action"] for entry in ref["systems"]}
    pool = {
        "executable_systems": list(SYSTEMS),
        "actions": [{**actions[s], "artifact_directory": str(UPSTREAM / "benchmark/phase4-v1/references" / s)}
                    for s in SYSTEMS],
    }
    paths = {
        "chgnet": str(PROJECT / "python_deps/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar"),
        "mattersim": str(PROJECT.parents[1] / "weights/mattersim-v1.0.0-1M.pth"),
        "energy_cache": str(root / "energy_cache"),
        "novelty_reference": str(PROJECT / "weights/reference_TRI2024correction.gz"),
    }
    novelty_path = PROJECT / "weights/tri2024-target-entries.json"
    if sha(novelty_path) != "627ad0540330eefabcabf82cdfcc58dcfe36492ba472ff2ffa62e8a0aaef57bb":
        raise ValueError("TRI2024 targeted novelty extract hash mismatch")
    novelty_raw = read(novelty_path)
    if "entries" in novelty_raw:
        if novelty_raw.get("reference_sha256") != ref["dataset"]["sha256"]:
            raise ValueError("Target novelty extract has wrong reference identity")
        novelty_raw = novelty_raw["entries"]
    if set(novelty_raw) != set(SYSTEMS):
        raise ValueError("The exact four chemical systems are required in the novelty extract")
    novelty = {
        system: [SimpleNamespace(structure=Structure.from_dict(entry["structure"]), entry_id=entry["entry_id"])
                 for entry in records]
        for system, records in novelty_raw.items()
    }
    for entries in novelty.values():
        for entry in entries:
            entry.composition = entry.structure.composition
    journal = Journal(root)
    with journal.lock():
        pipe = CandidatePoolPipeline(root, pool, config["physical"], paths, journal, arm, novelty)
        try:
            runner = MethodRunner(root, config, pool, FixedSchedule(),
                                  CheckedPhysics(pipe, GENERATION, SELECTED), journal)
            if stage == "search":
                runner.search()
                selections = []
                for rd in runner.load_rounds("fixed"):
                    for j, row in enumerate(rd["screening"]["selected"]):
                        c = Path(rd["generation"]["directory"]) / "generation/candidate_pool" / row["cif_path"]
                        selections.append({"candidate_id": row["candidate_id"], "cif_path": str(c),
                                           "slot_index": (rd["round"] - 1) * SELECTED + j})
                save(root / "selected.json", {"selected": selections})
            else:
                for model in ARMS:
                    other = STUDY / model
                    peer = MethodRunner(other, config, pool, None, None, Journal(other))
                    peer.verify_complete("fixed")
                runner.final_evaluate()
        finally:
            pipe.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("stage", choices=("search", "final"))
    a = p.parse_args()
    load_study(a.arm, a.stage)
