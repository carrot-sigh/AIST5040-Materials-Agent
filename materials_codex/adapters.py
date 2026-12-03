"""Stage-local access to verified historical measurements or the frozen live calculators."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from materials_agent.search.crn_pool import PoolKey, sha, verify_pool
from materials_agent.search.hybrid_runner_v3 import V3Runner
from materials_agent.search.journal import digest, save
from workflow_bench.archive import METHODS, ROOT, load, require, source


@dataclass
class Round:
    key: PoolKey
    directory: Path
    generation: dict
    origin: Path
    method: str = ""
    historical_round: int = 0
    record: dict | None = None
    screening: dict | None = None


class ReplayAdapter:
    def __init__(self, archive, seed, root):
        self.archive, self.seed, self.root = archive, seed, root
        archive.descriptor(seed)
        self.runner = V3Runner(root, archive.runner_config(seed), archive.safe_pool, None, None, None)
        # Pick the longest contiguous same-system witness, breaking ties by frozen method order.
        # The funnel consults previous pools and relaxed structures only within that system.
        self.routes = {}
        for method in METHODS:
            by_system = defaultdict(list)
            folder = archive.folder(seed, method)
            if (folder / f"trajectories/{method}/round-1.json").is_file():
                identity = load(folder / "run_identity.json")
                expected = archive.runner_config(seed)
                cfg = identity["config"]
                require(identity["pool_sha256"] == digest(archive.safe_pool)
                        and cfg["variants"] == [method]
                        and all(cfg.get(k) == v for k, v in expected.items()
                                if k not in ("variants", "phase7_feedback")), "historical_method_protocol")
            for n in range(1, 5):
                path = folder / f"trajectories/{method}/round-{n}.json"
                if not path.is_file():
                    break
                row = load(path)
                key = PoolKey(**row["generation"]["crn"]["crn_pool_key"])
                arm = key.chemical_system
                require(key.seed == seed and row["chemical_system"] == arm and
                        key.pull_index == len(by_system[arm]), "archive_arm_prefix")
                by_system[arm].append((method, n))
            for arm, route in by_system.items():
                if len(route) > len(self.routes.get(arm, ())):
                    self.routes[arm] = route

    def coverage(self, pulls):
        return sorted(arm for arm, route in self.routes.items() if pulls[arm] < len(route))

    def generate(self, key):
        method, number = self.routes[key.chemical_system][key.pull_index]
        rec, actual, directory, origin = self.archive.search_record(self.seed, number, method)
        require(actual == key and Path(rec["generation"]["directory"]) == directory, "crn_identity")
        meta = rec["generation"]["metadata"]
        require(meta["status"] == "success" and meta["synthetic"] is False
                and meta["actual_generated_count"] == 16 and meta["config"]["seed"] == key.generation_seed
                and meta["config"]["chemical_system"] == key.chemical_system
                and all(meta["config"].get(k) == v for k, v in self.archive.plan["generator"].items())
                and digest({"configuration": self.archive.plan["generator"], "checkpoint": meta["checkpoint_sha256"],
                    "checkpoint_config": meta["checkpoint_config_sha256"], "pool_size": 16,
                    "adapter": sha(ROOT / "src/materials_agent/tools/mattergen_conditioned.py")}) == key.generator_config_hash,
                "generator_identity")
        return Round(key, directory, rec["generation"], origin, method, number, rec)

    def screen(self, rd):
        return rd.record["screening"]

    def evaluate(self, rd, backend, number):
        bundles = self.archive.physical_rows(self.seed, rd.historical_round, backend, rd.record,
                                              rd.key, rd.directory, rd.method)
        # Reference-relative collision lists are observations on exact relaxed inputs.
        # Check against the sealed trajectory too. Never import historical session credit.
        archived = (rd.record["candidates"] if backend == "chgnet" else
                    load(self.archive.folder(self.seed, rd.method) / f"final/{rd.method}/round-{rd.historical_round}.json"))
        refs = []
        for (raw, occurrence, sources), annotated in zip(bundles, archived):
            hits = raw["novelty_collision_ids"]
            require(hits == annotated["novelty_collision_ids"], "novelty_collision_identity")
            if raw["energy_record"]["status"] == "success":
                require(annotated["components"]["novel"] is (not hits), "novelty_verdict")
                raw["components"]["novel"] = not hits
            refs.append({"physical_identity": occurrence.physical_identity.model_dump(),
                         "source": sources[0].model_dump(), "annotation": sources[1].model_dump(),
                         "reference": sources[3].model_dump()})
        rows = self.runner.annotate([b[0] for b in bundles], "codex", number, backend)
        return rows, refs

    def close(self):
        self.archive.close()


class LiveAdapter:
    """Instantiated only by an operator-authorized live stdio process."""
    def __init__(self, archive, seed, root, allowed):
        import os
        import shutil
        from materials_agent.evaluation.reference_loader import TRI2024_SHA256
        from materials_agent.evaluation.v3.discovery_pilot import model_identity
        from materials_agent.search.journal import Journal
        import torch
        self.archive, self.seed, self.root, self.allowed = archive, seed, root, allowed
        self.paths = {**archive.benchmark["paths"], "energy_cache": str(root / "energy_cache")}
        self.checkpoint = Path(self.paths["mattergen"])
        identity = {"configuration": archive.plan["generator"], "checkpoint": sha(self.checkpoint / "checkpoints/last.ckpt"),
                    "checkpoint_config": sha(self.checkpoint / "config.yaml"), "pool_size": 16,
                    "adapter": sha(ROOT / "src/materials_agent/tools/mattergen_conditioned.py")}
        require(digest(identity) == archive.identity["generator_config_hash"], "generator_weights_or_config")
        require(sha(archive.novelty_path) == TRI2024_SHA256, "novelty_reference_identity")
        require(all(arm in archive.actions for arm in allowed) and bool(allowed), "authorized_scope")
        for backend in ("chgnet", "mattersim"):
            identity = model_identity(backend, Path(self.paths[backend]), "cuda:0")
            require(all(archive.reference(arm, backend)[0] == identity for arm in allowed), "model_reference_identity")
        require(os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit() and torch.cuda.is_available()
                and torch.cuda.device_count() == 1, "one_allocated_gpu_required")
        require(shutil.disk_usage(root).free >= 4 * 1024**3, "live_output_space")
        self.journal = Journal(root)
        self.runner = V3Runner(root, archive.runner_config(seed), archive.safe_pool, None, None, None)
        self.pipelines = {}

    def coverage(self, pulls):
        return sorted(self.allowed)

    def pipeline(self, backend):
        if backend == "mattersim" and "chgnet" in self.pipelines:
            self.pipelines.pop("chgnet").inner.close()
        if backend not in self.pipelines:
            from materials_agent.search.v3_funnel import V3PhysicalPipeline
            from materials_agent.search.worker_v2 import CheckedPhysics
            pool = {"actions": [self.archive.actions[s] for s in self.allowed]}
            physical = V3PhysicalPipeline(self.root, pool, self.archive.config, self.paths, self.journal,
                       backend=backend, variant="codex", funnel_mode=self.archive.plan["funnel_mode"], evaluation_slots=4)
            self.pipelines[backend] = CheckedPhysics(physical, 16, 4)
        return self.pipelines[backend]

    def generate(self, key):
        from materials_agent.search.crn_physics import CRNPhysicalAdapter
        generator = CRNPhysicalAdapter(self.pipeline("chgnet"), self.root, self.root / "crn",
                                       self.checkpoint, self.archive.plan["generator"])
        path = self.root / "reservations" / (key.identifier + ".json")
        reservation = {"generation_slots": 16, "crn_pool_key": asdict(key)}
        save(path, reservation)
        gen = generator.generate_reserved(key, path, reservation)
        folder = Path(gen["directory"])
        return Round(key, folder, gen, folder / "generation/pool_manifest.json")

    def screen(self, rd):
        return self.pipeline("chgnet").screen(rd.generation, rd.key.chemical_system)

    def evaluate(self, rd, backend, number):
        raw = self.pipeline(backend).evaluate(rd.generation, rd.key.chemical_system, rd.screening, backend)
        model, version, ref_id, ref_src = self.archive.reference(rd.key.chemical_system, backend)
        refs = []
        for i, (r, selected) in enumerate(zip(raw, rd.screening["selected"])):
            energy = r["energy_record"]
            require(r["original_cif_sha256"] == selected["cif_sha256"] and r["backend"] == backend
                    and energy["calculation_identity"]["model"] == model, "live_input_or_model")
            if r["hull_sensitivity"]["expanded_all"].get("valid"):
                require(r["hull_sensitivity"]["expanded_all"]["reference_hull_version"] == version, "live_reference")
            refs.append({"physical_identity": {"original_cif_sha256": r["original_cif_sha256"],
                         "input_structure_sha256": energy["input_structure_sha256"], "backend": backend,
                         "weight_sha256": model["checkpoint_sha256"], "reference_sha256": ref_id,
                         "scientific_protocol_sha256": self.archive.protocol},
                         "source": source(rd.directory / f"{backend}_candidate_results.json", f"/{i}").model_dump(),
                         "reference": ref_src.model_dump()})
        rows = self.runner.annotate(raw, "codex", number, backend)
        if backend == "chgnet":
            save(self.root / f"trajectories/codex/round-{number}.json",
                 {"chemical_system": rd.key.chemical_system, "generation": rd.generation,
                  "screening": rd.screening, "candidates": rows})
        return rows, refs

    def close(self):
        for checked in self.pipelines.values():
            checked.inner.close()
        self.archive.close()

