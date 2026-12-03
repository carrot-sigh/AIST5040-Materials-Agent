"""Feed exogenous, hash-pinned generator outputs into the unchanged V2 buffer."""

from pathlib import Path

from materials_agent.evaluation.reference_loader import TRI2024_SHA256
from materials_agent.search.crn_pool import sha
from materials_agent.search.journal import digest
from materials_codex.made_plus_v2.planner import route
from materials_codex.made_plus_v2.session import CachedProvider, StudyBuffer
from materials_codex.made_plus_v2.study import PILOT, ROOT, read, verify
from materials_codex.multigenerator.contracts import Generation, Limits, Objective, derived_seed, generation_plan

from .policy import RNG_NAMESPACE


REFERENCE = ROOT / "results/codex_made_plus_v2/run_5voKGNpX"
METHODS = {"R-MG": ("M1", "mattergen"), "R-CH": ("M2", "chemeleon")}
SEEDS = tuple(range(79601, 79606))
STAGES = 8
PURCHASES_PER_STAGE = 2
SCOPE = ROOT / "results/codex_made_plus_random_selectors"


def objective(protocol):
    return Objective(systems=protocol["systems"], limits=Limits(**protocol["limits"], decisions=0))


def schedule(method, seed, obj):
    reference, _ = METHODS[method]
    access_counts = {}
    batches = []
    for stage in range(STAGES):
        args, _ = route(stage, reference, obj.systems, {}, {}, [], seed)
        request = Generation.model_validate(args)
        request_key = digest(request.model_dump())
        access = access_counts.get(request_key, 0)
        access_counts[request_key] = access + 1
        batches.append({"stage": stage, "request": request.model_dump(), "access": access,
                        "seed": derived_seed("matched-v2", seed, request, access),
                        "jobs": [list(job) for job in generation_plan(request, obj)]})
    return batches


def science_identity(archive, systems):
    references = {}
    for arm in systems:
        references[arm] = {}
        for backend in ("chgnet", "mattersim"):
            model, hull, identity, source = archive.reference(arm, backend)
            references[arm][backend] = {"model": model, "hull_version": hull, "identity": identity,
                                        "source": source.model_dump()}
    return {"protocol": archive.protocol, "physical": archive.config, "references": references,
            "novelty_reference": {"path": str(archive.novelty_path.relative_to(ROOT)), "sha256": TRI2024_SHA256}}


class MatchedInputs:
    def __init__(self, folder, method, seed):
        self.folder = Path(folder).resolve()
        if self.folder.parent != SCOPE or method not in METHODS or seed not in SEEDS:
            raise ValueError("unknown_random_selector_allocation")
        self.label = f"{method}-{seed}"
        manifest = read(self.folder / "execution_manifest.json")
        if (manifest["run_id"] != self.folder.name or manifest["rng_namespace"] != RNG_NAMESPACE
                or manifest["allocations"].get(self.label) != [method, seed]):
            raise ValueError("manifest_allocation_mismatch")
        files = {name: self.folder / name for name in ("method_configs.json", "generation_streams.json")}
        if any(sha(path) != manifest["frozen_files"][name] for name, path in files.items()):
            raise ValueError("random_selector_freeze_changed")
        if sha(REFERENCE / "protocol_frozen.json") != manifest["reference_protocol_sha256"]:
            raise ValueError("reference_protocol_changed")
        for name, expected in manifest["implementation_files"].items():
            if sha(ROOT / name) != expected:
                raise ValueError(f"random_selector_source_changed:{name}")
        self.obj = objective(verify(REFERENCE))
        configs = read(files["method_configs.json"])
        self.science = configs["science"]
        self.config = configs["methods"][method]
        if configs["objective"] != self.obj.model_dump():
            raise ValueError("scientific_objective_changed")
        self.reference, self.generator = METHODS[method]
        if self.config["generator_id"] != self.generator or self.config["reference_method"] != self.reference:
            raise ValueError("generator_allocation_mismatch")
        self.source_root = REFERENCE / "episodes" / f"{self.reference}-{seed}" / "generated"
        batches = read(files["generation_streams.json"])[self.label]
        self.schedule = schedule(method, seed, self.obj)
        if [batch["schedule"] for batch in batches] != self.schedule:
            raise ValueError("frozen_generation_schedule_changed")
        self.batches = {(digest(batch["schedule"]["request"]), batch["schedule"]["access"]): batch
                        for batch in batches}

    def source(self, relative):
        path = (self.source_root / relative).resolve()
        if not path.is_relative_to(self.source_root.resolve()):
            raise ValueError("generation_source_out_of_scope")
        return path

    def verify_sources(self):
        for batch in self.batches.values():
            for relative, expected in batch["receipts"].items():
                if sha(self.source(relative)) != expected:
                    raise ValueError(f"generation_receipt_changed:{relative}")
            for row in batch["rows"]:
                if row.get("path") and sha(self.source(row["path"])) != row["expected_sha"]:
                    raise ValueError(f"generation_cif_changed:{row['path']}")


class MatchedProvider(CachedProvider):
    def __init__(self, root, experiment_seed, inputs):
        super().__init__(root, "live", experiment_seed, PILOT)
        self.episode = experiment_seed
        self.inputs = inputs
        self.cache = root / "physical_cache"
        self.hit = False

    def capabilities(self):
        return {self.inputs.generator: {**self.inputs.config["capabilities"], "available": True,
                                       "runtime": "matched_archived_generation"}}

    def generate(self, request, jobs, seed, access, dest):
        # CachedProvider derives this CRN seed in live V2. Here it indexes the realized stream.
        effective_seed = derived_seed("matched-v2", self.episode, request, access)
        batch = self.inputs.batches[digest(request.model_dump()), access]
        spec = batch["schedule"]
        if effective_seed != spec["seed"] or [list(job) for job in jobs] != spec["jobs"]:
            raise ValueError("generation_crn_or_jobs_changed")
        rows = []
        for original in batch["rows"]:
            row = dict(original)
            if row.get("path"):
                row["path"] = str(self.inputs.source(row["path"]))
            rows.append(row)
        # Buffer.generate charges each attempt, verifies bytes and recomputes eligibility.
        return rows


class MatchedBuffer(StudyBuffer):
    def __init__(self, root, method, seed, inputs):
        super().__init__(root, "live", seed, method, inputs.obj, PILOT, [inputs.generator],
                         cache=root / "physical_cache")
        self.engine.close()
        self.engine = MatchedProvider(self.root, seed, inputs)

    def verify_science(self, expected):
        if science_identity(self.engine.a, self.obj.systems) != expected:
            raise ValueError("scientific_pipeline_identity_changed")

    def unscreened_cifs(self):
        with self.lock():
            return [cid for cid, c in self.s["candidates"].items() if c["status"] == "eligible" and c["spe"] is None]

    def eligible_cifs(self):
        with self.lock():
            if self.s["stage"] != "open":
                raise ValueError("search_is_sealed")
            bought = set(self.s["order"])
            return {cid: c["original_cif_hash"] for cid, c in sorted(self.s["candidates"].items())
                    if c["status"] == "eligible" and cid not in bought}
