"""Stage-local physical inputs and an opt-in, CPU-only candidate funnel."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from materials_agent.evaluation.reference_loader import load_reference
from materials_agent.evaluation.v3.constraints import ElementConstraintConfig
from materials_agent.evaluation.v3.discovery_pilot import model_identity, prescreen
from .journal import digest, save
from .physics import PhysicalPipeline, _hash


@dataclass(frozen=True)
class FunnelConfig:
    enable_prefilter: bool = False
    prefilter_min_distance_ang: float = .7
    enable_candidate_rerank: bool = False

    def __post_init__(self):
        if (type(self.enable_prefilter) is not bool or type(self.enable_candidate_rerank) is not bool
                or not math.isfinite(self.prefilter_min_distance_ang) or self.prefilter_min_distance_ang < .5
                or (self.enable_candidate_rerank and not self.enable_prefilter)):
            raise ValueError("invalid candidate funnel settings")


@dataclass(frozen=True)
class RerankCandidate:
    candidate_id: str
    formula: str
    volume_per_atom_ang3: float
    prefilter_pass: bool


def select_prefiltered(rows, budget, reranker=None):
    """Preserve hard eligibility and pass-first ordering; fall back only on soft failures."""
    if type(budget) is not int or not 0 <= budget <= 4:
        raise ValueError("invalid high-cost evaluation budget")
    eligible = [r for r in rows if r["eligible"]]
    ids = [r["candidate_id"] for r in eligible]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate eligible screening candidate IDs")
    if reranker is not None and eligible:
        ranked = list(reranker(tuple(RerankCandidate(r["candidate_id"], r["formula"],
                                                   r["prefilter"]["volume_per_atom_ang3"], r["prefilter"]["pass"])
                                     for r in eligible)))
        if len(ranked) != len(ids) or set(ranked) != set(ids):
            raise ValueError("reranker must return a permutation of eligible candidate IDs")
        by_id = dict(zip(ids, eligible))
        eligible = [by_id[key] for key in ranked]
    return sorted(eligible, key=lambda r: not r["prefilter"]["pass"])[:budget]


class StagePhysicalPipeline(PhysicalPipeline):
    def __init__(self, root, pool, config, paths, journal, *, backend, variant,
                 funnel=None, evaluation_slots=4, reranker=None):
        if backend not in ("chgnet", "mattersim"):
            raise ValueError("unknown physical stage")
        self.root, self.config, self.journal = Path(root), config, journal
        self.backend, self.variant, self.evaluation_slots = backend, variant, evaluation_slots
        self.funnel = funnel or FunnelConfig()
        if self.funnel.enable_candidate_rerank and reranker is None and backend == "chgnet":
            raise ValueError("candidate reranking requires an explicit hook")
        self.reranker = reranker if self.funnel.enable_candidate_rerank else None
        self.paths = {key: paths[key] for key in (backend, "mattergen", "energy_cache", "novelty_reference")}
        self.calculators, self.reference, self.frozen = {}, None, {}
        # Only this backend's manifest/identity is loaded, even for initialization.
        for action in pool["actions"]:
            directory = Path(action["artifact_directory"])
            manifest = directory / "bounded_reference_manifest.json"
            report = directory / f"{backend}_references.json"
            if _hash(manifest) != action["frozen_manifest_sha256"]:
                raise ValueError("reference manifest changed")
            if _hash(report) != action["backends"][backend]["reference_report_sha256"]:
                raise ValueError("reference report changed")
            data = json.loads(report.read_text())
            if data["model_identity"] != model_identity(backend, Path(paths[backend]), "cuda:0"):
                raise ValueError("reference/model identity mismatch")
            self.frozen[action["chemical_system"]] = (json.loads(manifest.read_text()), {backend: data})

    def round_key(self, system, seed):
        # Do not key search on the opposite backend's pool metadata.
        manifest, reports = self.frozen[system]
        return digest(dict(system=system, seed=seed, config=self.config, funnel=self.funnel.__dict__,
                           reference=manifest, model=reports[self.backend]["model_identity"]))

    def calculator(self, backend):
        if backend != self.backend:
            raise ValueError("calculator is not admitted to this stage")
        return super().calculator(backend)

    def evaluate(self, generation, system, screening, backend):
        if backend != self.backend:
            raise ValueError("evaluation is not admitted to this stage")
        return super().evaluate(generation, system, screening, backend)

    def generate(self, system, seed):
        if self.backend != "chgnet":
            raise ValueError("oracle stage cannot generate candidates")
        return super().generate(system, seed)

    def screen(self, generation, system):
        if self.backend != "chgnet":
            raise ValueError("oracle stage cannot select candidates")
        if not self.funnel.enable_prefilter:
            return super().screen(generation, system)
        out = Path(generation["directory"])
        file = out / "screening_complete.json"
        if file.exists():
            return json.loads(file.read_text())
        manifest = json.loads((out / "generation/candidate_manifest.json").read_text())
        source = out / "generation/candidate_pool"
        config = {**self.config, "chemical_system": system}
        rows = prescreen(manifest, source, config, ElementConstraintConfig.from_mapping(
            json.loads(Path(config["element_config"]).read_text())))
        matcher = StructureMatcher(**config["matcher"])
        seen = {}
        for path in sorted((self.root / "trajectories" / self.variant).glob("round-*.json")):
            past = json.loads(path.read_text())
            if past["chemical_system"] != system:
                continue
            directory = Path(past["generation"]["directory"]) / "generation/candidate_pool"
            history = [(directory / r["cif_path"], r["cif_sha256"], r["formula"])
                       for r in past["screening"]["rows"] if r["eligible"]]
            for row in past["candidates"]:
                if row["backend"] != "chgnet":
                    raise ValueError("prefilter history must be CHGNet-only")
                energy = row["energy_record"]
                if energy["status"] == "success":
                    history.append((Path(energy["relaxed_cif"]), energy["relaxed_cif_sha256"], row["formula"]))
            for cif, sha, formula in history:
                if _hash(cif) != sha:
                    raise ValueError("historical structure changed")
                seen.setdefault(formula, []).append(Structure.from_file(cif))
        if any(r["eligible"] for r in rows) and self.reference is None:
            self.reference = load_reference(Path(self.paths["novelty_reference"]))
        references = {}
        if self.reference is not None:
            for entry in self.reference.entries_by_chemsys.get(system, []):
                references.setdefault(entry.composition.reduced_formula, []).append(entry)
        for row in rows:
            checks = row["prefilter"] = {"pass": False, "geometry_pass": None,
                                         "run_unique": None, "alex_mp_novel": None}
            if not row["eligible"]:
                continue
            crystal = Structure.from_file(source / row["cif_path"])
            checks["geometry_pass"] = crystal.is_valid(tol=self.funnel.prefilter_min_distance_ang)
            if not checks["geometry_pass"]:
                row["eligible"] = False
                continue
            formula = row["formula"]
            checks.update(run_unique=not any(matcher.fit(crystal, s) for s in seen.get(formula, [])),
                          alex_mp_novel=not any(matcher.fit(crystal, e.structure) for e in references.get(formula, [])),
                          volume_per_atom_ang3=crystal.volume / len(crystal))
            checks["pass"] = checks["run_unique"] and checks["alex_mp_novel"]
        selected = select_prefiltered(rows, self.evaluation_slots, self.reranker)
        save(out / "screening.json", rows)
        save(out / "selected_candidates.json", selected)
        result = dict(rows=rows, selected=selected, selection_sha256=_hash(out / "selected_candidates.json"))
        save(file, result)
        return result
