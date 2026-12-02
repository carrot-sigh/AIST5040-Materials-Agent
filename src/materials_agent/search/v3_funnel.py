"""Opt-in hard-filtered CHGNet signed single-point funnel."""
import json
import math
from pathlib import Path
from time import perf_counter

from ase.neighborlist import neighbor_list
import numpy as np
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from materials_agent.evaluation.reference_loader import load_reference
from materials_agent.evaluation.v3.constraints import ElementConstraintConfig
from materials_agent.evaluation.v3.discovery_pilot import prescreen

from .correction_v2 import LocalFailure
from .hybrid_physics_v25 import StagePhysicalPipeline
from .journal import save
from .physics import _hash


def funnel_score(distance, maximum_force):
    if not math.isfinite(distance) or not math.isfinite(maximum_force) or maximum_force < 0:
        raise ValueError("invalid single-point hull distance or force")
    return distance + .02 * max(0., maximum_force - .50)


def select_signed(rows, budget=4):
    if budget != 4:
        raise ValueError("V3 requires exactly four full evaluation slots")
    geometry = [row for row in rows if row["v3_prefilter"]["geometry_eligible"]]
    if len({row["candidate_id"] for row in geometry}) != len(geometry):
        raise ValueError("duplicate candidate IDs in V3 pool")
    if len(geometry) < budget:
        raise LocalFailure("insufficient_element_geometry_candidates")
    stage1 = [row for row in geometry if row["v3_prefilter"]["pass"]]
    ranked = sorted(stage1, key=lambda row: (row.get("funnel_score", math.inf), row["candidate_id"]))
    # Tight eligibility is relaxed only for the final backfill, in frozen generation order.
    return (ranked + [row for row in geometry if not row["v3_prefilter"]["pass"]])[:budget]


class V3PhysicalPipeline(StagePhysicalPipeline):
    def __init__(self, root, pool, config, paths, journal, *, backend, funnel_mode, **kwargs):
        if funnel_mode != "signed_sp_hull_v3":
            raise ValueError("unknown V3 funnel mode")
        actions = []
        for action in pool["actions"]:
            reference = action["backends"][backend]
            actions.append({"chemical_system": action["chemical_system"],
                            "artifact_directory": reference["artifact_directory"],
                            "frozen_manifest_sha256": reference["frozen_manifest_sha256"],
                            "backends": {backend: reference}})
        super().__init__(root, {"actions": actions}, config, paths, journal, backend=backend, **kwargs)

    def _history(self, system):
        seen = {}
        for path in sorted((self.root / "trajectories" / self.variant).glob("round-*.json")):
            previous = json.loads(path.read_text())
            if previous["chemical_system"] != system:
                continue
            source = Path(previous["generation"]["directory"]) / "generation/candidate_pool"
            history = [(source / row["cif_path"], row["cif_sha256"], row["formula"])
                       for row in previous["screening"]["rows"] if row["v3_prefilter"]["geometry_eligible"]]
            for row in previous["candidates"]:
                if row["backend"] != "chgnet":
                    raise ValueError("V3 screening history must originate from CHGNet")
                energy = row["energy_record"]
                if energy["status"] == "success":
                    history.append((Path(energy["relaxed_cif"]), energy["relaxed_cif_sha256"], row["formula"]))
            for cif, receipt, formula in history:
                if _hash(cif) != receipt:
                    raise ValueError("historical screening structure changed")
                seen.setdefault(formula, []).append(Structure.from_file(cif))
        return seen

    def _single_point(self, structure, diagram):
        started = perf_counter()
        atoms = AseAtomsAdaptor.get_atoms(structure)
        atoms.calc = self.calculator("chgnet")
        energy = float(atoms.get_potential_energy())
        forces = atoms.get_forces()
        result = {"spe_status": "failed", "error": "ValueError: nonfinite SPE"}
        if math.isfinite(energy) and np.isfinite(forces).all():
            _, distance = diagram.get_decomp_and_e_above_hull(
                PDEntry(structure.composition, energy), allow_negative=True, check_stable=False)
            maximum = float(np.linalg.norm(forces, axis=1).max())
            result = dict(spe_status="success", spe_total_energy_ev=energy,
                          spe_max_force_ev_ang=maximum, spe_signed_hull_distance_ev_atom=float(distance),
                          funnel_score=funnel_score(distance, maximum))
        return {**result, "spe_wall_seconds": perf_counter() - started}

    def screen(self, generation, system):
        if self.backend != "chgnet":
            raise ValueError("independent evaluation cannot screen")
        folder = Path(generation["directory"])
        receipt = folder / "screening_complete.json"
        if receipt.exists():
            return json.loads(receipt.read_text())
        started = perf_counter()
        manifest = json.loads((folder / "generation/candidate_manifest.json").read_text())
        source = folder / "generation/candidate_pool"
        config = {**self.config, "chemical_system": system}
        rows = prescreen(manifest, source, config, ElementConstraintConfig.from_mapping(
            json.loads(Path(config["element_config"]).read_text())))
        seen = self._history(system)
        matcher = StructureMatcher(**config["matcher"])
        if self.reference is None:
            self.reference = load_reference(Path(self.paths["novelty_reference"]))
        novelty = {}
        canonical_system = "-".join(sorted(system.split("-")))
        for entry in self.reference.entries_by_chemsys.get(canonical_system, []):
            novelty.setdefault(entry.composition.reduced_formula, []).append(entry.structure)
        refs = self.frozen[system][1]["chgnet"]["records"]
        diagram = PhaseDiagram([PDEntry(row["composition"], row["total_energy_ev"])
                                for row in refs if row["status"] == "success"])
        for row in rows:
            checks = row["v3_prefilter"] = {"geometry_eligible": False, "run_unique": None,
                                            "alex_mp_novel": None, "pass": False}
            if not all(row.get(key) for key in ("structural_validity", "chemical_system_adherence",
                                                "elemental_constraint_pass")):
                continue
            structure = Structure.from_file(source / row["cif_path"])
            distances = neighbor_list("d", AseAtomsAdaptor.get_atoms(structure), .8, self_interaction=False)
            if any(distance < .8 for distance in distances):
                row["eligible"] = False
                continue
            checks["geometry_eligible"] = True
            formula = row["formula"]
            previous = seen.setdefault(formula, [])
            checks["run_unique"] = not any(matcher.fit(structure, old) for old in previous)
            checks["alex_mp_novel"] = not any(matcher.fit(structure, old) for old in novelty.get(formula, ()))
            previous.append(structure)
            row["eligible"] = checks["pass"] = checks["run_unique"] and checks["alex_mp_novel"]
            if checks["pass"]:
                row.update(self.journal.run(
                    f"spe-v3:{generation['key']}:{row['candidate_id']}",
                    {"source": row["cif_sha256"]}, lambda: self._single_point(structure, diagram)))
        selected = select_signed(rows, self.evaluation_slots)
        save(folder / "screening.json", rows)
        save(folder / "selected_candidates.json", selected)
        result = dict(rows=rows, selected=selected, selection_sha256=_hash(folder / "selected_candidates.json"),
                      screening_counts=dict(hard_filter_survivors=sum(row["v3_prefilter"]["pass"] for row in rows),
                                            single_point_attempts=sum("spe_status" in row for row in rows),
                                            single_point_successes=sum(row.get("spe_status") == "success" for row in rows),
                                            backfill=sum(not row["v3_prefilter"]["pass"] for row in selected),
                                            full_evaluation_slots=len(selected)),
                      spe_wall_seconds=sum(row.get("spe_wall_seconds", 0.) for row in rows),
                      screening_wall_seconds=perf_counter() - started)
        save(receipt, result)
        return result

    def evaluate(self, generation, system, screening, backend):
        result = super().evaluate(generation, system, screening, backend)
        if backend == "chgnet":
            checks = {row["candidate_id"]: row["v3_prefilter"] for row in screening["selected"]}
            for row in result:
                row["v3_prefilter"] = checks[row["candidate_id"]]
        return result
