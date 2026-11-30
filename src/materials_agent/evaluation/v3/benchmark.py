"""Post-selection S.U.N.P. evaluation; never imported by frozen V2 modules."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import time

from .constraints import ElementConstraintConfig, check_elements
from .eos import EOSConfig, evaluate_eos


@dataclass(frozen=True)
class BenchmarkV3Config:
    run_dir: Path
    output_dir: Path
    mattersim_checkpoint: Path
    reference: Path
    reference_name: str = "Alex-MP-TRI2024"
    reference_version: str = "5244495dd9a979ff71abc7548a0b14b9deb0069a"
    stability_threshold_ev_atom: float = 0.1
    bulk_modulus_threshold_gpa: float = 200.0
    device: str = "cuda:0"
    eos: EOSConfig = EOSConfig()
    element_constraints: ElementConstraintConfig = ElementConstraintConfig()


def _calculator(backend: str, device: str, checkpoint: Path | None = None):
    if backend == "chgnet":
        from chgnet.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator
        return CHGNetCalculator(model=CHGNet.load(), use_device=device)
    if backend == "mattersim":
        from mattersim.forcefield.potential import Potential, MatterSimCalculator
        potential = Potential.from_checkpoint(device=device, load_path=str(checkpoint), load_training_state=False)
        return MatterSimCalculator(potential=potential, device=device)
    raise ValueError(f"unsupported EOS backend {backend}")


def conjunction(values):
    """Strict metric availability: missing components remain unavailable."""
    return None if any(v is None for v in values) else all(values)


def _bool(value):
    return True if value == "True" else False if value == "False" else None


def _hash(path):
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_benchmark_v3(config: BenchmarkV3Config, *, backends=("chgnet", "mattersim")):
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from .eos import relax_equilibrium
    from importlib.metadata import version

    started = time.perf_counter()
    prior_dir = config.run_dir / "benchmark_mattersim"
    old_config = json.loads((prior_dir / "benchmark_config.json").read_text())
    asset_hashes = {"checkpoint_sha256": _hash(config.mattersim_checkpoint),
                    "reference_sha256": _hash(config.reference)}
    if (old_config.get("correction") != "TRI2024"
            or float(old_config.get("stability_threshold_ev_atom", -1)) != config.stability_threshold_ev_atom
            or any(old_config.get(k) != v for k, v in asset_hashes.items())):
        raise ValueError("source MatterSim benchmark differs from the pinned V3 assets/correction configuration")
    with (prior_dir / "per_candidate_results.csv").open(newline="") as handle:
        prior_records = list(csv.DictReader(handle))
    prior = {r["candidate_id"]: r for r in prior_records}
    with (config.run_dir / "relaxation_results.csv").open(newline="") as handle:
        physics_rows = list(csv.DictReader(handle))
    by_id = {r["candidate_id"]: r for r in physics_rows}
    selected = json.loads((config.run_dir / "selected_candidates.json").read_text())
    ids = [r["candidate_id"] for r in selected]
    if len(ids) != len(set(ids)) or len(prior) != len(prior_records) or len(by_id) != len(physics_rows):
        raise ValueError("duplicate candidate IDs in input artifacts")
    source_config = json.loads((config.run_dir / "run_config.json").read_text())
    if source_config.get("synthetic"):
        raise ValueError("V3 scientific evaluation cannot use synthetic physics")
    config.output_dir.mkdir(parents=True, exist_ok=False)
    (config.output_dir / "eos").mkdir()
    rows = []
    for rank, item in enumerate(selected, 1):
        cid = item["candidate_id"]
        physics = by_id.get(cid, {})
        previous = prior.get(cid, {})
        row = {"attempt": rank, "candidate_id": cid, "formula": physics.get("formula"),
               "source_experiment": str(config.run_dir),
               "original_sun": _bool(previous.get("sun")),
               "legacy_energy_above_hull_ev_atom": float(previous["energy_above_hull_ev_atom"]) if previous.get("energy_above_hull_ev_atom") else None,
               "legacy_stable": _bool(previous.get("stable")),
               "legacy_unique": _bool(previous.get("unique")),
               "legacy_novel": _bool(previous.get("novel")),
               "pre_screen_status": "not_evaluated", "elemental_constraint_pass": None,
               "forbidden_elements": [], "failure_reason": None}
        if physics.get("relaxation_status") == "success":
            from ..evaluator import _cif
            source = _cif(config.run_dir, physics.get("relaxed_cif"))
            structure = Structure.from_file(source)
            row.update(check_elements((e.symbol for e in structure.composition.elements), config.element_constraints))
            row["pre_screen_status"] = "pass" if row["elemental_constraint_pass"] else "excluded"
            row["source_cif"] = str(source)
            row["source_sha256"] = _hash(source)
        row["v3_legacy_near_hull"] = (row["legacy_energy_above_hull_ev_atom"] < config.stability_threshold_ev_atom
                                      if row["legacy_energy_above_hull_ev_atom"] is not None else None)
        row["v3_legacy_sun"] = conjunction([row["v3_legacy_near_hull"],row["legacy_unique"],row["legacy_novel"]])
        rows.append(row)
    # All eight receive property measurements even if excluded, for retrospective audit.
    # Evaluation order prioritizes previous SUN hits without changing attempt order.
    ordered = sorted(rows, key=lambda r: (r["original_sun"] is not True, r["attempt"]))
    costs = {}
    for backend in backends:
        tick = time.perf_counter()
        calc = _calculator(backend, config.device, config.mattersim_checkpoint)
        initialization = time.perf_counter()-tick
        for row in ordered:
            cid = row["candidate_id"]
            previous = prior.get(cid, {})
            result = None
            prep = None
            source = None
            try:
                if row.get("source_cif") is None:
                    raise ValueError("successful CHGNet source unavailable")
                if backend == "mattersim":
                    value = previous.get("evaluated_cif")
                    if not value:
                        raise ValueError("independent MatterSim-relaxed source unavailable")
                    source = Path(value)
                    if not source.is_file():
                        source = config.run_dir / source
                    if not source.is_file() or _hash(source) != previous.get("evaluated_sha256"):
                        raise ValueError("MatterSim source missing or differs from frozen benchmark hash")
                else:
                    source = Path(row["source_cif"])
                structure = Structure.from_file(source)
                equilibrium, prep = relax_equilibrium(structure, calc, config.eos)
                equilibrium.to(filename=str(config.output_dir / "eos" / f"{backend}_{cid}_equilibrium.cif"), fmt="cif")
                if prep["converged"]:
                    result = evaluate_eos(equilibrium, calc, config.eos).to_dict()
                else:
                    result = {"status": "equilibrium_nonconvergence", "bulk_modulus_gpa": None,
                              "error": "zero-pressure cell relaxation did not converge"}
            except Exception as exc:
                result = {"status": "failed", "bulk_modulus_gpa": None, "error": f"{type(exc).__name__}: {exc}"}
            record = {"candidate_id": cid, "backend": backend, "source_cif": str(source) if source else None,
                      "source_sha256": _hash(source) if source and source.is_file() else None,
                      "equilibrium_relaxation": prep, "eos": result}
            (config.output_dir / "eos" / f"{backend}_{cid}.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
            bmod = result["bulk_modulus_gpa"]
            row[f"{backend}_bulk_modulus_gpa"] = bmod
            row[f"{backend}_eos_status"] = result["status"]
            row[f"{backend}_property_pass"] = None if bmod is None else bmod > config.bulk_modulus_threshold_gpa
            row[f"{backend}_near_hull"] = None
            row[f"{backend}_sunp"] = None
            print(f"{backend} {cid}: {result['status']}; K={bmod}", flush=True)
        costs[backend] = {"initialization_wall_seconds": initialization,
                          "total_wall_seconds": time.perf_counter()-tick,
                          "eos_calls": len(rows), "nominal_volume_points": len(rows)*config.eos.n_points,
                          "gpu_kernel_seconds": None}
        del calc
    for row in rows:
        # A distinct diagnostic explicitly reuses the older DFT-reference hull protocol.
        # It is not the strict, same-model-energy V3 benchmark required by the proposal.
        row["legacy_mattersim_sunp_diagnostic"] = conjunction([
            row["elemental_constraint_pass"],row["v3_legacy_near_hull"],row["legacy_unique"],
            row["legacy_novel"],row.get("mattersim_property_pass")])
    metadata = {
        "schema_version": 3, "run_dir": str(config.run_dir), "device": config.device,
        "eos": asdict(config.eos), "bulk_modulus_threshold_gpa": config.bulk_modulus_threshold_gpa,
        "stability_threshold_ev_atom_strictly_less_than": config.stability_threshold_ev_atom,
        "element_constraints": {"policy_status": "provisional explicit default, pending proposal list confirmation",
                                "forbidden_elements": sorted(config.element_constraints.forbidden_elements),
                                "allowed_elements": (sorted(config.element_constraints.allowed_elements)
                                                     if config.element_constraints.allowed_elements is not None else None)},
        "assets": {**asset_hashes, "checkpoint": str(config.mattersim_checkpoint), "reference": str(config.reference)},
        "source_benchmark_config": old_config,
        "versions": {name: version(name) for name in ("pymatgen","ase","chgnet","mattersim","numpy","scipy","torch")},
        "protocol": "7 points .94-1.06 V0; model-specific zero-pressure cell preparation then fixed-shape ionic-only sampling; BM3 fit; all-point convergence required",
        "strict_hull_status": "unavailable: pinned TRI2024 phases are DFT/TRI-corrected energies, not consistently rescored by either ML calculator",
        "legacy_hull_status": "MatterGen-compatible MatterSim/TRI2024 estimate retained as explicitly separate diagnostic; no CHGNet energies mixed into it",
        "source_sun_reused": True, "source_benchmark_labels_available_to_planners": False,
    }
    (config.output_dir / "benchmark_v3_config.json").write_text(json.dumps(metadata, indent=2)+"\n")
    (config.output_dir / "per_candidate_sunp_results.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows))
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (config.output_dir / "per_candidate_sunp_results.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows)
    def count(key):
        values = [r.get(key) for r in rows]
        return sum(values) if all(v is not None for v in values) else None
    summary = {
        "candidate_count": len(rows), "original_sun_count": count("original_sun"),
        "v3_legacy_sun_count": count("v3_legacy_sun"),
        "elemental_constraint_pass_count": count("elemental_constraint_pass"),
        "chgnet_sunp_count": None, "mattersim_sunp_count": None,
        "legacy_mattersim_sunp_diagnostic_count": count("legacy_mattersim_sunp_diagnostic"),
        "strict_sunp_unavailable_reason": metadata["strict_hull_status"],
        "backend_costs": costs, "total_wall_seconds": time.perf_counter()-started,
        "eos_failure_counts": {b: sum(r.get(f"{b}_eos_status") != "success" for r in rows) for b in backends},
        "gpu_compute_seconds": None,
    }
    (config.output_dir / "summary_v3.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary
