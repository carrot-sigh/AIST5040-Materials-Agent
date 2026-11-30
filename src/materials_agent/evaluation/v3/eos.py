"""Calculator-independent fixed-shape Birch-Murnaghan EOS evaluation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from time import perf_counter
from typing import Any

import numpy as np


EV_A3_TO_GPA = 160.21766208


@dataclass(frozen=True)
class EOSConfig:
    n_points: int = 7
    volume_min_ratio: float = 0.94
    volume_max_ratio: float = 1.06
    fmax_ev_ang: float = 0.03
    max_ionic_steps: int = 300
    fit_rmse_max_ev_atom: float = 0.01
    equilibrium_volume_tolerance_ratio: float = 0.04

    def __post_init__(self):
        if self.n_points < 5:
            raise ValueError("at least five volume points are required for a four-parameter fit")
        if not (0 < self.volume_min_ratio < 1 < self.volume_max_ratio):
            raise ValueError("volume range must straddle V0")
        if self.fmax_ev_ang <= 0 or self.max_ionic_steps < 1 or self.fit_rmse_max_ev_atom <= 0:
            raise ValueError("invalid EOS convergence or fit-quality configuration")


@dataclass
class EOSResult:
    status: str
    bulk_modulus_gpa: float | None
    sampled_volumes_ang3: list[float]
    total_energies_ev: list[float | None]
    ionic_converged: list[bool | None]
    ionic_steps: list[int | None]
    point_errors: list[str | None]
    equilibrium_volume_ang3: float | None
    minimum_energy_ev: float | None
    pressure_derivative: float | None
    fit_rmse_ev_atom: float | None
    fit_max_abs_residual_ev_atom: float | None
    fit_quality_pass: bool | None
    runtime_seconds: float
    config: dict
    error: str | None = None
    point_runtime_seconds: list[float] | None = None
    point_max_force_ev_ang: list[float | None] | None = None

    def to_dict(self):
        return asdict(self)


def _bm3(volume, e0, v0, b0_ev_a3, b1):
    eta = (v0 / np.asarray(volume, dtype=float)) ** (2.0 / 3.0)
    x = eta - 1.0
    return e0 + (9.0 * v0 * b0_ev_a3 / 16.0) * (b1 * x**3 + (6.0 - 4.0 * eta) * x**2)


def evaluate_eos(structure: Any, calculator: Any, config: EOSConfig | None = None) -> EOSResult:
    """Relax internal coordinates at fixed isotropically scaled cell, then fit BM3.

    `structure` is a pymatgen Structure and `calculator` is any compatible ASE
    Calculator. The same calculator/model is reused across all volume points.
    Energies are total eV and volumes Å³; bulk modulus is converted to GPa.
    """
    from ase.optimize import FIRE
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.analysis.eos import EOS

    config = config or EOSConfig()
    started = perf_counter()
    ratios = np.linspace(config.volume_min_ratio, config.volume_max_ratio, config.n_points)
    base_atoms = AseAtomsAdaptor.get_atoms(structure)
    v0 = float(base_atoms.get_volume())
    volumes, energies, converged, steps, errors = [], [], [], [], []
    timings, forces = [], []
    for ratio in ratios:
        atoms = base_atoms.copy()
        atoms.calc = calculator
        scale = float(ratio ** (1.0 / 3.0))
        atoms.set_cell(np.asarray(base_atoms.cell) * scale, scale_atoms=True)
        volumes.append(float(atoms.get_volume()))
        point_tick = perf_counter()
        try:
            optimizer = FIRE(atoms, logfile=None)
            did_converge = bool(optimizer.run(fmax=config.fmax_ev_ang, steps=config.max_ionic_steps))
            force = np.asarray(atoms.get_forces(), dtype=float)
            energy = float(atoms.get_potential_energy())
            max_force = float(np.linalg.norm(force, axis=1).max()) if len(force) else 0.0
            valid = did_converge and math.isfinite(energy) and math.isfinite(max_force) and max_force <= config.fmax_ev_ang * 1.001
            energies.append(energy if math.isfinite(energy) else None)
            converged.append(valid)
            steps.append(int(optimizer.nsteps))
            forces.append(max_force if math.isfinite(max_force) else None)
            errors.append(None if valid else f"ionic relaxation did not converge (max force={max_force:.6g} eV/Å)")
        except Exception as exc:
            energies.append(None)
            converged.append(False)
            steps.append(None)
            forces.append(None)
            errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            timings.append(perf_counter() - point_tick)

    def result(status, **kwargs):
        return EOSResult(status=status, bulk_modulus_gpa=None, sampled_volumes_ang3=volumes,
                         total_energies_ev=energies, ionic_converged=converged, ionic_steps=steps,
                         point_errors=errors, equilibrium_volume_ang3=None, minimum_energy_ev=None,
                         pressure_derivative=None, fit_rmse_ev_atom=None,
                         fit_max_abs_residual_ev_atom=None, fit_quality_pass=None,
                         runtime_seconds=perf_counter()-started, config=asdict(config),
                         point_runtime_seconds=timings, point_max_force_ev_ang=forces, **kwargs)

    if not all(converged) or any(value is None for value in energies):
        return result("ionic_nonconvergence", error="one or more volume-point ionic relaxations failed")
    try:
        fit = EOS(eos_name="birch_murnaghan").fit(volumes, energies)
        eqv, e0, b0_gpa, b1 = float(fit.v0), float(fit.e0), float(fit.b0_GPa), float(fit.b1)
        predicted = np.asarray(fit.func(volumes), dtype=float)
        residual = (np.asarray(energies) - predicted) / len(base_atoms)
        rmse = float(np.sqrt(np.mean(residual**2)))
        max_residual = float(np.max(np.abs(residual)))
        within_sample = min(volumes) < eqv < max(volumes)
        volume_shift = abs(eqv - v0) / v0
        fit_quality = (math.isfinite(b0_gpa) and b0_gpa > 0 and math.isfinite(b1)
                       and math.isfinite(rmse) and rmse <= config.fit_rmse_max_ev_atom
                       and np.all(np.isfinite([eqv, e0, max_residual]))
                       and within_sample and volume_shift <= config.equilibrium_volume_tolerance_ratio)
        status = "success" if fit_quality else "fit_quality_failed"
        return EOSResult(
            status=status, bulk_modulus_gpa=b0_gpa if fit_quality else None,
            sampled_volumes_ang3=volumes, total_energies_ev=energies,
            ionic_converged=converged, ionic_steps=steps, point_errors=errors,
            equilibrium_volume_ang3=eqv, minimum_energy_ev=e0, pressure_derivative=b1,
            fit_rmse_ev_atom=rmse, fit_max_abs_residual_ev_atom=max_residual,
            fit_quality_pass=fit_quality, runtime_seconds=perf_counter()-started,
            config=asdict(config),
            point_runtime_seconds=timings, point_max_force_ev_ang=forces,
            error=None if fit_quality else "EOS fit failed configured positivity, bracket, volume-shift, or RMSE checks",
        )
    except Exception as exc:
        return result("fit_failed", error=f"{type(exc).__name__}: {exc}")


def relax_equilibrium(structure, calculator, config: EOSConfig):
    """Model-specific zero-pressure starting structure before fixed-shape sampling."""
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from pymatgen.io.ase import AseAtomsAdaptor
    started = perf_counter()
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calculator
    cell_filter = FrechetCellFilter(atoms)
    optimizer = FIRE(cell_filter, logfile=None)
    ok = bool(optimizer.run(fmax=config.fmax_ev_ang, steps=config.max_ionic_steps))
    record = {"converged": ok, "steps": int(optimizer.nsteps),
              "max_filter_force_ev_ang": float(np.linalg.norm(cell_filter.get_forces(), axis=1).max()),
              "max_atomic_force_ev_ang": float(np.linalg.norm(atoms.get_forces(), axis=1).max()),
              "stress_ev_ang3": np.asarray(atoms.get_stress()).tolist(),
              "total_energy_ev": float(atoms.get_potential_energy()),
              "volume_ang3": float(atoms.get_volume()),
              "runtime_seconds": perf_counter()-started,
              "cell_relaxation": "ASE FrechetCellFilter + FIRE; all cell degrees of freedom; zero pressure"}
    if not np.all(np.isfinite([record["total_energy_ev"], record["volume_ang3"], record["max_filter_force_ev_ang"]])):
        record["converged"] = False
    return AseAtomsAdaptor.get_structure(atoms), record
