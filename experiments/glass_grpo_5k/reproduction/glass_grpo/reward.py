"""Compute the MatterGen stable and novel reward flags for GLASS rollouts."""

from contextlib import ExitStack, contextmanager, nullcontext
from functools import lru_cache, wraps
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ase import Atoms
from mattergen.evaluation.metrics.evaluator import MetricsEvaluator
from mattergen.evaluation.utils.structure_matcher import DefaultDisorderedStructureMatcher
from mattersim.applications import batch_relax
from mattersim.applications.batch_relax import BatchRelaxer
from mattersim.forcefield.potential import Potential
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.io.ase import AseAtomsAdaptor

from evaluate import bounded_fire, invalid_geometry, reference_dataset


class GlassReward:
    """Hold the pinned MatterSim potential and Alex-MP reference across reward batches."""

    def __init__(self, potential_path, reference_path, work_dir, device="cuda:0", *,
                 phase_diagram_cache_size=0, profile_relaxation=False, return_details=False):
        if not isinstance(phase_diagram_cache_size, int) or phase_diagram_cache_size < 0:
            raise ValueError("Phase diagram cache size must be a nonnegative integer")
        self.potential_path = Path(potential_path).resolve()
        self.reference_path = Path(reference_path).resolve()
        self.work_dir = Path(work_dir).resolve()
        self.device = device
        self.phase_diagram_cache_size = phase_diagram_cache_size
        self.profile_relaxation = profile_relaxation
        self.return_details = return_details
        self.last_diagnostics = {}
        self._resources = None
        self._reference = None
        self._potential = None
        self._terminal_coverage = {}
        self._phase_diagram_cache = None

    def __enter__(self):
        if self._resources is not None:
            raise RuntimeError("GLASS reward evaluator is already open")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        with ExitStack() as resources:
            self._reference = resources.enter_context(
                reference_dataset(self.reference_path, self.work_dir)
            )
            self._potential = Potential.from_checkpoint(
                device=self.device, load_path=str(self.potential_path), load_training_state=False,
            )
            self._chemical_systems = set(self._reference.impl.chemical_systems)
            self._matcher = DefaultDisorderedStructureMatcher()
            self._correction = MaterialsProject2020Compatibility()
            self._resources = resources.pop_all()
        return self

    def __exit__(self, *exc_details):
        resources, self._resources = self._resources, None
        if self._phase_diagram_cache is not None:
            self._phase_diagram_cache.cache_clear()
            self._phase_diagram_cache = None
        self._reference = self._potential = None
        self._terminal_coverage.clear()
        return resources.__exit__(*exc_details)

    def _has_reference_terminal(self, element):
        if element not in self._terminal_coverage:
            self._terminal_coverage[element] = (
                element in self._chemical_systems
                and any(
                    np.isfinite(entry.energy)
                    for entry in self._reference.impl.get_entries_by_chemsys(element)
                )
            )
        return self._terminal_coverage[element]

    def _compute_stability(self, evaluator):
        capability = evaluator.energy_capability
        if not self.phase_diagram_cache_size:
            return capability.energy_above_hull, evaluator.is_stable

        if self._phase_diagram_cache is None:
            # MatterGen 1.0.3 builds this hull from the fixed reference alone.
            # The self-consistent hull and the generated-entry energies are batch-dependent.
            self._phase_diagram_cache = lru_cache(maxsize=self.phase_diagram_cache_size)(
                capability._get_phase_diagram
            )
        capability._get_phase_diagram = self._phase_diagram_cache
        try:
            return capability.energy_above_hull, evaluator.is_stable
        finally:
            del capability._get_phase_diagram

    @contextmanager
    def _measure_relaxation(self, timings):
        def timed(function, key):
            @wraps(function)
            def call(*args, **kwargs):
                started = perf_counter()
                try:
                    return function(*args, **kwargs)
                finally:
                    timings[key] += perf_counter() - started

            return call

        # The RPC worker evaluates one batch at a time. MatterSim resolves the builder
        # from the batch_relax module and invokes prediction on this Potential instance.
        build_dataloader = batch_relax.build_dataloader
        predict_properties = self._potential.predict_properties
        had_predict_override = "predict_properties" in vars(self._potential)
        self._potential.predict_properties = timed(predict_properties, "potential_predict")
        batch_relax.build_dataloader = timed(build_dataloader, "graph_build")
        try:
            yield
        finally:
            batch_relax.build_dataloader = build_dataloader
            if had_predict_override:
                self._potential.predict_properties = predict_properties
            else:
                del self._potential.predict_properties

    def _relax_batch(self, batch, failed):
        exhausted = set()
        limit = 500
        # Matches MatterGen's relax_atoms; keep only the Potential alive across calls.
        relaxer = BatchRelaxer(
            potential=self._potential,
            filter="EXPCELLFILTER",
            optimizer=bounded_fire(limit, exhausted),
        )
        try:
            with torch.inference_mode(False), torch.enable_grad():
                trajectories = relaxer.relax([atoms for _, _, atoms in batch])
        except (np.linalg.LinAlgError, FloatingPointError, torch.cuda.OutOfMemoryError) as error:
            failure = f"MatterSim relaxation failed ({type(error).__name__})"
        else:
            if set(trajectories) != set(range(len(batch))):
                raise RuntimeError("MatterSim did not return a result for each submitted sample")
            results = []
            for local_index, (index, original, _) in enumerate(batch):
                if local_index in exhausted:
                    failed[index] = f"MatterSim FIRE did not converge within {limit} steps"
                    continue
                atoms = trajectories[local_index][-1]
                energy = float(atoms.info["total_energy"])
                reason = invalid_geometry(atoms)
                if reason or not np.isfinite(energy):
                    failed[index] = reason or "nonfinite MatterSim energy"
                    continue
                try:
                    structure = AseAtomsAdaptor.get_structure(atoms)
                except (ValueError, np.linalg.LinAlgError) as error:
                    failed[index] = f"relaxed crystal conversion failed ({type(error).__name__})"
                    continue
                results.append((index, original, structure, energy))
            return results

        if len(batch) == 1:
            failed[batch[0][0]] = failure
            return []
        middle = len(batch) // 2
        return self._relax_batch(batch[:middle], failed) + self._relax_batch(batch[middle:], failed)

    def evaluate(self, samples: list[Atoms | None]) -> np.ndarray:
        """Return stable and novel flags in sample order, with zeros for failures."""
        if self._resources is None:
            raise RuntimeError("Open the GLASS reward evaluator before calling evaluate")
        started = perf_counter()
        cache_before = self._phase_diagram_cache.cache_info() if self._phase_diagram_cache else None
        flags = np.zeros((len(samples), 2), dtype=bool)
        failed, batch = {}, []
        max_atomic_number = self._potential.model.max_z
        for index, atoms in enumerate(samples):
            if atoms is None:
                failed[index] = "sample could not be exported as a periodic structure"
                continue
            reason = invalid_geometry(atoms)
            if reason:
                failed[index] = reason
                continue
            if len(atoms) > 512 or int(atoms.numbers.max()) > max_atomic_number:
                failed[index] = "sample is outside MatterSim atom count or element coverage"
                continue
            elements = set(atoms.get_chemical_symbols())
            missing = sorted(element for element in elements if not self._has_reference_terminal(element))
            if missing:
                failed[index] = "missing reference terminal elements " + ",".join(missing)
                continue
            try:
                original = AseAtomsAdaptor.get_structure(atoms)
                normalized = AseAtomsAdaptor.get_atoms(original)
            except (ValueError, np.linalg.LinAlgError) as error:
                failed[index] = f"sample crystal conversion failed ({type(error).__name__})"
                continue
            batch.append((index, original, normalized))

        nested_timings = {"graph_build": 0.0, "potential_predict": 0.0} if self.profile_relaxation else {}
        prepared_at = perf_counter()
        profiling = self._measure_relaxation(nested_timings) if self.profile_relaxation and batch else nullcontext()
        with profiling:
            relaxed = self._relax_batch(batch, failed) if batch else []
        relaxed_at = perf_counter()
        timings = {
            "prep": prepared_at - started,
            "relax": relaxed_at - prepared_at,
            "score_setup": 0.0,
            "stability": 0.0,
            "novelty": 0.0,
            **nested_timings,
        }
        hull_energies = [None] * len(samples)
        relaxed_frames = [None] * len(samples) if self.return_details else None
        if relaxed:
            indices, original, structures, energies = zip(*relaxed)
            evaluator = MetricsEvaluator.from_structures_and_energies(
                structures=list(structures),
                energies=list(energies),
                original_structures=list(original),
                reference=self._reference,
                structure_matcher=self._matcher,
                energy_correction_scheme=self._correction,
                n_failed_jobs=len(samples) - len(relaxed),
            )
            setup_at = perf_counter()
            energy_above_hull, stable = self._compute_stability(evaluator)
            stability_at = perf_counter()
            novel = evaluator.is_novel
            timings.update(
                score_setup=setup_at - relaxed_at,
                stability=stability_at - setup_at,
                novelty=perf_counter() - stability_at,
            )
            for index, structure, energy, is_stable, is_novel in zip(
                indices, structures, energy_above_hull, stable, novel, strict=True,
            ):
                if np.isfinite(energy):
                    hull_energies[index] = float(energy)
                    flags[index] = (is_stable, is_novel)
                    if relaxed_frames is not None:
                        atoms = AseAtomsAdaptor.get_atoms(structure)
                        relaxed_frames[index] = {
                            "numbers": atoms.numbers.tolist(), "positions": atoms.positions.tolist(),
                            "cell": atoms.cell.array.tolist(),
                        }
                else:
                    failed[index] = "nonfinite energy above the reference hull"

        cache = {"capacity": self.phase_diagram_cache_size, "hits": 0, "misses": 0, "entries": 0}
        if self._phase_diagram_cache is not None:
            info = self._phase_diagram_cache.cache_info()
            cache.update(
                hits=info.hits - (cache_before.hits if cache_before else 0),
                misses=info.misses - (cache_before.misses if cache_before else 0),
                entries=info.currsize,
            )
        timings["total"] = perf_counter() - started
        self.last_diagnostics = {
            "attempted": len(samples),
            "relaxed": len(relaxed),
            "scored": len(samples) - len(failed),
            "failed": dict(sorted(failed.items())),
            "energy_above_hull_ev_per_atom": hull_energies,
            "timings_sec": timings,
            "phase_diagram_cache": cache,
        }
        if relaxed_frames is not None:
            self.last_diagnostics["relaxed_frames"] = relaxed_frames
        return flags
