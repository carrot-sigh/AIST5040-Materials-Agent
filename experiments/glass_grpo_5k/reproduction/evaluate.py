#!/usr/bin/env python3
"""Run the official MatterGen evaluator on one complete unconditional sample set."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


REFERENCE_SHA256 = "c722f72c7d0cd398fc382870f0b731425b54bd4492b089ca36e3119e49f469b5"
SUN_KEY = "frac_novel_unique_stable_structures"
INDEX_KEY = "benchmark_input_index"


def file_hash(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


@contextmanager
def staged_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as file:
        temp_path = Path(file.name)
    try:
        yield temp_path
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_json(path, data):
    with staged_file(path) as stage:
        stage.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_frames(path):
    from ase.io import read

    return read(path, index=":", format="extxyz") if path.stat().st_size else []


def shard_metadata(path):
    return path.with_suffix(path.suffix + ".json")


def invalid_geometry(atoms):
    import numpy as np

    if not len(atoms) or not atoms.pbc.all() or (atoms.numbers <= 0).any():
        return "expected a nonempty, fully periodic crystal with real elements"
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        return "nonfinite coordinates or lattice"
    if np.linalg.matrix_rank(atoms.cell.array) != 3:
        return "singular lattice"
    return None


def bounded_fire(max_steps, exhausted):
    from ase.optimize import FIRE

    class BoundedFIRE(FIRE):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.steps_taken = 0

        def step(self, *args, **kwargs):
            super().step(*args, **kwargs)
            # BatchRelaxer calls step directly, outside ASE's step-counting run loop.
            self.steps_taken += 1

        def converged(self, *args, **kwargs):
            if super().converged(*args, **kwargs):
                return True
            if self.steps_taken >= max_steps:
                # BatchRelaxer only knows whether to release this optimizer's slot.
                exhausted.add(int(self.atoms.info["structure_index"]))
                return True
            return False

    return BoundedFIRE


def relax(args):
    import numpy as np
    from ase.io import write
    from mattergen.evaluation.utils.relaxation import relax_atoms
    from pymatgen.io.ase import AseAtomsAdaptor

    frames = load_frames(args.input)
    stop = len(frames) if args.stop is None else args.stop
    if not 0 <= args.start <= stop <= len(frames):
        raise ValueError(f"Invalid [{args.start}, {stop}) shard for {len(frames)} input frames")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Relaxation input and output must be different files")

    settings = {
        "device": args.device.split(":")[0],
        "potential_sha256": file_hash(args.potential),
        "mattergen": version("mattergen"),
        "mattersim": version("mattersim"),
        "ase": version("ase"),
        "pymatgen": version("pymatgen"),
        "torch": version("torch"),
        "chunk_size": args.chunk_size,
    }
    exhausted = set()
    relaxation_options = {}
    if args.max_relax_steps is not None:
        settings["max_relax_steps"] = args.max_relax_steps
        relaxation_options["optimizer"] = bounded_fire(args.max_relax_steps, exhausted)
    input_hash = file_hash(args.input)
    failed = {}
    with staged_file(args.output) as stage:
        for start in range(args.start, stop, args.chunk_size):
            indices, atoms_to_relax = [], []
            for index in range(start, min(start + args.chunk_size, stop)):
                atoms = frames[index]
                reason = invalid_geometry(atoms)
                if reason is None and len(atoms) > 512:
                    reason = "exceeds the MatterSim BatchRelaxer default atom limit"
                if reason is not None:
                    failed[index] = reason
                    continue
                # Use the same ASE/pymatgen conversion as mattergen-evaluate.
                atoms_to_relax.append(AseAtomsAdaptor.get_atoms(AseAtomsAdaptor.get_structure(atoms)))
                indices.append(index)
            if not atoms_to_relax:
                continue

            exhausted.clear()
            relaxed, energies = relax_atoms(
                atoms_to_relax, device=args.device, potential_load_path=str(args.potential.resolve()),
                **relaxation_options,
            )
            if sorted(int(atoms.info["structure_index"]) for atoms in relaxed) != list(range(len(indices))):
                raise RuntimeError("MatterSim did not return exactly one result per submitted frame")
            successful = []
            for atoms, energy in zip(relaxed, energies, strict=True):
                batch_index = int(atoms.info["structure_index"])
                index = indices[batch_index]
                if batch_index in exhausted:
                    failed[index] = f"MatterSim FIRE did not converge within {args.max_relax_steps} steps"
                    continue
                reason = invalid_geometry(atoms)
                if reason is not None or not np.isfinite(energy):
                    failed[index] = reason or "nonfinite MatterSim energy"
                    continue
                atoms.info = {INDEX_KEY: index, "total_energy": float(energy)}
                successful.append(atoms)
            if successful:
                write(
                    stage, successful, format="extxyz", append=True, write_results=False,
                    columns=["symbols", "positions"],
                )

    write_json(shard_metadata(args.output), {
        "start": args.start,
        "stop": stop,
        "input_sha256": input_hash,
        "output_sha256": file_hash(args.output),
        "settings": settings,
        "failed": failed,
    })


def collect_shards(original, relaxed_paths, input_frames):
    input_hash = file_hash(original)
    settings = None
    coverage, relaxed, failed = set(), {}, {}
    for path in relaxed_paths:
        metadata = json.loads(shard_metadata(path).read_text())
        if metadata["input_sha256"] != input_hash or metadata["output_sha256"] != file_hash(path):
            raise ValueError(f"Input or output hash mismatch for {path}")
        if settings is None:
            settings = metadata["settings"]
        if settings != metadata["settings"]:
            raise ValueError(f"Relaxation settings differ for {path}")

        start, stop = metadata["start"], metadata["stop"]
        if not 0 <= start <= stop <= input_frames:
            raise ValueError(f"Out-of-bounds shard interval for {path}")
        interval = set(range(start, stop))
        if coverage & interval:
            raise ValueError(f"Overlapping shard intervals for {path}")
        coverage.update(interval)
        failed_here = {int(index): reason for index, reason in metadata["failed"].items()}
        frames = load_frames(path)
        relaxed_here = {int(atoms.info[INDEX_KEY]): atoms for atoms in frames}
        if (
            len(relaxed_here) != len(frames)
            or relaxed_here.keys() & failed_here.keys()
            or (relaxed_here.keys() | failed_here.keys()) != interval
        ):
            raise ValueError(f"Missing, duplicated, or out-of-range frame IDs in {path}")
        relaxed.update(relaxed_here)
        failed.update(failed_here)
    if len(coverage) != input_frames:
        raise ValueError(f"Relaxation shards cover {len(coverage)} of {input_frames} original frames")
    return relaxed, failed, settings, input_hash


@contextmanager
def reference_dataset(path, output_dir):
    from mattergen.evaluation.reference.reference_dataset import ReferenceDataset
    from mattergen.evaluation.reference.reference_dataset_serializer import LMDBBackedReferenceDatasetImpl
    from mattergen.evaluation.utils.lmdb_utils import lmdb_read_metadata

    if file_hash(path) != REFERENCE_SHA256:
        raise ValueError("Expected Microsoft's published Alex-MP MP2020 reference snapshot")
    # Stream the official gzip to avoid holding the entire LMDB in RAM during decompression.
    with TemporaryDirectory(prefix="reference_", dir=output_dir) as temp_dir:
        lmdb_path = Path(temp_dir) / "reference.lmdb"
        with gzip.open(path, "rb") as source, lmdb_path.open("wb") as target:
            shutil.copyfileobj(source, target, length=1 << 20)
        name = lmdb_read_metadata(lmdb_path, "name")
        impl = LMDBBackedReferenceDatasetImpl(lmdb_path)
        reference = ReferenceDataset(name=name, impl=impl)
        # The official ReferenceMP2020Correction preset declares this snapshot ordered.
        reference.is_ordered = True
        yield reference


def score(args):
    from mattergen.evaluation.metrics.evaluator import MetricsEvaluator
    from mattergen.evaluation.utils.structure_matcher import DefaultDisorderedStructureMatcher
    from monty.serialization import dumpfn
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
    from pymatgen.io.ase import AseAtomsAdaptor

    original = load_frames(args.original)
    if args.attempted <= 0 or args.attempted < len(original):
        raise ValueError(f"--attempted must be positive and at least {len(original)}")
    relaxed, failed, settings, input_hash = collect_shards(args.original, args.relaxed, len(original))
    args.output.mkdir(parents=True, exist_ok=True)
    indices, structures, initial_structures, energies = [], [], [], []
    with reference_dataset(args.reference, args.output) as reference:
        reference_elements = set(reference.impl.chemical_systems)
        for index, atoms in sorted(relaxed.items()):
            missing = set(atoms.get_chemical_symbols()) - reference_elements
            if missing:
                failed[index] = "missing reference terminal elements " + ",".join(sorted(missing))
                continue
            indices.append(index)
            structures.append(AseAtomsAdaptor.get_structure(atoms))
            initial_structures.append(AseAtomsAdaptor.get_structure(original[index]))
            energies.append(float(atoms.info["total_energy"]))

        summary = {
            "attempted": args.attempted,
            "exported": len(original),
            "relaxed": len(relaxed),
            "scored": len(indices),
            "input_sha256": input_hash,
            "reference_sha256": REFERENCE_SHA256,
            "energy_correction_scheme": "MP2020",
            "structure_matcher": "disordered",
            "settings": settings,
            "omitted_by_sampler_or_exporter": args.attempted - len(original),
            "unsuccessful_exported_frames": dict(sorted(failed.items())),
        }
        if not indices:
            write_json(args.output / "summary.json", {
                **summary, "sun_count": 0, "sun_rate_percent": 0.0,
                "official_metrics_available": False,
            })
            return

        evaluator = MetricsEvaluator.from_structures_and_energies(
            structures=structures,
            energies=energies,
            original_structures=initial_structures,
            reference=reference,
            structure_matcher=DefaultDisorderedStructureMatcher(),
            energy_correction_scheme=MaterialsProject2020Compatibility(),
            n_failed_jobs=args.attempted - len(indices),
        )
        metrics_path = args.output / "metrics.json"
        with staged_file(metrics_path) as staged_metrics:
            metrics = evaluator.compute_metrics("all", save_as=staged_metrics)
            if SUN_KEY not in metrics:
                raise RuntimeError("MatterGen did not produce a SUN metric. Check reference coverage.")
        details = evaluator.as_dataframe(metrics="all")
        details[INDEX_KEY] = indices
        with staged_file(args.output / "detailed_metrics.json") as stage:
            dumpfn(details.to_dict("list"), stage)

    sun_count = int(details["novel_unique_stable"].sum())
    if abs(metrics[SUN_KEY] - sun_count / args.attempted) > 1e-12:
        raise RuntimeError("MatterGen aggregate and per-structure SUN results disagree")
    write_json(args.output / "summary.json", {
        **summary, "sun_count": sun_count, "sun_rate_percent": 100 * metrics[SUN_KEY],
        "official_metrics_available": True,
    })


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=positive, default=2, help="CPU threads per process")
    commands = parser.add_subparsers(required=True)

    relax_parser = commands.add_parser("relax", help="Relax one range of an extxyz file")
    relax_parser.add_argument("--input", type=Path, required=True)
    relax_parser.add_argument("--output", type=Path, required=True, help="Relaxed extxyz path")
    relax_parser.add_argument("--potential", type=Path, required=True)
    relax_parser.add_argument("--device", default="cuda")
    relax_parser.add_argument("--start", type=int, default=0)
    relax_parser.add_argument("--stop", type=int, help="Exclusive upper input frame index")
    relax_parser.add_argument("--chunk-size", type=positive, default=128)
    relax_parser.add_argument(
        "--max-relax-steps", type=positive, help="Optional per-structure FIRE step limit",
    )
    relax_parser.set_defaults(action=relax)

    score_parser = commands.add_parser("score", help="Score all relaxed shards for one model jointly")
    score_parser.add_argument("--original", type=Path, required=True)
    score_parser.add_argument("--relaxed", type=Path, nargs="+", required=True)
    score_parser.add_argument("--attempted", type=positive, required=True)
    score_parser.add_argument("--reference", type=Path, required=True)
    score_parser.add_argument("--output", type=Path, required=True, help="Metrics directory")
    score_parser.set_defaults(action=score)

    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    args.action(args)


if __name__ == "__main__":
    main()
