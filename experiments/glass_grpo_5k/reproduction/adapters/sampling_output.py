"""Write ordered samples and keep failed attempts in the sample count."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ase import Atoms


def positive_int(value: str) -> int:
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def write_samples(
    output: Path,
    samples: Iterable[Atoms | str | None],
    *,
    requested: int,
    seed: int,
    settings: dict | None = None,
) -> None:
    """Serialize valid frames and record an index and reason for each failed attempt."""
    import numpy as np
    from ase.data import chemical_symbols
    from ase.io.extxyz import write_xyz

    output.parent.mkdir(parents=True, exist_ok=True)
    report = output.with_suffix(output.suffix + ".json")
    invalid_samples = []
    count = 0

    with TemporaryDirectory(prefix=".sampling-", dir=output.parent) as directory:
        temporary = Path(directory)
        with (temporary / output.name).open("w", encoding="utf-8") as stream:
            for index, atoms in enumerate(samples):
                count += 1
                reason = None
                if atoms is None:
                    reason = "no structure"
                elif isinstance(atoms, str):
                    reason = atoms
                elif len(atoms) == 0 or not atoms.pbc.all():
                    reason = "expected a nonempty periodic structure"
                elif not np.isfinite(atoms.cell.array).all() or not np.isfinite(atoms.positions).all():
                    reason = "nonfinite coordinates or cell"
                elif np.linalg.matrix_rank(atoms.cell.array) != 3:
                    reason = "singular cell"
                elif np.any(atoms.numbers <= 0) or np.any(atoms.numbers >= len(chemical_symbols)):
                    reason = "invalid atomic number"
                if reason is not None:
                    invalid_samples.append({"sample_index": index, "reason": reason})
                    continue
                atoms.info["sample_index"] = index
                write_xyz(
                    stream,
                    atoms,
                    columns=["symbols", "positions"],
                    write_results=False,
                )
        if count != requested:
            raise RuntimeError(f"Sampler yielded {count} attempts, expected {requested}")

        summary = {
            "requested": requested,
            "written": requested - len(invalid_samples),
            "invalid": len(invalid_samples),
            "invalid_indices": [item["sample_index"] for item in invalid_samples],
            "invalid_samples": invalid_samples,
            "seed": seed,
        }
        if settings is not None:
            summary["settings"] = settings
        (temporary / report.name).write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        (temporary / output.name).replace(output)
        (temporary / report.name).replace(report)
    print(f"Wrote {summary['written']}/{requested} structures to {output}", flush=True)
