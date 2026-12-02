"""Encode a reproducible MP-20 training reference with the frozen GLASS encoder."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import warnings
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np
import torch
from glass.data import NMAX, SOURCES, SPLITS, cell_tokens, tokenize
from glass.models import NUM_TYPES
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SymmetryUndeterminedError
from torch.nn.functional import one_hot

from .glass_model import GlassModel, load_glass

if TYPE_CHECKING:
    from ase import Atoms


MP20_CSV_BYTES = 134_631_081
MP20_CSV_SHA256 = "35fffbbae5a9a3f568a1a0d588604202093bc0d89221b05750a20d3b270c25b3"


def _tokenize(structure: Structure, identifier: str):
    try:
        structure = structure.get_reduced_structure()
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        pass
    numbers = structure.atomic_numbers
    frac = structure.frac_coords
    lengths, angles = structure.lattice.abc, structure.lattice.angles
    try:
        _, types, coords, cell = tokenize(("mp20", identifier, numbers, frac, lengths, angles))
    except (SymmetryUndeterminedError, ValueError, np.linalg.LinAlgError):
        # The encoder is permutation-invariant. Preserve the valid cell when
        # rounding or symmetry finding prevents canonical atom ordering.
        types = torch.zeros(NMAX["mp20"], dtype=torch.long)
        coords = torch.zeros(NMAX["mp20"], 3)
        types[:len(numbers)] = torch.as_tensor(numbers, dtype=torch.long)
        coords[:len(numbers)] = torch.as_tensor(frac, dtype=torch.float32).remainder(1)
        cell = torch.from_numpy(cell_tokens(lengths, angles))
    return types, coords, cell


@torch.no_grad()
def _encode_tokens(model: GlassModel, tokens: Sequence, batch_size: int):
    if not tokens:
        return (
            torch.empty((0, model.latent_dim), device=model.device, dtype=torch.float32),
            torch.empty((0, NUM_TYPES - 1), device=model.device, dtype=torch.float32),
        )
    structures, compositions = [], []
    for start in range(0, len(tokens), batch_size):
        types, coords, cells = (
            torch.stack(tuple(torch.as_tensor(value) for value in values)).to(model.device)
            for values in zip(*tokens[start:start + batch_size], strict=True)
        )
        padding = types == 0
        with torch.autocast(model.device.type, enabled=False):
            latent = model.autoencoder.encoder(types, coords, padding, cells)
            structures.append((latent - model._latent_mean) / model._latent_std)
        counts = one_hot(types, num_classes=NUM_TYPES).sum(dim=1)[:, 1:]
        compositions.append(counts.float() / (~padding).sum(dim=1, keepdim=True))
    return torch.cat(structures), torch.cat(compositions)


def encode_features(
    model: GlassModel, structures: Sequence[Atoms], *, batch_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return standardized GLASS latents and atomic fractions in input order."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    tokens = [
        _tokenize(AseAtomsAdaptor.get_structure(atoms), str(index))
        for index, atoms in enumerate(structures)
    ]
    return _encode_tokens(model, tokens, batch_size)


def _tokenize_cif(item: tuple[str, str]):
    identifier, cif = item
    # NumPy results avoid opening Torch shared-memory handles for every crystal.
    return tuple(token.numpy() for token in _tokenize(Structure.from_str(cif, fmt="cif"), identifier))


def _configure_worker():
    warnings.simplefilter("ignore", UserWarning)
    torch.set_num_threads(1)


def _sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _read_cifs(path: Path, identifiers: list[str]):
    selected = set(identifiers)
    cifs = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["material_id"] in selected:
                cifs[row["material_id"]] = row["cif"]
    if missing := selected - cifs.keys():
        raise ValueError(f"Missing {len(missing)} selected MP-20 training structures")
    return [(identifier, cifs[identifier]) for identifier in identifiers]


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=root / "data/mp20-diversity/raw/all.csv")
    parser.add_argument("--checkpoint", type=Path, default=root / "weights/glass/flow_50k.pt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    output = args.output or root / f"weights/glass/mp20_train_diversity_{args.count}_seed{args.seed}.pt"
    train_ids = json.loads(SPLITS.read_text())["mp20"]["train"]
    if not 0 < args.count <= len(train_ids) or args.seed < 0 or args.workers < 1:
        parser.error("count and workers must be positive, count must fit MP-20 train, and seed must be nonnegative")
    if args.csv.stat().st_size != MP20_CSV_BYTES or _sha256(args.csv) != MP20_CSV_SHA256:
        raise ValueError("MP-20 CSV does not match the pinned official GLASS input")

    identifiers = np.random.default_rng(args.seed).choice(
        train_ids, size=args.count, replace=False
    ).tolist()
    cifs = _read_cifs(args.csv, identifiers)
    print(f"Read {len(cifs)} selected MP-20 training structures", flush=True)
    if args.workers == 1:
        _configure_worker()
        tokens = list(map(_tokenize_cif, cifs))
    else:
        with multiprocessing.get_context("spawn").Pool(
            args.workers, initializer=_configure_worker
        ) as pool:
            tokens = pool.map(_tokenize_cif, cifs, chunksize=32)
    torch.set_num_threads(args.workers)
    model = load_glass(args.checkpoint, "cpu")
    structure, composition = _encode_tokens(model, tokens, batch_size=128)
    if not torch.isfinite(structure).all() or not torch.isfinite(composition).all():
        raise ValueError("Reference encoder returned nonfinite features")

    dataset, revision, filename = SOURCES["mp20"]
    bank = {
        "structure": structure,
        "composition": composition,
        "provenance": {
            "repo": dataset,
            "revision": revision,
            "filename": filename,
            "csv_sha256": MP20_CSV_SHA256,
            "split": "train",
            "splits_sha256": _sha256(SPLITS),
            "training_split_count": len(train_ids),
            "checkpoint_sha256": _sha256(args.checkpoint),
            "seed": args.seed,
            "selection": "NumPy default_rng choice without replacement",
            "material_ids": identifiers,
            "structure_encoding": "Niggli-reduced cell and standardized pretrained GLASS encoder latent",
            "composition_encoding": "atomic fractions for atomic numbers 1 through 94",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(bank, stream)
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Wrote reference tensors {list(structure.shape)} and {list(composition.shape)} to {output}")


if __name__ == "__main__":
    main()
