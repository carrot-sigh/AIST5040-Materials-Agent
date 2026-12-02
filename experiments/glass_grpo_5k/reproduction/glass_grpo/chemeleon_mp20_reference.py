"""Reconstruct Chemeleon2 MP-20 reference structures and feature banks."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings


CSV_SHA256 = "35fffbbae5a9a3f568a1a0d588604202093bc0d89221b05750a20d3b270c25b3"
VAE_SHA256 = "b3808a0ce2d5425797df358de854716d38ec7e32c9183a5931ef8109029fd9e4"
CSV_SOURCE = {
    "repo": "chaitjo/MP20_ADiT",
    "revision": "cc448f4a85a35d7488d446888a69f8b9cc3aac2d",
    "filename": "raw/all.csv",
    "sha256": CSV_SHA256,
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_structure(item):
    from pymatgen.core import Lattice, Structure

    identifier, cif = item
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        structure = Structure.from_str(cif, fmt="cif").get_reduced_structure()
    if not structure.is_ordered or not 1 <= len(structure) <= 20:
        raise ValueError(f"Invalid ordered MP-20 structure {identifier}")
    return Structure(Lattice.from_parameters(*structure.lattice.parameters),
                     structure.species, structure.frac_coords)


def read_mp20(root: Path):
    source = root / "data/mp20-diversity/raw/all.csv"
    if sha256(source) != CSV_SHA256:
        raise ValueError("The MP-20 CSV does not match the pinned GLASS input")
    with source.open(encoding="utf-8", newline="") as stream:
        records = [(row["material_id"], row["cif"]) for row in csv.DictReader(stream)]
    splits_path = root / "sources/glass/glass/splits.json"
    splits = json.loads(splits_path.read_text())["mp20"]
    identifiers = {identifier for identifier, _ in records}
    if len(records) != 45_229 or len(identifiers) != len(records):
        raise ValueError("Expected 45,229 distinct MP-20 records")
    if identifiers != set(itertools.chain.from_iterable(splits.values())):
        raise ValueError("The MP-20 material IDs do not match the full GLASS benchmark splits")
    return records, {key: len(value) for key, value in splits.items()}


def encode_reference(root, prepared, count, batch_size, threads, output, splits):
    from monty.json import MontyEncoder
    import torch

    from .chemeleon_worker import _UPSTREAM, encode_features, load_feature_encoder

    checkpoint = root / "weights/chemeleon2/dng_m4owq4i5_v0.ckpt"
    if sha256(checkpoint) != VAE_SHA256:
        raise ValueError("The MP-20 VAE does not match the pinned official checkpoint")
    torch.set_num_threads(threads)
    vae = load_feature_encoder(root, "cpu")
    names = ("structure", "composition")
    banks = [[], []]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging_name:
        staging = Path(staging_name)
        structure_path = staging / "mp_20_all_structure.json.gz"
        with gzip.open(structure_path, "wt", encoding="utf-8", compresslevel=3) as stream:
            stream.write("[")
            seen = 0
            while batch := list(itertools.islice(prepared, batch_size)):
                for bank, feature in zip(banks, encode_features(vae, batch, "cpu"), strict=True):
                    bank.append(feature)
                if seen:
                    stream.write(",")
                stream.write(",".join(json.dumps(entry, cls=MontyEncoder, separators=(",", ":"))
                                      for entry in batch))
                seen += len(batch)
                if seen % (batch_size * 16) == 0 or seen == count:
                    print(f"Encoded {seen:,}/{count:,} structures", flush=True)
            stream.write("]")
        if seen != count:
            raise ValueError(f"Encoded {seen} structures, expected {count}")
        info = {}
        for kind, bank, width in zip(names, banks, (8, 512), strict=True):
            tensor = torch.cat(bank)
            if tensor.shape != (count, width) or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid {kind} feature bank with shape {list(tensor.shape)}")
            path = staging / f"mp_20_all_{kind}_features.pt"
            torch.save(tensor, path)
            info[path.name] = {"shape": list(tensor.shape), "sha256": sha256(path)}
        info[structure_path.name] = {"count": count, "sha256": sha256(structure_path)}
        provenance = {
            "source": "Reconstructed MP-20 reference from GLASS-pinned ADiT data",
            "csv": CSV_SOURCE,
            "splits": splits,
            "row_order": "MP-20 raw/all.csv order across train, val and test",
            "canonicalization": "Pinned Chemeleon2 MPDataset CIF parsing and Niggli reduction",
            "features": "Pinned Chemeleon2 featurizer posterior mode and atom-type embedding means",
            "chemeleon2_source_revision": _UPSTREAM,
            "vae_checkpoint_sha256": VAE_SHA256,
            "device": "cpu",
            "outputs": info,
        }
        metadata = staging / "mp20_reference_provenance.json"
        metadata.write_text(json.dumps(provenance, indent=2) + "\n")
        for path in info:
            (staging / path).replace(output / path)
        metadata.replace(output / metadata.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if min(args.workers, args.threads, args.batch_size) < 1:
        parser.error("workers, threads and batch size must be positive")
    root = args.root.resolve()
    output = args.output or root / "weights/chemeleon2/reconstructed-mp20/benchmarks/assets"
    records, splits = read_mp20(root)
    # Use a fork pool before the parent initializes the Torch CPU runtime.
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        prepared = pool.imap(prepare_structure, records, chunksize=64)
        encode_reference(root, prepared, len(records), args.batch_size, args.threads, output, splits)


if __name__ == "__main__":
    main()
