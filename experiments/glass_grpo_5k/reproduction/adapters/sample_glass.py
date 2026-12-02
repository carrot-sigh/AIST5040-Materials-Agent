"""Sample the official GLASS MP-20 checkpoint and export raw structures."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from glass.data import structure_from_tokens
from glass.sample import sample
from pymatgen.io.ase import AseAtomsAdaptor

from sampling_output import positive_int, write_samples


def structures(raw):
    for types, coords, cell in zip(
        raw["types"], raw["coords"], raw["cells"], strict=True
    ):
        try:
            structure = structure_from_tokens(types, coords, cell)
        except (ValueError, np.linalg.LinAlgError) as exc:
            yield str(exc)
            continue
        yield AseAtomsAdaptor.get_atoms(structure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", "--num-samples", type=positive_int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument("--config", type=Path, default=Path("configs/mp20.yaml"))
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")

    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))["sample"]
    settings.update(count=args.n, seed=args.seed)
    if args.batch_size is not None:
        settings["batch_size"] = args.batch_size

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".glass-", dir=args.output.parent) as directory:
        sample(args.checkpoint, directory, **settings, device=args.device)
        raw = torch.load(
            Path(directory) / "samples.pt", map_location="cpu", weights_only=True
        )
        write_samples(
            args.output,
            structures(raw),
            requested=args.n,
            seed=args.seed,
            settings={
                "checkpoint": args.checkpoint.name,
                "sampler": "midpoint",
                "steps": settings["steps"],
                "batch_size": settings["batch_size"],
            },
        )


if __name__ == "__main__":
    main()
