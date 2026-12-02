"""Score one GLASS rollout at a time with Chemeleon2's MP-20 DNG reward."""

import argparse
import json
import os
import sys
from collections import defaultdict
from contextlib import ExitStack
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from time import perf_counter
from unittest.mock import patch


_UPSTREAM = "918378075b6d1152167990db4ce5acbd2129ab6c"
_MACE_SHA256 = "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638"
_WEIGHTS = {"creativity": 1.0, "energy": 1.0, "structural_mmd": 0.1, "composition_mmd": 1.0}
_PRIMARY_METRICS = ("unique", "novel", "e_above_hull")
_TERM_METRICS = {
    "all": _PRIMARY_METRICS,
    "energy": ("e_above_hull",),
    "creativity": ("unique", "novel"),
    "creativity-energy": _PRIMARY_METRICS,
}


def _use_pinned_source(root):
    source = root / "sources/chemeleon2"
    if (source / ".upstream-revision").read_text().strip() != _UPSTREAM:
        raise ValueError("The worker requires the pinned Chemeleon2 source revision")
    if sys.path[0] != str(source):
        sys.path.insert(0, str(source))


def load_feature_encoder(root, device):
    """Load only the official frozen MP-20 VAE, without any reference bank."""
    _use_pinned_source(root)
    from src.vae_module.vae_module import VAEModule

    vae_path = root / "weights/chemeleon2/dng_m4owq4i5_v0.ckpt"
    return VAEModule.load_from_checkpoint(
        vae_path, map_location=device, weights_only=False,
    ).to(device).eval().requires_grad_(False)


def encode_features(vae, structures, device):
    """Return the official per-structure posterior and atom-type embedding means."""
    import torch
    from src.data.dataset_util import pmg_structure_to_pyg_data
    from src.data.schema import CrystalBatch
    from src.utils.scatter import scatter_mean

    with torch.no_grad():
        batch = CrystalBatch.from_data_list([pmg_structure_to_pyg_data(s) for s in structures]).to(device)
        structural = vae.encode(batch)["posterior"].mode()
        compositional = vae.encoder.atom_type_embedder(batch.atom_types)
        return tuple(scatter_mean(feature, batch.batch, dim=0) for feature in (structural, compositional))


def _input_structure(frame):
    import numpy as np
    from ase import Atoms
    from ase.data import chemical_symbols
    from pymatgen.io.ase import AseAtomsAdaptor

    if not isinstance(frame, dict):
        return None
    try:
        numbers = np.asarray(frame["numbers"])
        positions = np.asarray(frame["positions"], dtype=float)
        cell = np.asarray(frame["cell"], dtype=float)
        if (numbers.ndim != 1 or not numbers.size or numbers.dtype.kind not in "iu"
                or (numbers < 1).any() or (numbers >= len(chemical_symbols)).any()
                or positions.shape != (len(numbers), 3) or cell.shape != (3, 3)
                or not np.isfinite(positions).all() or not np.isfinite(cell).all()
                or np.linalg.matrix_rank(cell) != 3):
            return None
        return AseAtomsAdaptor.get_structure(Atoms(numbers=numbers, positions=positions, cell=cell, pbc=True))
    except (KeyError, TypeError, ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
        return None


def _mmd_marginals(generated, reference):
    """Compute upstream MMD²(drop row) - MMD²(full), canceling its reference Gram term."""
    count, dimensions = generated.shape
    if count < 3:
        return generated.new_zeros(count)
    ref_count = len(reference)
    within = (generated @ generated.T / dimensions + 1).pow_(3)
    across = (generated @ reference.T / dimensions + 1).pow_(3)
    within_rows = within.sum(dim=1) - within.diagonal()
    across_rows = across.sum(dim=1)
    within_sum, across_sum = within_rows.sum(), across_rows.sum()
    full = within_sum / (count * (count - 1)) - 2 * across_sum / (count * ref_count)
    dropped = (within_sum - 2 * within_rows) / ((count - 1) * (count - 2))
    dropped -= 2 * (across_sum - across_rows) / ((count - 1) * ref_count)
    return dropped - full


class ChemeleonDNG:
    def __init__(self, root, reward_term="all"):
        import torch

        self.reward_term = reward_term
        metrics_names = _TERM_METRICS[reward_term]
        if reward_term == "all":
            self.weights = _WEIGHTS
        elif reward_term == "creativity-energy":
            self.weights = {term: _WEIGHTS[term] for term in ("creativity", "energy")}
        else:
            self.weights = {reward_term: _WEIGHTS[reward_term]}
        _use_pinned_source(root)
        weights = root / "weights/chemeleon2"
        override = os.environ.get("CHEMELEON_ASSETS_DIR")
        assets = (root / override).resolve() if override else weights / "official-mp20/benchmarks/assets"
        self.asset_source = "explicit-override" if override else "official-mp20"
        self.assets_dir = assets
        print(f"Chemeleon2 DNG {reward_term} reference ({self.asset_source}): {assets}", file=sys.stderr, flush=True)
        vae_path = weights / "dng_m4owq4i5_v0.ckpt"
        self.device = "cuda" if "energy" in self.weights and torch.cuda.is_available() else "cpu"

        from src.utils import checkpoint

        def local_checkpoint(name):
            if name != "mp_20_vae":
                raise ValueError(f"Unexpected checkpoint request {name}")
            return vae_path

        # featurizer.py resolves its official checkpoint during module import.
        with patch.object(checkpoint, "get_checkpoint", local_checkpoint):
            from src.rl_module.components import EnergyReward, normalize
            from src.utils import metrics

        if "creativity" in self.weights:
            self.structures_to_amd = metrics.structures_to_amd
        if reward_term == "all":
            self.normalize = normalize
            self.vae = load_feature_encoder(root, self.device)

        with ExitStack() as setup:
            if "creativity" in self.weights:
                setup.enter_context(patch.dict(
                    metrics.PATH_REFERENCE_STRUCTURES, {"mp-20": assets / "mp_20_all_structure.json.gz"},
                ))
            if "energy" in self.weights:
                self.energy = EnergyReward(weight=1.0, normalize_fn="norm")
                mace_path = weights / "mace-mpa-0-medium.model"
                with mace_path.open("rb") as model_file:
                    if file_digest(model_file, "sha256").hexdigest() != _MACE_SHA256:
                        raise ValueError(f"The official MACE-MPA-0 checksum did not match {mace_path}")

                # MACE 0.3.14 loads its full model without setting weights_only.
                setup.enter_context(patch.dict(os.environ, {"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}))
                from mace import calculators

                mace_mp = calculators.mace_mp

                def local_mace(model, device):
                    if model != "medium-mpa-0":
                        raise ValueError(f"Unexpected MACE variant {model}")
                    return mace_mp(model=mace_path, device=device)

                setup.enter_context(patch.object(calculators, "mace_mp", local_mace))
                setup.enter_context(patch.dict(
                    metrics.PATH_PHASE_DIAGRAM, {"mp-all": assets / "ppd-mp_all_entries_uncorrected_250409.pkl.gz"},
                ))

            self.metrics = metrics.Metrics(
                metrics=list(metrics_names), reference_dataset="mp-20", phase_diagram="mp-all",
                progress_bar=False, use_cuda=self.device == "cuda",
            )

        # FMD does not enter the released reward. Read the same official banks for MMD.
        if reward_term == "all":
            self.reference_features = []
            for kind in ("structure", "composition"):
                bank = torch.load(assets / f"mp_20_all_{kind}_features.pt", map_location="cpu", weights_only=True)
                if bank.ndim != 2 or len(bank) < 2 or not torch.isfinite(bank).all():
                    raise ValueError(f"Invalid official MP-20 {kind} bank")
                if len(bank) > 50_000:
                    bank = bank[torch.randperm(len(bank))[:50_000]]
                self.reference_features.append(bank.to(self.device))

    @lru_cache(maxsize=128)
    def _reference_amd(self, formula):
        references = self.metrics._ref_structures_by_formula.get(formula, [])
        return self.structures_to_amd(references, 100) if references else []

    def _creativity(self, structures, unique, novel):
        import amd
        import numpy as np
        import torch

        by_formula = defaultdict(list)
        for structure in structures:
            by_formula[structure.reduced_formula].append(structure)

        comparisons = {}
        values = []
        undefined = 0
        for structure, u, n in zip(structures, unique, novel, strict=True):
            if u == n:
                values.append(float(u))
                continue
            formula = structure.reduced_formula
            # The released AMD-100 calculation uses all same-formula references
            # and generated structures, then takes the smallest positive distance.
            if formula not in comparisons:
                group = by_formula[formula]
                generated = self.structures_to_amd(group, 100)
                indices = {id(item): index for index, item in enumerate(group)}
                comparisons[formula] = indices, generated, self._reference_amd(formula) + generated
            indices, generated, candidates = comparisons[formula]
            distances = amd.AMD_cdist([generated[indices[id(structure)]]], candidates)[0]
            positive = distances[(distances > 0) & np.isfinite(distances)]
            if not len(positive):
                undefined += 1
            values.append(float(positive.min()) if len(positive) else 0.0)
        return torch.tensor(values, dtype=torch.float32, device=self.device), undefined

    def evaluate(self, frames):
        import numpy as np
        import torch

        started = perf_counter()
        indices, structures = [], []
        for index, frame in enumerate(frames):
            structure = _input_structure(frame)
            if structure is not None:
                indices.append(index)
                structures.append(structure)
        parsed = perf_counter()
        attempted = len(frames)
        denominator = max(attempted, 1)
        rewards = [0.0] * attempted
        diagnostics = {
            "attempted": attempted, "scored": len(indices), "invalid": attempted - len(indices),
            "asset_source": self.asset_source, "assets_dir": str(self.assets_dir), "reward_term": self.reward_term,
            "hull_scored": 0, "stable_count": 0, "novel_count": 0, "unique_count": 0,
            "undefined_creativity": 0, "reward_mean": 0.0, "weights": self.weights,
            "component_means": dict.fromkeys(self.weights, 0.0),
            "timings_sec": {"parse": parsed - started},
        }
        if structures:
            with torch.set_grad_enabled("energy" in self.weights):
                self.metrics.compute(gen_structures=structures)
            measured = perf_counter()
            raw = self.metrics._results
            components = {}
            if "creativity" in self.weights:
                components["creativity"], undefined = self._creativity(structures, raw["unique"], raw["novel"])
                diagnostics.update(novel_count=int(raw["novel"].sum()), unique_count=int(raw["unique"].sum()),
                                   undefined_creativity=undefined)
            if "energy" in self.weights:
                components["energy"] = self.energy(gen_structures=structures, metrics_obj=self.metrics, device=self.device)
                diagnostics.update(hull_scored=int(np.isfinite(raw["e_above_hull"]).sum()),
                                   stable_count=int(raw["is_stable"].sum()))
            scored_primary = perf_counter()
            if self.reward_term == "all":
                if len(structures) >= 3:
                    features = encode_features(self.vae, structures, self.device)
                    diversity = [self.normalize(_mmd_marginals(generated, reference))
                                 for generated, reference in zip(features, self.reference_features, strict=True)]
                else:
                    diversity = [torch.zeros_like(components["energy"]), torch.zeros_like(components["energy"])]
                components.update(zip(("structural_mmd", "composition_mmd"), diversity, strict=True))
            weighted = sum(self.weights[key] * value for key, value in components.items())
            if not torch.isfinite(weighted).all():
                raise ValueError("The official Chemeleon2 reward produced nonfinite values")
            for index, value in zip(indices, weighted.tolist(), strict=True):
                rewards[index] = value
            diagnostics.update(
                # These are unweighted means per attempted structure, including failed zeros.
                component_means={key: float(value.sum()) / denominator for key, value in components.items()},
                reward_mean=sum(rewards) / denominator,
            )
            diagnostics["timings_sec"].update(
                native_metrics=measured - parsed, creativity_energy=scored_primary - measured,
                features_mmd=perf_counter() - scored_primary if self.reward_term == "all" else 0.0,
            )
        diagnostics["timings_sec"]["total"] = perf_counter() - started
        return {"rewards": rewards, "diagnostics": diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reward-term", choices=_TERM_METRICS, default="all")
    args = parser.parse_args()
    root = args.root.resolve()
    protocol = sys.stdout
    sys.stdout = sys.stderr

    def send(message):
        print(json.dumps(message, allow_nan=False), file=protocol, flush=True)

    scratch = root / "cache/tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(scratch)
    os.environ["HF_HUB_OFFLINE"] = "1"
    reward = ChemeleonDNG(root, args.reward_term)
    send({"ready": True, "asset_source": reward.asset_source, "assets_dir": str(reward.assets_dir),
          "reward_term": reward.reward_term})
    for line in sys.stdin:
        frames = json.loads(line)
        if not isinstance(frames, list):
            raise ValueError("Expected one JSON list of encoded crystal frames")
        send(reward.evaluate(frames))


if __name__ == "__main__":
    main()
