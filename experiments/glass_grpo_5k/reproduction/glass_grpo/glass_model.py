"""Load and sample official GLASS checkpoints with a frozen autoencoder."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np
import torch
from glass.data import structure_from_tokens
from glass.models import Autoencoder, LatentFlow
from pymatgen.io.ase import AseAtomsAdaptor

if TYPE_CHECKING:
    from ase import Atoms


class GlassModel:
    def __init__(self, checkpoint: Path, device: str) -> None:
        self.device = torch.device(device)
        self._checkpoint = Path(checkpoint).resolve(strict=True)
        payload = torch.load(self._checkpoint, map_location="cpu", weights_only=True)
        flow_config = payload["flow_config"]
        self.latent_dim = flow_config["latent_dim"]
        self.policy = LatentFlow(**flow_config).to(self.device)
        self.policy.load_state_dict(payload.pop("model"))

        autoencoder_payload = payload["autoencoder"]
        self.autoencoder = Autoencoder(**autoencoder_payload["model_config"]).to(self.device)
        self.autoencoder.load_state_dict(autoencoder_payload["model"])
        self.autoencoder.eval().requires_grad_(False)
        payload.pop("flow_grpo_state", None)
        self._base_payload = payload
        self._latent_mean = payload["mean"].to(self.device)
        self._latent_std = payload["std"].to(self.device)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> list[Atoms | None]:
        """Decode standardized flow latents and retain each attempted sample's slot."""
        with torch.autocast(self.device.type, enabled=False):
            z = z.to(device=self.device, dtype=torch.float32)
            coords, logits, cells = self.autoencoder.decoder(
                z * self._latent_std + self._latent_mean
            )
        species = logits.argmax(-1).cpu()
        structures = []
        for types, positions, cell in zip(species, coords.cpu(), cells.cpu(), strict=True):
            try:
                structure = structure_from_tokens(types, positions, cell)
            except (ValueError, np.linalg.LinAlgError):
                structures.append(None)
            else:
                structures.append(AseAtomsAdaptor.get_atoms(structure))
        return structures

    @torch.no_grad()
    def sample_native(
        self,
        policy: LatentFlow,
        *,
        num_samples: int,
        seed: int,
        batch_size: int = 512,
        num_steps: int = 32,
    ) -> list[Atoms | None]:
        """Use the upstream midpoint integrator and its seeded batch order."""
        if min(num_samples, batch_size, num_steps) < 1:
            raise ValueError("Sample count, batch size, and step count must be positive")
        generator = torch.Generator(device=self.device).manual_seed(seed)
        samples = []
        was_training = policy.training
        policy.eval()
        try:
            with torch.autocast(self.device.type, enabled=False):
                for start in range(0, num_samples, batch_size):
                    count = min(batch_size, num_samples - start)
                    z = policy.sample(count, num_steps, generator)
                    samples.extend(self.decode(z))
        finally:
            policy.train(was_training)
        return samples

    def export(self, policy: LatentFlow, path: Path, metadata: dict, *, training_state: dict | None = None) -> None:
        """Write a sampling-compatible bundle with the pretrained AE and latent statistics."""
        path = Path(path).resolve()
        if path == self._checkpoint:
            raise ValueError("Export path would overwrite the pretrained checkpoint")
        payload = {
            **self._base_payload,
            "model": {name: value.detach().cpu() for name, value in policy.state_dict().items()},
            "flow_grpo": json.loads(json.dumps(metadata, allow_nan=False)),
        }
        if training_state is not None:
            payload["flow_grpo_state"] = training_state
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                torch.save(payload, stream)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def load_glass(checkpoint: Path, device: str) -> GlassModel:
    return GlassModel(checkpoint, device)
