"""Element-set conditioning for a frozen GLASS latent velocity field."""

from pathlib import Path

import torch
from torch import nn

from glass.models import TimeEmbedding

NUM_ELEMENTS = 94


class ResidualVelocity(nn.Module):
    def __init__(self, latent_dim: int, hidden: int = 384, condition_dim: int = 16):
        super().__init__()
        self.config = {
            "latent_dim": latent_dim, "hidden": hidden, "condition_dim": condition_dim
        }
        self.condition = nn.Sequential(
            nn.Linear(NUM_ELEMENTS, 64), nn.SiLU(), nn.Linear(64, condition_dim)
        )
        self.time = TimeEmbedding(64)
        self.network = nn.Sequential(
            nn.Linear(latent_dim + 64 + condition_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, latent_dim),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, x, t, condition):
        features = torch.cat((x, self.time(t * 1000), self.condition(condition)), dim=-1)
        return self.network(features)


def load_residual(path: Path, *, latent_dim: int, device):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["config"]["latent_dim"] != latent_dim:
        raise ValueError("Residual and base latent dimensions differ")
    adapter = ResidualVelocity(**bundle["config"])
    adapter.load_state_dict(bundle["model"])
    return adapter.to(device).eval().requires_grad_(False)
