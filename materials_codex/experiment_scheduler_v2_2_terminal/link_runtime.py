"""Register existing read-only scientific assets for a separate release checkout."""
import argparse
from pathlib import Path

from .config import OLD, ROOT, read

ASSETS = (
    "results/codex_made_plus_v2",
    "results/codex_made_plus_random_selectors",
    "results/codex_materials_multigenerator",
    "results/codex_materials_agent_eval",
    "results/codex_made_react_integration",
    "results/mattersim_assets",
    "results/phase33_assets",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset_checkout", type=Path)
    args = parser.parse_args()
    source = args.asset_checkout.resolve(strict=True)
    if source == ROOT:
        parser.error("provide the separate asset checkout")
    sets = read(source/OLD.relative_to(ROOT)/"gpu_preflight.json")["reference_coverage"]
    references = {Path(backend["source"]["relative_path"]).parent for system in sets.values()
                  for backend in system.values()}
    if any(not name.is_relative_to("results/v3_preflight/frozen_reference_inputs") or ".." in name.parts
           for name in references):
        parser.error("unexpected frozen reference path")
    links = [(ROOT/name, (source/name).resolve(strict=True)) for name in [*ASSETS, *sorted(references)]]
    for destination, target in links:
        if (destination.exists() or destination.is_symlink()) and not (
            destination.is_symlink() and destination.resolve() == target
        ):
            parser.error(f"destination already exists: {destination.relative_to(ROOT)}")
        if destination.parent.resolve() != destination.parent or not destination.is_relative_to(ROOT/"results"):
            parser.error("results must be local to this checkout")
    for destination, target in links:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.is_symlink():
            destination.symlink_to(target, target_is_directory=True)


if __name__ == "__main__":
    main()
