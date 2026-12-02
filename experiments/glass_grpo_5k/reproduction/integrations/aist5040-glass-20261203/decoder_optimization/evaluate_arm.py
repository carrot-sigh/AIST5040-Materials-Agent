"""Evaluate additional decoder arms with the original sealed Phase 4.3 runner."""

import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "adapter"))

import run_comparison


OPTIMIZED_ARMS = (
    "glass-fixed-occupancy", "glass-guided", "glass-guided-pool1024",
    "glass-fixed-occupancy-pool1024", "glass-guided-pool1024-spe",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=OPTIMIZED_ARMS)
    parser.add_argument("stage", choices=("search", "final"))
    args = parser.parse_args()
    run_comparison.ARMS = ("mattergen", "glass", args.arm)
    run_comparison.load_study(args.arm, args.stage)


if __name__ == "__main__":
    main()
