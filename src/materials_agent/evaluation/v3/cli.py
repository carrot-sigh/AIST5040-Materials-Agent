"""CLI for isolated Benchmark V3 calibration and existing-run evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark import BenchmarkV3Config, run_benchmark_v3
from .calibrate import run_calibration
from .eos import EOSConfig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate")
    cal.add_argument("--output-dir", type=Path, required=True)
    cal.add_argument("--device", default="cuda:0")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--run-dir", type=Path, required=True)
    ev.add_argument("--output-dir", type=Path, required=True)
    ev.add_argument("--checkpoint", type=Path, required=True)
    ev.add_argument("--reference", type=Path, required=True)
    ev.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.command == "calibrate":
        result = run_calibration(args.output_dir, args.device)
    else:
        result = run_benchmark_v3(BenchmarkV3Config(args.run_dir, args.output_dir,
                                                  args.checkpoint, args.reference, device=args.device))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
