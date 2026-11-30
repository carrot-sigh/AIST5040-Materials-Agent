"""Run baseline planners through the shared runtime and evaluator adapters."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from materials_agent.agent.mock_evaluator import MockPhysicsEvaluator
from materials_agent.agent.mock_experiment import load_fixed_pool
from materials_agent.agent.runtime import RunConfig, run_agent
from materials_agent.evaluation.chgnet_evaluator import CHGNetEvaluator, CHGNetSettings
from .random_search import RandomPlanner


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['random', 'classical'], default='random')
    p.add_argument('--candidate-dir', type=Path, required=True)
    p.add_argument('--screening-csv', type=Path, required=True)
    p.add_argument('--candidate-count', type=int)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--budget', type=int, default=8)
    p.add_argument('--include-structure-features', action='store_true')
    p.add_argument('--allow-initial-max-force', action='store_true')
    p.add_argument('--physics', choices=['mock', 'chgnet'], default='mock')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--fmax', type=float, default=0.05)
    p.add_argument('--max-steps', type=int, default=500)
    p.add_argument('--exploration', type=float, default=0.5)
    args = p.parse_args(argv)
    pool, costs, seconds = load_fixed_pool(args.candidate_dir, args.screening_csv,
                                          args.allow_initial_max_force, args.include_structure_features)
    if args.candidate_count is not None and len(pool) != args.candidate_count:
        p.error(f'expected {args.candidate_count} eligible candidates, found {len(pool)}; pool is never truncated')
    planner = RandomPlanner(args.seed)
    settings = {'seed': args.seed}
    if args.method == 'classical':
        from .heuristic_search import ClassicalAdaptivePlanner
        planner = ClassicalAdaptivePlanner(args.seed, args.exploration)
        settings.update(exploration=args.exploration, algorithm='distance-kernel-relaxation-proxy-v1')
    physics_settings = CHGNetSettings(args.device, args.fmax, args.max_steps)
    physics = (MockPhysicsEvaluator(args.seed) if args.physics == 'mock' else
               CHGNetEvaluator(args.candidate_dir, args.output_dir, physics_settings))
    summary = run_agent(pool, planner, physics, RunConfig(
        args.output_dir, seed=args.seed, relaxation_budget=args.budget,
        allow_structure_features=args.include_structure_features,
        allow_initial_max_force=args.allow_initial_max_force,
        structure_feature_extraction_seconds=seconds, screening=costs,
        pool_source=str(args.screening_csv), pool_root=str(args.candidate_dir),
        synthetic=args.physics == 'mock', planner_settings=settings,
        evaluator_settings=asdict(physics_settings) if args.physics == 'chgnet' else {'synthetic': True},
    ))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
