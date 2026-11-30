"""Optional V2 planner experiment; accepts mock or the existing CHGNet evaluator."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

from .mock_evaluator import MockPhysicsEvaluator
from .mock_experiment import load_fixed_pool, synthetic_pool
from .openai_planner import PlannerConfig
from .openai_planner_v2 import OpenAIPlannerV2
from .prompts_v2 import prompt_v2
from .runtime import RunConfig, ScreeningCosts, run_agent


def run_v2_experiment(candidates, physics, config: RunConfig, *, planner_config=None, client=None,
                      feedback_enabled=True, exploration_enabled=True):
    planner_config = planner_config or PlannerConfig.from_env()
    with OpenAIPlannerV2(
        planner_config, client=client,
        request_log_path=config.output_dir / 'api_requests.jsonl',
        feedback_enabled=feedback_enabled,
        exploration_enabled=exploration_enabled,
    ) as planner:
        run_config = replace(config, planner_settings={
            **planner_config.public_dict(),
            'planner_version': 'gpt-v2-feedback-exploration',
            'prompt_sha256': __import__('hashlib').sha256(planner.PROMPT.encode()).hexdigest(),
            'feedback_enabled': feedback_enabled,
            'exploration_enabled': exploration_enabled,
        })
        summary = run_agent(candidates, planner, physics, run_config)
        usage = planner.request_records

    rounds = {}
    for record in usage:
        rounds.setdefault(record['round'], []).append(record)
    total_input = sum(r.get('input_tokens') or 0 for r in usage)
    total_output = sum(r.get('output_tokens') or 0 for r in usage)
    total_cost = [r['total_cost_usd'] for r in usage if r.get('total_cost_usd') is not None]
    (config.output_dir / 'api_usage.json').write_text(json.dumps({
        'request_count': len(usage),
        'response_models': sorted({r['response_model'] for r in usage if r.get('response_model')}),
        'cached_input_tokens': sum(r.get('cached_input_tokens') or 0 for r in usage),
        'billing_actual_usd': None,
        'cost_basis': 'response token counts times configured rates; no invoice reconciliation',
        'rounds': [
            {'round': index, 'requests': len(records),
             'api_elapsed_seconds': sum(r['elapsed_seconds'] for r in records)}
            for index, records in rounds.items()
        ],
        'accepted_count': sum(r.get('outcome') == 'accepted' for r in usage),
        'input_tokens': total_input,
        'output_tokens': total_output,
        'total_tokens': sum(r.get('total_tokens') or 0 for r in usage),
        'input_cost_usd': sum(r.get('input_cost_usd') or 0 for r in usage),
        'output_cost_usd': sum(r.get('output_cost_usd') or 0 for r in usage),
        'total_cost_usd': sum(total_cost) if total_cost else None,
        'pricing_configured': bool(usage) and all(r.get('pricing_configured') for r in usage),
    }, indent=2, sort_keys=True) + '\n')
    return summary


def main(argv=None) -> int:
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise SystemExit("Install optional LLM dependencies: pip install -e '.[llm]'") from exc
    load_dotenv(Path(__file__).resolve().parents[3] / '.env')

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--budget', type=int, default=8)
    parser.add_argument('--candidate-dir', type=Path)
    parser.add_argument('--screening-csv', type=Path)
    parser.add_argument('--allow-initial-max-force', action='store_true')
    parser.add_argument('--include-structure-features', action='store_true')
    physics_group = parser.add_mutually_exclusive_group()
    physics_group.add_argument('--chgnet', action='store_true')
    physics_group.add_argument('--mock-physics', action='store_true')
    parser.add_argument('--disable-feedback', action='store_true',
                        help='Ablation: hide prior observations from planner context')
    parser.add_argument('--disable-exploration', action='store_true',
                        help='Ablation: remove only the explicit exploration mechanism')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(argv)
    if (args.candidate_dir is None) != (args.screening_csv is None):
        parser.error('--candidate-dir and --screening-csv must be supplied together')
    if args.allow_initial_max_force and args.screening_csv is None:
        parser.error('--allow-initial-max-force requires the candidate pool and screening CSV')
    if args.chgnet and args.candidate_dir is None:
        parser.error('--chgnet requires the original candidate pool and screening CSV')
    if args.screening_csv:
        candidates, screening, feature_seconds = load_fixed_pool(
            args.candidate_dir, args.screening_csv,
            args.allow_initial_max_force, args.include_structure_features,
        )
        source = str(args.screening_csv)
    else:
        candidates, screening, feature_seconds = synthetic_pool(), ScreeningCosts(), 0.0
        source = 'synthetic fixture v1'
    evaluator_settings = {}
    if args.chgnet:
        from materials_agent.evaluation.chgnet_evaluator import CHGNetEvaluator, CHGNetSettings
        settings = CHGNetSettings(device=args.device)
        physics = CHGNetEvaluator(args.candidate_dir, args.output_dir, settings)
        evaluator_settings = {**asdict(settings), 'chgnet_version': version('chgnet')}
    else:
        physics = MockPhysicsEvaluator(args.seed)
    summary = run_v2_experiment(candidates, physics, RunConfig(
        output_dir=args.output_dir, seed=args.seed, relaxation_budget=args.budget,
        allow_initial_max_force=args.allow_initial_max_force,
        allow_structure_features=args.include_structure_features,
        structure_feature_extraction_seconds=feature_seconds,
        screening=screening, pool_source=source,
        pool_root=str(args.candidate_dir) if args.candidate_dir else None,
        synthetic=not args.chgnet,
        evaluator_settings=evaluator_settings,
    ), feedback_enabled=not args.disable_feedback,
       exploration_enabled=not args.disable_exploration)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
