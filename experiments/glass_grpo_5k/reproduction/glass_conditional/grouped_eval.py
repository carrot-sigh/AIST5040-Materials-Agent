"""Prepare the balanced ten-system test and group a paired SUNP report."""

import argparse
import csv
from pathlib import Path

from evaluate import REFERENCE_SHA256, file_hash, staged_file, write_json

from .conditional_eval import RELAXATION, ROOT, canonical_system, read_json, require


TARGETS = (
    "B-C-Ti", "B-C-V", "B-C-Cr", "B-C-Mo", "Al-B-C",
    "B-N-Ti", "B-N-V", "B-Cr-N", "B-Mo-N", "Al-B-N",
)
SYSTEMS_FILE = ROOT / "runs/glass-conditional-residual-5k-mp20-10systems-20261203/systems.json"
DRAWS_PER_SYSTEM = 16
METRICS = ("S", "U", "N", "P", "SUN", "SUNP")
ARMS = ("base", "residual")


def balanced_manifest(systems_path):
    targets = read_json(systems_path)
    require(isinstance(targets, list) and all(isinstance(target, str) for target in targets),
            "The target source must be a JSON list of chemical system strings")
    systems = [canonical_system(target.split("-")) for target in targets]
    require(len(systems) == len(TARGETS) and set(systems) == set(TARGETS),
            "The target source must contain all ten requested chemical systems exactly once")
    conditions = [
        {
            "sample_index": system_index * DRAWS_PER_SYSTEM + draw_index,
            "chemical_system": system,
            "draw_index": draw_index,
        }
        for system_index, system in enumerate(systems)
        for draw_index in range(DRAWS_PER_SYSTEM)
    ]
    return {
        "dataset": None,
        "split": None,
        "construction": "balanced_explicit_chemical_system_targets",
        "seed": 42,
        "requested": len(conditions),
        "draws_per_system": DRAWS_PER_SYSTEM,
        "chemical_systems": systems,
        "systems_sha256": file_hash(systems_path),
        "conditions": conditions,
    }


def prepare(args):
    manifest = balanced_manifest(args.systems)
    write_json(args.output, manifest)
    print(f"Wrote {manifest['requested']} conditions in {len(TARGETS)} groups to {args.output}")


def group_draws(arm, conditions):
    draws = arm["draws"]
    require(len(draws) == arm["attempted"] == len(conditions), "Attempt count does not match the conditions")
    groups = {system: [] for system in dict.fromkeys(row["chemical_system"] for row in conditions)}
    for condition, draw in zip(conditions, draws, strict=True):
        require(all(draw[key] == value for key, value in condition.items()), "Per-draw condition or index mismatch")
        screen = [draw[key] for key in ("S", "U", "N")]
        require(
            all(value is None for value in screen) or all(type(value) is bool for value in screen),
            "Inconsistent official scored flags",
        )
        require(all(type(draw[key]) is bool for key in ("P", "SUN", "SUNP")), "Non-boolean P/SUN/SUNP flag")
        require(draw["P"] == (draw["generated_chemical_system"] == condition["chemical_system"]),
                "Per-draw P flag disagrees with exact chemical-system match")
        require(draw["SUN"] == all(screen) and draw["SUNP"] == (draw["SUN"] and draw["P"]),
                "Per-draw SUN or SUNP inconsistency")
        groups[condition["chemical_system"]].append(draw)

    result = {}
    for system, rows in groups.items():
        attempted = len(rows)
        require(attempted == DRAWS_PER_SYSTEM, f"{system} does not have {DRAWS_PER_SYSTEM} attempts")
        scored = sum(row["S"] is not None for row in rows)
        exported = sum(row["generated_chemical_system"] is not None for row in rows)
        require(scored <= exported, f"{system} has more scored structures than exports")
        metrics = {}
        for name in METRICS:
            count = sum(row[name] is True for row in rows)
            denominator = scored if name in ("U", "N") else attempted
            metrics[name] = {
                "count": count,
                "denominator": denominator,
                "rate_percent": 100 * count / denominator if denominator else None,
            }
        result[system] = {"attempted": attempted, "exported": exported, "scored": scored, "metrics": metrics}

    for label in ("attempted", "exported", "scored"):
        require(sum(group[label] for group in result.values()) == arm[label],
                f"Grouped {label} count does not match the whole-arm report")
    for name in METRICS:
        for label in ("count", "denominator"):
            require(sum(group["metrics"][name][label] for group in result.values()) == arm["metrics"][name][label],
                    f"Grouped {name} {label} does not match the whole-arm report")
    return result


def delta_metrics(base, residual):
    result = {}
    for name in METRICS:
        baseline_rate = base["metrics"][name]["rate_percent"]
        residual_rate = residual["metrics"][name]["rate_percent"]
        result[name] = (
            residual_rate - baseline_rate if baseline_rate is not None and residual_rate is not None else None
        )
    return result


def csv_rows(groups):
    for group in groups:
        for arm in ARMS:
            result = group[arm]
            row = {
                "chemical_system": group["chemical_system"],
                "arm": arm,
                **{key: result[key] for key in ("attempted", "exported", "scored")},
            }
            for metric, values in result["metrics"].items():
                row.update({f"{metric}_{key}": val for key, val in values.items()})
            for metric, delta in group["residual_minus_base_percentage_points"].items():
                row[f"{metric}_delta_pp_vs_base"] = delta if arm == "residual" else None
            yield row


def display(metric):
    value = metric["rate_percent"]
    if value is None:
        return "unavailable"
    return f"{metric['count']}/{metric['denominator']} ({value:.2f}%)"


def report(args):
    manifest = read_json(args.conditions)
    require(manifest == balanced_manifest(args.systems), "Conditions do not match the fixed balanced ten-system manifest")
    digest = file_hash(args.conditions)
    source = read_json(args.comparison)
    require(source["conditions_sha256"] == digest, "Official paired report uses a different condition manifest")
    require(source["reference_sha256"] == REFERENCE_SHA256 and source["relaxation"] == RELAXATION,
            "Paired report does not use the pinned official protocol")
    pairing = source["paired_sampling"]
    require(pairing["target_manifest_sha256"] == digest and pairing["attempts_per_arm"] == manifest["requested"]
            and pairing["seed"] == manifest["seed"], "Paired sampler settings disagree with the condition manifest")
    grouped = {arm: group_draws(source[arm], manifest["conditions"]) for arm in ARMS}
    groups = []
    for system in manifest["chemical_systems"]:
        base, residual = (grouped[arm][system] for arm in ARMS)
        groups.append({
            "chemical_system": system,
            "base": base,
            "residual": residual,
            "residual_minus_base_percentage_points": delta_metrics(base, residual),
        })
    write_json(args.output, {
        "conditions_sha256": digest,
        "paired_report_sha256": file_hash(args.comparison),
        "draws_per_system": DRAWS_PER_SYSTEM,
        "grouping": "requested chemical system, preserving whole-arm official uniqueness masks",
        "reference_sha256": source["reference_sha256"],
        "relaxation": source["relaxation"],
        "paired_sampling": pairing,
        "groups": groups,
    })
    csv_path = args.output.with_suffix(".csv")
    rows = list(csv_rows(groups))
    with staged_file(csv_path) as stage, stage.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("| Target | Arm | S | U | N | P | SUN | SUNP |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for group in groups:
        for arm in ARMS:
            values = [display(group[arm]["metrics"][name]) for name in METRICS]
            print("| " + " | ".join([group["chemical_system"], arm, *values]) + " |")
    print(f"Saved {args.output} and {csv_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_args = commands.add_parser("prepare", help="Write the fixed 160-draw target manifest")
    prepare_args.add_argument("--systems", type=Path, default=SYSTEMS_FILE)
    prepare_args.add_argument("--output", type=Path, required=True)
    prepare_args.set_defaults(run=prepare)
    report_args = commands.add_parser("report", help="Break an official paired report down by requested system")
    report_args.add_argument("--systems", type=Path, default=SYSTEMS_FILE)
    report_args.add_argument("--conditions", type=Path, required=True)
    report_args.add_argument("--comparison", type=Path, required=True)
    report_args.add_argument("--output", type=Path, required=True)
    report_args.set_defaults(run=report)
    args = parser.parse_args()
    try:
        args.run(args)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
