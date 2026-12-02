"""Prepare paired MP-20 chemical-system conditions and report MatterGen SUNP."""

import argparse
import ast
import csv
import json
import math
import random
from numbers import Integral
from pathlib import Path

from ase.data import atomic_numbers

from evaluate import INDEX_KEY, REFERENCE_SHA256, file_hash, load_frames, write_json


ROOT = Path(__file__).resolve().parents[1]
METRICS = {
    "S": ("stable", "frac_stable_structures"),
    "U": ("unique", "frac_unique_structures"),
    "N": ("novel", "frac_novel_structures"),
    "SUN": ("novel_unique_stable", "frac_novel_unique_stable_structures"),
}
RELAXATION = {
    "mattergen": "1.0.3",
    "mattersim": "1.1.2",
    "ase": "3.25.0",
    "pymatgen": "2024.9.17",
    "torch": "2.2.1+cu118",
    "device": "cuda",
    "chunk_size": 128,
    "max_relax_steps": 500,
    "potential_sha256": "28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_system(elements):
    symbols = set(elements)
    require(
        symbols and all(isinstance(symbol, str) and atomic_numbers.get(symbol, 0) > 0 for symbol in symbols),
        f"Invalid chemical-system elements {elements!r}",
    )
    return "-".join(sorted(symbols))


def prepare(args):
    test_ids = read_json(args.splits)["mp20"]["test"]
    require(len(set(test_ids)) == len(test_ids), "MP-20 test split contains duplicate material IDs")
    require(0 < args.count <= len(test_ids), "Count must be positive and fit in the MP-20 test split")
    ids = random.Random(args.seed).sample(test_ids, args.count)
    requested = set(ids)
    systems = {}
    with args.csv.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            material_id = row["material_id"]
            if material_id in requested:
                require(material_id not in systems, f"Duplicate CSV entry for {material_id}")
                systems[material_id] = canonical_system(ast.literal_eval(row["elements"]))
    require(systems.keys() == requested, "One or more selected MP-20 test IDs are missing from the CSV")
    manifest = {
        "dataset": "MP-20",
        "split": "test",
        "seed": args.seed,
        "requested": args.count,
        "splits_sha256": file_hash(args.splits),
        "csv_sha256": file_hash(args.csv),
        "conditions": [
            {"sample_index": index, "material_id": material_id, "chemical_system": systems[material_id]}
            for index, material_id in enumerate(ids)
        ],
    }
    write_json(args.output, manifest)
    print(f"Wrote {args.count} conditions ({len(set(systems.values()))} chemical systems) to {args.output}")


def index(value, upper):
    require(isinstance(value, Integral) and not isinstance(value, bool) and 0 <= value < upper,
            f"Out-of-range or invalid sample index {value!r}")
    return int(value)


def measure(run, manifest, digest):
    conditions = manifest["conditions"]
    attempted = len(conditions)
    sample_path = run / "samples.extxyz"
    sampler = read_json(run / "samples.extxyz.json")
    require(sampler["requested"] == attempted, "Sample and condition counts disagree")
    require(sampler["settings"]["conditions_sha256"] == digest, "Sampler used a different conditions file")
    frames = load_frames(sample_path)
    exported = len(frames)
    require(sampler["written"] == exported and sampler["invalid"] == attempted - exported,
            "Sample manifest disagrees with exported frame count")
    sample_ids = [index(atoms.info["sample_index"], attempted) for atoms in frames]
    invalid = [index(value, attempted) for value in sampler["invalid_indices"]]
    require(len(sample_ids) + len(invalid) == attempted and len(set(sample_ids + invalid)) == attempted,
            "Sample indices and omitted indices must form a complete partition")

    evaluation = run / "evaluation-500"
    score = read_json(evaluation / "summary.json")
    require(score["attempted"] == attempted and score["exported"] == exported, "Evaluator counts disagree")
    require(score["omitted_by_sampler_or_exporter"] == len(invalid), "Evaluator omitted count disagrees")
    require(score["input_sha256"] == file_hash(sample_path), "Evaluator input differs from sample file")
    require(score["reference_sha256"] == REFERENCE_SHA256 and score["energy_correction_scheme"] == "MP2020"
            and score["structure_matcher"] == "disordered" and score["settings"] == RELAXATION,
            "Evaluation did not use the pinned MatterGen/MatterSim protocol")
    scored = score["scored"]
    require(0 <= scored <= score["relaxed"] <= exported and score["official_metrics_available"] is (scored > 0),
            "Inconsistent evaluator frame counts")
    failed = {index(int(frame), exported) for frame in score["unsuccessful_exported_frames"]}
    require(len(failed) == exported - scored, "Unsuccessful exported frames disagree with scored count")

    draws = [
        {**condition, "generated_chemical_system": None, "S": None, "U": None, "N": None,
         "P": False, "SUN": False, "SUNP": False}
        for condition in conditions
    ]
    for sample_id, atoms in zip(sample_ids, frames, strict=True):
        system = canonical_system(atoms.get_chemical_symbols())
        draw = draws[sample_id]
        draw["generated_chemical_system"] = system
        draw["P"] = system == draw["chemical_system"]

    if scored:
        details = read_json(evaluation / "detailed_metrics.json")
        aggregates = read_json(evaluation / "metrics.json")
        scored_ids = [index(value, exported) for value in details[INDEX_KEY]]
        require(len(scored_ids) == len(set(scored_ids)) == scored and not failed.intersection(scored_ids),
                "Scored and unsuccessful frame indices do not form a complete partition")
        for label, (column, metric) in METRICS.items():
            flags = details[column]
            require(len(flags) == scored and all(type(flag) is bool for flag in flags),
                    f"Malformed official {label} flags")
            for exported_id, flag in zip(scored_ids, flags, strict=True):
                draws[sample_ids[exported_id]][label] = flag
            denominator = attempted if label in ("S", "SUN") else scored
            require(math.isclose(aggregates[metric]["value"], sum(flags) / denominator, rel_tol=0, abs_tol=1e-12),
                    f"Official {label} aggregate disagrees with detailed flags")
        for exported_id in scored_ids:
            draw = draws[sample_ids[exported_id]]
            require(draw["SUN"] == (draw["S"] and draw["U"] and draw["N"]), "Official SUN masks disagree")
            draw["SUNP"] = draw["SUN"] and draw["P"]

    metrics = {}
    for label in ("S", "U", "N", "P", "SUN", "SUNP"):
        count = sum(draw[label] is True for draw in draws)
        denominator = scored if label in ("U", "N") else attempted
        metrics[label] = {
            "count": count,
            "denominator": denominator,
            "rate_percent": 100 * count / denominator if denominator else None,
        }
    require(metrics["SUN"]["count"] == score["sun_count"], "Summary SUN count disagrees with detailed flags")
    require(math.isclose(metrics["SUN"]["rate_percent"], score["sun_rate_percent"], rel_tol=0, abs_tol=1e-12),
            "Summary SUN rate disagrees with detailed flags")
    return {
        "sampler_seed": sampler["seed"],
        "sampler_settings": sampler["settings"],
        "attempted": attempted,
        "exported": exported,
        "relaxed": score["relaxed"],
        "scored": scored,
        "metrics": metrics,
        "draws": draws,
    }


def report(args):
    manifest = read_json(args.conditions)
    expected = manifest["conditions"]
    require(expected and manifest["requested"] == len(expected), "Missing or inconsistent condition count")
    for sample_index, row in enumerate(expected):
        require(row["sample_index"] == sample_index, "Condition manifest must use consecutive, ordered sample indices")
        require(row["chemical_system"] == canonical_system(row["chemical_system"].split("-")),
                f"Condition {sample_index} is not a canonical chemical-system string")
    digest = file_hash(args.conditions)
    base = measure(args.base, manifest, digest)
    residual = measure(args.residual, manifest, digest)
    require(base["sampler_seed"] == residual["sampler_seed"], "Base and residual used different sampling seeds")
    for key in ("sampler", "steps", "batch_size"):
        require(base["sampler_settings"][key] == residual["sampler_settings"][key],
                f"Base and residual sampling settings differ for {key}")
    require(args.base.resolve().parent == args.residual.resolve().parent,
            "Base and residual must be arms of the same paired sample batch")
    pair = read_json(args.base.parent / "pair.json")
    require(
        pair["target_manifest_sha256"] == digest
        and pair["attempts_per_arm"] == len(expected)
        and pair["seed"] == base["sampler_seed"]
        and all(pair[key] == base["sampler_settings"][key] for key in ("steps", "batch_size")),
        "Paired sampling manifest disagrees with the evaluated arms",
    )
    for path in (args.base, args.residual):
        require(read_json(path / "attempts.json")["initial_noise_sha256"] == pair["initial_noise_sha256"],
                f"Initial noise is not shared between arms: {path}")

    deltas = {}
    for label, metric in residual["metrics"].items():
        base_rate = base["metrics"][label]["rate_percent"]
        rate = metric["rate_percent"]
        deltas[label] = rate - base_rate if rate is not None and base_rate is not None else None
    write_json(args.output, {
        "conditions_sha256": digest,
        "paired_sampling": pair,
        "property": "exact chemical-system element-set match on exported raw structures",
        "reference_sha256": REFERENCE_SHA256,
        "relaxation": RELAXATION,
        "base": base,
        "residual": residual,
        "residual_minus_base_percentage_points": deltas,
    })
    print("| Arm | S | U | N | P | SUN | SUNP |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, result in (("Base", base), ("Residual", residual)):
        values = []
        for metric in result["metrics"].values():
            count, denominator, rate = metric["count"], metric["denominator"], metric["rate_percent"]
            values.append(f"{count}/{denominator} ({rate:.2f}%)" if rate is not None else "unavailable")
        print("| " + " | ".join([name, *values]) + " |")
    delta_row = [f"{value:+.2f} pp" if value is not None else "unavailable" for value in deltas.values()]
    print("| " + " | ".join(["Residual − base", *delta_row]) + " |")
    print(f"Saved {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_args = commands.add_parser("prepare", help="Select held-out MP-20 test conditions")
    prepare_args.add_argument("--splits", type=Path, default=ROOT / "sources/glass/glass/splits.json")
    prepare_args.add_argument("--csv", type=Path, default=ROOT / "data/mp20-diversity/raw/all.csv")
    prepare_args.add_argument("--count", type=int, default=128)
    prepare_args.add_argument("--seed", type=int, default=42)
    prepare_args.add_argument("--output", type=Path, required=True)
    prepare_args.set_defaults(run=prepare)
    report_args = commands.add_parser("report", help="Combine official SUN results and exact condition matching")
    report_args.add_argument("--conditions", type=Path, required=True)
    report_args.add_argument("--base", type=Path, required=True)
    report_args.add_argument("--residual", type=Path, required=True)
    report_args.add_argument("--output", type=Path, required=True)
    report_args.set_defaults(run=report)
    args = parser.parse_args()
    try:
        args.run(args)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
