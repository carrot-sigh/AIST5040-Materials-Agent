"""Explicit operator launch. Uses the configured physical GPU lease and never queues."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DEFAULT_LEASE_DIR = ROOT / "results/codex_made_plus_v2_extension"

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads(path.read_text())

def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke","formal"))
    parser.add_argument("--gpu-uuid", required=True, help="UUID of an operator-authorized physical GPU")
    parser.add_argument("--glass-python", type=Path, required=True, help="Python executable in the pinned GLASS environment")
    parser.add_argument("--evaluation-python", type=Path, required=True, help="Python executable in the MatterGen environment")
    parser.add_argument("--lease-dir", type=Path, default=DEFAULT_LEASE_DIR, help="Shared GPU lease directory on the host")
    args = parser.parse_args()
    if not args.gpu_uuid.startswith("GPU-") or any(c not in "0123456789abcdefABCDEF-" for c in args.gpu_uuid[4:]):
        parser.error("expected an NVIDIA physical GPU UUID")
    manifest = read(OUT / "sampling_manifest.json")
    for path, expected in manifest["file_sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Pinned asset drift: {path}")
    reference = ROOT / manifest["reference_path"]
    if not reference.is_file() or digest(reference) != manifest["reference_sha256"]:
        raise ValueError("Verified official MP2020 reference required")
    potential = ROOT / manifest["mattersim_path"]
    stage = manifest[args.stage]
    smoke = OUT / "smoke" / "complete.json"
    plan_hash = digest(OUT / "sampling_manifest.json")
    if args.stage == "formal" and (not smoke.is_file() or read(smoke)["manifest_sha256"] != plan_hash):
        raise ValueError("A completed two-arm smoke with this frozen manifest is required")
    base = OUT / args.stage
    base.mkdir(exist_ok=True)
    if (base / "complete.json").exists():
        raise FileExistsError(f"{args.stage} already complete")
    uuid = args.gpu_uuid
    args.lease_dir.mkdir(parents=True, exist_ok=True)
    lease = args.lease_dir / f"{uuid}.lock"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "OMP_NUM_THREADS":"2", "OPENBLAS_NUM_THREADS":"2",
           "MKL_NUM_THREADS":"2", "PYTHONDONTWRITEBYTECODE":"1", "HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1"}
    with lease.open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True)
        if uuid.lower() in {line.lower().strip() for line in apps.splitlines()}:
            raise RuntimeError("The requested GPU has another compute client")
        devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
        assert uuid in [line.split(",")[1].strip() for line in devices.splitlines()]
        for seed in stage["seeds"]:
            pair = []
            for arm, ckpt in manifest["checkpoints"].items():
                job = base / str(seed) / arm
                scratch = base / str(seed) / f"tmp-{arm}"
                scratch.mkdir(parents=True, exist_ok=True)
                isolated_env = {**env, "TMPDIR": str(scratch), "MPLCONFIGDIR": str(scratch), "XDG_CACHE_HOME": str(scratch)}
                if not (job / "attempts.json").is_file():
                    subprocess.run([str(args.glass_python.absolute()), "-B", str(OUT/"generate_native.py"),
                                    "--release", str(ROOT / manifest["release_code"]), "--checkpoint", str(ROOT/ckpt["path"]),
                                    "--checkpoint-sha256", ckpt["sha256"], "--gpu-uuid", uuid,
                                    "--output", str(job), "--arm", arm, "--seed", str(seed),
                                    "--count", str(stage["attempts_per_arm_seed"])], env=isolated_env, check=True)
                rows = read(job / "attempts.json")
                assert len(rows) == stage["attempts_per_arm_seed"]
                assert all(r["checkpoint_sha256"] == ckpt["sha256"] and r["seed"] == seed for r in rows)
                pair.append((job, rows, isolated_env))
            assert [r["noise_sha256"] for r in pair[0][1]] == [r["noise_sha256"] for r in pair[1][1]]
            for job, rows, isolated_env in pair:
                originals = job / "samples.extxyz"
                relaxed = job / "relaxed.extxyz"
                target = job / "evaluation"
                eval_program = [str(args.evaluation_python.absolute()), "-B", str(ROOT / manifest["evaluator"])]
                if not relaxed.with_suffix(".extxyz.json").exists():
                    subprocess.run([*eval_program, "relax", "--input", str(originals), "--output", str(relaxed),
                                    "--potential", str(potential), "--device", "cuda:0", "--max-relax-steps", "500"],
                                   env=isolated_env, check=True)
                if not (target / "summary.json").exists():
                    subprocess.run([*eval_program, "score", "--original", str(originals), "--relaxed", str(relaxed),
                                    "--attempted", str(len(rows)), "--reference", str(reference), "--output", str(target)],
                                   env={**isolated_env, "CUDA_VISIBLE_DEVICES":""}, check=True)
                receipt = read(target / "summary.json")
                assert receipt["attempted"] == len(rows) and receipt["reference_sha256"] == manifest["reference_sha256"]
                if args.stage == "smoke" and not receipt["scored"]:
                    raise ValueError(f"No scored smoke structures in {job}")
        (base / "complete.json").write_text(json.dumps({"manifest_sha256":plan_hash, "stage":args.stage})+"\n")

if __name__ == "__main__":
    run()
