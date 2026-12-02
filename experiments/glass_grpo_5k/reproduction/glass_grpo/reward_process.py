"""Run crystal reward evaluators in their respective pinned environments."""

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path


def serialize_frames(atoms):
    return [
        {"numbers": frame.numbers.tolist(), "positions": frame.positions.tolist(),
         "cell": frame.cell.array.tolist()} if frame is not None else None
        for frame in atoms
    ]


def worker(root, log_directory, phase_diagram_cache_size, profile, return_details):
    # Give the subprocess protocol a clean stream. Upstream libraries also print.
    protocol = sys.stdout
    sys.stdout = sys.stderr
    from ase import Atoms
    from glass_grpo.reward import GlassReward

    def send(message):
        print(json.dumps(message, allow_nan=False), file=protocol, flush=True)

    with GlassReward(
        potential_path=root / "weights/mattersim-v1.0.0-1M.pth",
        reference_path=root / "weights/reference_MP2020correction.gz",
        work_dir=log_directory,
        device="cuda:0",
        phase_diagram_cache_size=phase_diagram_cache_size,
        profile_relaxation=profile,
        return_details=return_details,
    ) as reward:
        send({"ready": True})
        for line in sys.stdin:
            frame_data = json.loads(line)
            atoms = [Atoms(**frame, pbc=True) if frame is not None else None for frame in frame_data]
            flags = reward.evaluate(atoms)
            result = {
                "flags": flags.tolist(), "scored": int(reward.last_diagnostics["scored"]),
                "timings_sec": reward.last_diagnostics["timings_sec"],
                "phase_diagram_cache": reward.last_diagnostics["phase_diagram_cache"],
            }
            if return_details:
                result["hull_energies"] = reward.last_diagnostics["energy_above_hull_ev_per_atom"]
                result["relaxed_frames"] = reward.last_diagnostics["relaxed_frames"]
            send(result)


class RewardPool:
    def __init__(self, root, log_directory, gpus, workers_per_gpu=1, phase_diagram_cache_size=0, profile=False,
                 return_details=False):
        self.root = root
        self.log_directory = log_directory
        self.gpus = gpus
        self.workers_per_gpu = workers_per_gpu
        self.phase_diagram_cache_size = phase_diagram_cache_size
        self.profile = profile
        self.return_details = return_details
        self.workers = []
        self.last_diagnostics = {}
        self.last_details = None

    def _worker_command(self):
        return [str(self.root / "envs/mattergen/bin/python"), "-u", "-m", "glass_grpo.reward_process",
                str(self.root), str(self.log_directory), str(self.phase_diagram_cache_size),
                "1" if self.profile else "0", "1" if self.return_details else "0"]

    def __enter__(self):
        try:
            for gpu, worker_index in (
                (gpu, worker_index) for gpu in self.gpus for worker_index in range(self.workers_per_gpu)
            ):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(self.root))
                suffix = f"-worker{worker_index}" if self.workers_per_gpu > 1 else ""
                log = self.log_directory / f"reward-gpu{gpu}{suffix}.log"
                with log.open("a", buffering=1) as stderr:
                    process = subprocess.Popen(
                        self._worker_command(),
                        cwd=self.root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=stderr, text=True, bufsize=1,
                    )
                self.workers.append((process, log))
            for process, log in self.workers:
                if not self._receive(process, log).get("ready"):
                    raise RuntimeError(f"Reward worker failed to initialize. See {log}")
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        for process, _ in self.workers:
            process.stdin.close()
        for process, _ in self.workers:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            process.stdout.close()
        self.workers.clear()

    @staticmethod
    def _send(process, log, frames):
        try:
            process.stdin.write(json.dumps(frames, allow_nan=False) + "\n")
            process.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError(f"Reward worker exited while receiving a batch. See {log}") from exc

    @staticmethod
    def _receive(process, log):
        line = process.stdout.readline()
        if not line:
            raise RuntimeError(f"Reward worker exited without a result. See {log}")
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Unexpected reward worker output. See {log}") from exc

    def evaluate(self, atoms):
        frames = serialize_frames(atoms)
        n_workers = min(len(self.workers), len(frames))
        requests = []
        for index, (process, log) in enumerate(self.workers[:n_workers]):
            start = len(frames) * index // n_workers
            stop = len(frames) * (index + 1) // n_workers
            self._send(process, log, frames[start:stop])
            requests.append((process, log, stop - start))

        flags = []
        scored = 0
        diagnostics = []
        hull_energies, relaxed_frames = [], []
        for process, log, count in requests:
            result = self._receive(process, log)
            if len(result["flags"]) != count or not 0 <= result["scored"] <= count:
                raise RuntimeError(f"Reward result does not match requested batch length. See {log}")
            flags.extend(result["flags"])
            scored += result["scored"]
            if self.return_details:
                if len(result["hull_energies"]) != count or len(result["relaxed_frames"]) != count:
                    raise RuntimeError(f"Reward details do not match requested batch length. See {log}")
                hull_energies.extend(result["hull_energies"])
                relaxed_frames.extend(result["relaxed_frames"])
            if self.profile:
                diagnostics.append({"attempted": count, "scored": result["scored"],
                                    "timings_sec": result["timings_sec"],
                                    "phase_diagram_cache": result["phase_diagram_cache"]})
        if self.profile:
            self.last_diagnostics = {
                "input_sha256": hashlib.sha256(json.dumps(frames, allow_nan=False).encode()).hexdigest(),
                "workers": diagnostics,
            }
        if self.return_details:
            from ase import Atoms

            relaxed_atoms = [Atoms(**frame, pbc=True) if frame is not None else None for frame in relaxed_frames]
            self.last_details = (hull_energies, relaxed_atoms)
        return flags, scored


class ChemeleonRewardPool(RewardPool):
    """Keep the full rollout batch together for Chemeleon2's relative reward terms."""

    def __init__(self, root, log_directory, gpus, *, reward_term="all"):
        super().__init__(root, log_directory, gpus)
        self.reward_term = reward_term

    def _worker_command(self):
        return [str(self.root / "envs/chemeleon2/bin/python"), "-u", "-m",
                "glass_grpo.chemeleon_worker", str(self.root), "--reward-term", self.reward_term]

    def evaluate(self, atoms):
        process, log = self.workers[0]
        self._send(process, log, serialize_frames(atoms))
        response = self._receive(process, log)
        rewards, diagnostics = response["rewards"], response["diagnostics"]
        if len(rewards) != len(atoms) or not all(math.isfinite(reward) for reward in rewards):
            raise RuntimeError(f"Expected one finite Chemeleon2 reward per attempted sample. See {log}")
        if diagnostics["attempted"] != len(atoms) or not 0 <= diagnostics["scored"] <= len(atoms):
            raise RuntimeError(f"Chemeleon2 reward counts do not match requested batch length. See {log}")
        if diagnostics["reward_term"] != self.reward_term:
            raise RuntimeError(f"Chemeleon2 worker did not use the requested reward term. See {log}")
        return rewards, diagnostics


if __name__ == "__main__":
    worker(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1",
           len(sys.argv) > 5 and sys.argv[5] == "1")
