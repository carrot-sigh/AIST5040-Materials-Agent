"""Versioned round loop: reserve immutable CRN opportunities before physical work."""
from dataclasses import asdict
from pathlib import Path
from time import time

from materials_agent.evaluation.v3.diagnostic_feedback import build_feedback, statistics
from materials_agent.evaluation.v3.margin_reward import MarginRewardConfig
from .crn_pool import POOL_SIZE, PoolKey, read, sha, verify_pool
from .hybrid_diagnostic_v25 import VERSION as WIRE_V1
from .hybrid_diagnostic_v26 import VERSION, context_v2
from .hybrid_runner_v25 import HybridRunnerV25
from .hybrid_worker import HybridRunner
from .journal import digest, save


class CRNRunner(HybridRunnerV25):
    def __init__(self, root, config, pool, planner, pipeline, journal):
        if config.get("crn_enabled") is not True or config["diagnostic_prompt_version"] != VERSION:
            raise ValueError("CRN runner requires an explicit versioned CRN config")
        HybridRunner.__init__(self, root, config, pool, planner, pipeline, journal)
        self.reward_config = MarginRewardConfig(**config["search_reward"])
        self.prompt_version = WIRE_V1
        if (self.rounds, self.generation_slots, self.evaluation_slots) != (4, POOL_SIZE, 4):
            raise ValueError("unexpected CRN logical budget")

    def payload(self, variant, rounds):
        payload = super().payload(variant, rounds)
        if self.config["phase7_feedback"] == "diagnostic":
            payload["prior_context"] = context_v2(payload["prior_context"])
        return payload

    def reservation(self, number, system, history):
        key = PoolKey(self.config["benchmark_seed"], system, history.count(system),
                      self.config["generator_config_hash"])
        return key, dict(round=number, generation_slots=self.generation_slots,
                         evaluation_slots=self.evaluation_slots, seed=key.generation_seed, system=system,
                         crn_pool_key=asdict(key))

    def _decision(self, variant, number, rounds):
        payload = self.payload(variant, rounds)
        key = "initial_shared" if number == 1 else f"{variant}_{number}"
        path = self.root / "decisions" / f"{key}.json"
        if path.exists():
            data = read(path)
            if data["payload_sha256"] != digest(payload):
                raise ValueError("decision payload changed")
            return data["decision"]
        save(self.root / "inputs" / f"{key}.json", payload)

        def choose():
            self.planner.log_key = key
            decision = self.planner.select_system(payload)
            if decision["selected_chemical_system"] not in self.pool["executable_systems"]:
                raise ValueError("invalid policy action")
            save(path, {"payload_sha256": digest(payload), "decision": decision})
            return decision

        return self.journal.run(f"decision:{key}", payload, choose)

    def search(self):
        variant, = self.variants
        seal = self.root / "seals" / f"{variant}.json"
        if not seal.exists():
            rounds = self.load_rounds(variant)
            if [r["round"] for r in rounds] != list(range(1, len(rounds) + 1)):
                raise ValueError("noncontiguous CRN trajectory")
            for number in range(len(rounds) + 1, self.rounds + 1):
                decision = self._decision(variant, number, rounds)
                system = decision["selected_chemical_system"]
                key, budget = self.reservation(number, system, [r["chemical_system"] for r in rounds])
                path = self.root / "reservations" / variant / f"round-{number}.json"
                if path.exists() and read(path) != budget:
                    raise ValueError("CRN reservation changed on resume")
                if not path.exists():
                    save(path, budget)
                generation = self.pipeline.generate_reserved(key, path, budget)
                screening = self.pipeline.screen(generation, system)
                raw = self.pipeline.evaluate(generation, system, screening, "chgnet")
                rows = self.annotate(raw, variant, number, "chgnet")
                scalar, diag = build_feedback(rows, novelty_collisions={
                    r["candidate_id"]: r.get("novelty_collision_ids") for r in rows})
                scalar["operational_hits"] = sum((r.get("registry") or {}).get("discovery_credit", {}).get(
                    "operational", False) for r in rows)
                scalar["auxiliary_reward"] = statistics([r["reward"]["reward"] for r in rows])
                scalar.update(allocated_slots=self.evaluation_slots, unused_slots=self.evaluation_slots-len(rows))
                record = dict(round=number, chemical_system=system, seed=key.generation_seed, decision=decision,
                              generation=generation, screening=screening, candidates=rows,
                              feedback={"scalar": scalar, "diagnostic_candidates": diag["candidates"]},
                              mean_reward=sum(r["reward"]["reward"] for r in rows)/self.evaluation_slots,
                              logical_budget=budget, unused_evaluation_slots=self.evaluation_slots-len(rows))
                save(self.root / "trajectories" / variant / f"round-{number}.json", record)
                rounds.append(record)
                print("SEARCH", variant, number, system, "cache_hit", generation["crn"]["cache_hit"], flush=True)
            paths = list((self.root / "trajectories" / variant).glob("round-*.json"))
            paths += list((self.root / "decisions").glob("*.json"))
            files = {str(p.relative_to(self.root)): digest(read(p)) for p in paths}
            save(seal, dict(files=files, sealed_unix=time(), trajectory_sha256=digest(files),
                            generation_slots=self.rounds*self.generation_slots,
                            evaluation_slots=self.rounds*self.evaluation_slots))
        self.verify_seal(variant)
        companion = self.root / "seals" / "physical-files.json"
        if not companion.exists():
            save(companion, self._artifacts(variant))
        self.verify_complete(variant)

    def _artifacts(self, variant):
        artifacts, history = {}, []
        rounds = self.load_rounds(variant)
        if [r["round"] for r in rounds] != list(range(1, self.rounds + 1)):
            raise ValueError("incomplete sealed CRN trajectory")
        for record in rounds:
            n, system = record["round"], record["chemical_system"]
            key, expected = self.reservation(n, system, history)
            history.append(system)
            reservation = self.root / "reservations" / variant / f"round-{n}.json"
            directory = self.root / "physical" / key.identifier / "generation"
            generation = record["generation"]
            if (read(reservation) != expected or record["logical_budget"] != expected or
                    record["seed"] != key.generation_seed or generation["key"] != key.identifier or
                    Path(generation["directory"]) != directory.parent):
                raise ValueError("CRN reservation mismatch")
            fingerprint, data = verify_pool(directory, key)
            receipt = read(directory / "crn_receipt.json")
            if (generation["crn"] != receipt or fingerprint != receipt["pool_manifest_sha256"] or
                    receipt["crn_pool_key"] != asdict(key) or
                    read(directory / "candidate_manifest.json") != data["candidates"] or
                    generation["metadata"] != read(directory / "generation_metadata.json")):
                raise ValueError("CRN physical seal mismatch")
            selected = record["screening"]["selected"]
            source = {r["candidate_id"]: r for r in data["candidates"]}
            if (len(selected) > self.evaluation_slots or len(selected) != len(record["candidates"]) or
                    any(s["candidate_id"] != r["physical_candidate_id"] or
                        s["cif_path"] != source[s["candidate_id"]]["cif_path"] or
                        s["cif_sha256"] != source[s["candidate_id"]]["cif_sha256"] or
                        r["original_cif_sha256"] != s["cif_sha256"]
                        for s, r in zip(selected, record["candidates"]))):
                raise ValueError("CRN selected original does not match sealed pool")
            for path in [reservation, *(directory / f for f in ("crn_receipt.json", "pool_manifest.json", "seal.json",
                                                                "generation_metadata.json", "candidate_manifest.json")),
                         *(directory / "candidate_pool" / r["cif_path"] for r in data["candidates"])]:
                artifacts[path] = sha(path)
            for row in record["candidates"]:
                energy = row["energy_record"]
                if energy["status"] == "success":
                    path = Path(energy["relaxed_cif"])
                    if sha(path) != energy["relaxed_cif_sha256"]:
                        raise ValueError("relaxed structure changed")
                    artifacts[path] = energy["relaxed_cif_sha256"]
        return {str(p.relative_to(self.root)): h for p, h in artifacts.items()}
