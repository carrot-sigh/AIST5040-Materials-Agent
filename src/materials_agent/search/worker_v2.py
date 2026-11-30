"""Adapt the existing physical pipeline and trajectory runner to independent workers."""
from hashlib import sha256
from pathlib import Path
import re

from .correction_v2 import LocalFailure
from .isolated_v2 import PAIR, load
from .journal import digest, save
from .runtime import ExperimentRunner


def sha(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


class SharedPlanner:
    def __init__(self, planner, path):
        self.planner, self.path = planner, path

    def select_system(self, payload):
        if self.log_key != "initial_shared":
            self.planner.log_key = self.log_key
            return self.planner.select_system(payload)
        shared = load(self.path)
        if shared["payload_sha256"] != digest(payload) or shared["decision_sha256"] != digest(shared["decision"]):
            raise ValueError("shared decision integrity failure")
        return shared["decision"]


def prepare_shared(runner, planner, path):
    payload = runner.payload("scalar", [])
    if payload != runner.payload("diagnostic", []):
        raise ValueError("initial payloads differ")
    planner.log_key = "initial_shared"
    decision = runner.journal.run("decision:initial_shared", payload, lambda: planner.select_system(payload))
    data = {"payload_sha256": digest(payload), "decision": decision, "decision_sha256": digest(decision)}
    if path.exists() and load(path) != data:
        raise ValueError("shared decision changed")
    save(path, data)


def scientific_errors(rows):
    """Do not let legacy candidate exception-to-record converters hide infrastructure bugs."""
    for row in rows:
        energy = row["energy_record"]
        if energy["status"] == "failed" and energy.get("error") != "ValueError: nonfinite energy":
            raise RuntimeError("unexpected relaxation failure; inspect preserved candidate records")
        eos = row.get("eos") or {}
        if any(err and not err.startswith("ionic relaxation did not converge")
               for err in eos.get("point_errors", [])):
            raise RuntimeError("unexpected EOS volume-point failure; inspect preserved candidate records")
        if eos.get("status") == "fit_failed" and not (eos.get("error") or "").startswith("EOSError:"):
            raise RuntimeError("unexpected EOS fit failure; inspect preserved candidate records")


class CheckedPhysics:
    def __init__(self, inner, generation_slots, evaluation_slots, inject_empty=False):
        self.inner, self.generation_slots, self.evaluation_slots = inner, generation_slots, evaluation_slots
        self.inject_empty = inject_empty

    def generate(self, system, seed):
        if self.inject_empty:
            return self._empty()
        try:
            generation = self.inner.generate(system, seed)
        except ValueError as exc:
            # Frozen MatterGen parser throws a generic ValueError for exact count errors.
            # Do not turn corrupt ZIPs, partial/extra output, or bad hashes into local failures.
            if re.fullmatch(r"expected exactly \d+ generated structures; found 0", str(exc)):
                return self._empty()
            raise
        count = generation["metadata"]["actual_generated_count"]
        if type(count) is not int or count not in (0, self.generation_slots):
            raise ValueError("generated count violates scientific allocation")
        if not count:
            return self._empty()
        return generation

    @staticmethod
    def _empty():
        raise LocalFailure("empty_generation_output")

    def screen(self, generation, system):
        screened = self.inner.screen(generation, system)
        if len(screened["selected"]) > self.evaluation_slots:
            raise ValueError("screening budget violation")
        # Failed eligibility is a valid unused slot; unexpected SPE exceptions are not.
        for row in screened["rows"]:
            if row.get("spe_status") == "failed" and row.get("error") != "ValueError: nonfinite SPE":
                raise RuntimeError("unexpected CHGNet SPE failure; inspect preserved screening records")
        return screened

    def evaluate(self, generation, system, screening, backend):
        rows = self.inner.evaluate(generation, system, screening, backend)
        if len(rows) != len(screening["selected"]) or [r["candidate_id"] for r in rows] != [
                c["candidate_id"] for c in screening["selected"]]:
            raise ValueError("physical evaluation changed the sealed candidate selection")
        scientific_errors(rows)
        return rows


class MethodRunner(ExperimentRunner):
    """Reuse the frozen aggregation, round construction, registry and base seal."""
    def _artifacts(self, variant):
        artifacts = {}
        rounds = self.load_rounds(variant)
        if [r["round"] for r in rounds] != list(range(1, self.rounds + 1)):
            raise ValueError("incomplete/noncontiguous sealed trajectory")
        for record in rounds:
            n = record["round"]
            reservation = self.root / "reservations" / variant / f"round-{n}.json"
            expected = {"round": n, "generation_slots": self.generation_slots, "evaluation_slots": self.evaluation_slots,
                        "seed": self.config["seed"] + n - 1, "system": record["chemical_system"]}
            if load(reservation) != expected or record["logical_budget"] != expected:
                raise ValueError("reservation mismatch")
            artifacts[reservation] = sha(reservation)
            directory = Path(record["generation"]["directory"]) / "generation"
            manifest = directory / "candidate_manifest.json"
            artifacts[manifest] = sha(manifest)
            for entry in load(manifest):
                source = directory / "candidate_pool" / entry["cif_path"]
                file_hash = sha(source)
                if file_hash != entry["cif_sha256"]:
                    raise ValueError("generated structure changed")
                artifacts[source] = file_hash
            for row in record["candidates"]:
                energy = row["energy_record"]
                if energy["status"] == "success":
                    path = Path(energy["relaxed_cif"])
                    if sha(path) != energy["relaxed_cif_sha256"]:
                        raise ValueError("relaxed structure changed")
                    artifacts[path] = energy["relaxed_cif_sha256"]
        return {str(p.relative_to(self.root)): h for p, h in artifacts.items()}

    def search(self):
        variant, = self.variants
        super().search()
        companion = self.root / "seals" / "physical-files.json"
        # Recover from interruption between the existing atomic seal and its file manifest.
        if not companion.exists():
            save(companion, self._artifacts(variant))
        self.verify_complete(variant)

    def verify_complete(self, variant):
        seal = super().verify_seal(variant)
        expected = {f"trajectories/{variant}/round-{n}.json" for n in range(1, self.rounds + 1)}
        expected |= {"decisions/initial_shared.json", *(f"decisions/{variant}_{n}.json" for n in range(2, self.rounds + 1))}
        if set(seal["files"]) != expected or load(self.root / "seals" / "physical-files.json") != self._artifacts(variant):
            raise ValueError("physical or trajectory seal changed")
        if variant in PAIR:
            shared = load(self.root.parent / "shared" / "decision.json")
            local = load(self.root / "decisions" / "initial_shared.json")
            if (local != {k: shared[k] for k in ("decision", "payload_sha256")}
                    or digest(shared["decision"]) != shared["decision_sha256"]):
                raise ValueError("shared initial checkpoint changed")

    def final_evaluate(self):
        variant, = self.variants
        self.verify_complete(variant)
        reservation = self.root / "mattersim_reservation.json"
        budget = {"slots": self.rounds * self.evaluation_slots,
                  "trajectory_sha256": load(self.root / "seals" / f"{variant}.json")["trajectory_sha256"]}
        if reservation.exists():
            if load(reservation) != budget:
                raise ValueError("MatterSim reservation changed")
        else:
            save(reservation, budget)
        return super().final_evaluate()
