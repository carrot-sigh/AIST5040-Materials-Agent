"""One stdio connection owns one scientific execution. No filesystem arguments on the wire."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import json
import os

from pydantic import ValidationError
from materials_agent.search.crn_pool import PoolKey, verify_pool, sha
from materials_agent.search.journal import digest, save
from workflow_bench.archive import Archive, ArchiveError, ROOT, source, require
from .adapters import ReplayAdapter, LiveAdapter
from .contracts import CandidateFinding, Ledger, Receipt, TOOLS



def verdict(value):
    return "unknown" if value is None else ("pass" if value else "fail")


def finding(row, evidence_id):
    hull = row["hull_sensitivity"]["expanded_all"]
    eos = row["eos"] or {}
    h = hull.get("signed_reference_hull_distance_ev_atom") if hull.get("valid") else None
    k = eos.get("bulk_modulus_gpa") if eos.get("status") == "success" else None
    op = row["endpoints"]["operational"]["components"]
    return {"candidate_ref": row["physical_candidate_id"], "cif_sha256": row["original_cif_sha256"],
            "formula": row["formula"], "slot": row["slot"], "backend": row["backend"],
            "relaxed_hull": {"value": h, "unit": "eV/atom", "stage": "relaxed",
                             "availability": "observed" if h is not None else "missing",
                             "reason": None if h is not None else hull.get("error") or "relaxed_hull_unavailable"},
            "bulk_modulus": {"value": k, "unit": "GPa", "stage": "eos",
                             "availability": "observed" if k is not None else "missing",
                             "reason": None if k is not None else eos.get("status", "not_evaluated")},
            "criteria": {name: verdict(v) for name, v in op.items()},
            "discovery_credited": bool((row["registry"] or {}).get("discovery_credit", {}).get("operational")),
            "evidence_ref": evidence_id}


class Session:
    def __init__(self, root, mode="replay", seed=77001, allowed=(), round_limit=4):
        self.root, self.run_id, self.mode = root, root.name, mode
        self.seed, self.stage = seed, "ready"
        if type(round_limit) is not int or not 1 <= round_limit <= 4:
            raise ValueError("round limit must be in [1,4]")
        self.round_limit = round_limit
        self.limits = {"generation": 16*round_limit, "chgnet": 4*round_limit, "mattersim": 4*round_limit}
        self.ledger, self.pulls, self.rounds = Ledger(), Counter(), []
        self.visible, self.events, self.sources = {}, [], {}
        self.archive = Archive()
        if mode == "replay":
            self.adapter = ReplayAdapter(self.archive, seed, root)
        elif mode == "live" and allowed:
            self.adapter = LiveAdapter(self.archive, seed, root, allowed)
        else:
            raise ValueError("mode or authorized scope missing")
        self.generator = self.archive.identity["generator_config_hash"]
        self._persist()
        save(root / "identity.json", {"run_id": self.run_id, "mode": mode, "seed": seed,
             "protocol": self.archive.protocol, "generator_config_ref": self.generator,
             "authorized_systems": list(allowed), "limits": self.limits})

    def _persist(self):
        save(self.root / "ledger.json", {"mode": self.mode, "stage": self.stage,
             "limits": self.limits, "logical": self.ledger.model_dump(),
             "new_physical_compute": 0 if self.mode == "replay" else None})

    def _charge(self, field, amount):
        current = getattr(self.ledger, field)
        if field in self.limits:
            require(current + amount <= self.limits[field], field + "_limit", "budget_exhausted")
        setattr(self.ledger, field, current + amount)
        self._persist()

    def _reject(self, condition, reason):
        require(condition, reason, "invalid_request")

    def _publish(self, kind, pool, data):
        self.visible[(kind, pool)] = data
        save(self.root / "published" / kind / (pool + ".json"), data)
        return data

    def _event(self, tool, phase, **fields):
        event = {"index": len(self.events) + 1, "tool": tool, "phase": phase,
                 "stage": self.stage, "logical": self.ledger.model_dump(), **fields}
        with (self.root / "events.jsonl").open("a") as f:
            f.write(json.dumps(event, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.events.append(event)

    def call(self, tool, arguments):
        self._event(tool, "request", arguments=arguments)
        status, reason, data = "ok", None, {}
        try:
            arg = TOOLS[tool][0].model_validate(arguments)
            if hasattr(arg, "run_id"):
                self._reject(arg.run_id == self.run_id, "wrong_execution")
            data = getattr(self, tool)(arg)
        except (ValidationError, KeyError) as exc:
            if isinstance(exc, KeyError) and tool in TOOLS:
                status, reason, self.stage = "integrity_error", "missing_source_field", "blocked"
            else:
                status, reason = "invalid_request", "tool_or_arguments_invalid"
        except FileNotFoundError:
            status = "replay_unavailable" if self.mode == "replay" else "execution_failed"
            reason, self.stage = "source_file_missing", "blocked"
        except ArchiveError as exc:
            status, reason = exc.status, exc.code
            if self.stage in ("generating", "screening", "evaluating", "sealed") or status == "integrity_error":
                self.stage = "blocked"
        except Exception as exc:
            import traceback
            with (self.root / "host-errors.log").open("a") as stream:
                traceback.print_exc(file=stream)
            status, reason, self.stage = "execution_failed", type(exc).__name__, "blocked"
        self._persist()
        result = Receipt(run_id=self.run_id, mode=self.mode, status=status, reason=reason, stage=self.stage,
                         logical=self.ledger, data=data).model_dump()
        self._event(tool, "receipt", status=status, reason=reason, result_digest=digest(result))
        save(self.root / "receipts" / f"{len(self.events):04d}.json", result)
        return result

    def inspect_capabilities(self, arg):
        remaining = {k: lim - getattr(self.ledger, k) for k, lim in self.limits.items()}
        arms = self.adapter.coverage(self.pulls) if self.stage == "ready" and remaining["generation"] else []
        return {"mode": self.mode, "protocol_identity": self.archive.protocol, "generation_config_ref": self.generator,
                "checkpoint": self.archive.config["checkpoint_name"], "conditioning": self.archive.plan["generator"],
                "next_chemical_systems": arms, "limits": self.limits, "remaining": remaining,
                "models": {backend: self.archive.reference(next(iter(self.archive.actions)), backend)[0]
                           for backend in ("chgnet", "mattersim")},
                "reference_coverage": {s: {"missing_subsystems": a["coverage"]["missing_subsystems"],
                    "reference_hashes": {b: a["backends"][b]["reference_report_sha256"] for b in ("chgnet", "mattersim")}}
                    for s, a in self.archive.actions.items()},
                "criteria": {"relaxed_signed_local_hull_eV_per_atom": "< 0.10", "birch_murnaghan_eos_GPa": "> 200",
                             "novelty": self.archive.config["novelty_scope"], "uniqueness": self.archive.config["uniqueness_scope"]},
                "round_limit": self.round_limit, "generator_condition_names": ["chemical_system", "energy_above_hull"]}

    def generate_candidates(self, arg):
        self._reject(self.stage == "ready", "generation_out_of_order")
        self._reject(arg.generation_config_ref == self.generator, "generator_identity_mismatch")
        require(self.ledger.generation < self.limits["generation"], "round_limit", "budget_exhausted")
        arm = arg.chemical_system
        require(arm in self.adapter.coverage(self.pulls), "no_admitted_pool",
                "replay_unavailable" if self.mode == "replay" else "invalid_request")
        key = PoolKey(self.seed, arm, self.pulls[arm], self.generator)
        self.stage = "generating"
        self._charge("generation", 16)
        rd = self.adapter.generate(key)
        folder = rd.directory / "generation"
        fingerprint, manifest = verify_pool(folder, key)
        require(fingerprint == rd.generation["crn"]["pool_manifest_sha256"] and
                len(manifest["candidates"]) == 16, "generation_identity")
        self.rounds.append(rd)
        self.pulls[arm] += 1
        self.stage = "generated"
        return self._publish("generation", key.identifier, {"pool_id": key.identifier, "pool_key": asdict(key),
            "pool_manifest_sha256": fingerprint, "status": rd.generation["metadata"]["status"],
            "count": len(manifest["candidates"]), "candidates": [
                {"candidate_ref": r["candidate_id"], "cif_sha256": r["cif_sha256"]} for r in manifest["candidates"]]})

    def _current(self, arg, stage):
        self._reject(self.stage == stage and self.rounds and self.rounds[-1].key.identifier == arg.pool_id,
                     "stage_or_pool_mismatch")
        return self.rounds[-1]

    def screen_candidates(self, arg):
        rd = self._current(arg, "generated")
        self.stage = "screening"
        self._persist()
        try:
            rd.screening = self.adapter.screen(rd)
        finally:
            if self.mode == "live" and rd.screening is None:
                # The legacy journal writes intent before starting each SPE.
                import json
                attempts = sum(json.loads(p.read_text())["key"].startswith("spe-v3:" + rd.key.identifier + ":")
                               for p in (self.root / "operations").glob("*/intent.json"))
                self._charge("single_point", attempts)
        rows = rd.screening["rows"]
        self._charge("single_point", sum("spe_status" in r for r in rows))
        selected = [r["candidate_id"] for r in rd.screening["selected"]]
        require(len(selected) <= 4, "selection_over_budget")
        self.stage = "screened"
        return self._publish("screening", arg.pool_id, {"pool_id": arg.pool_id, "selected": selected,
            "source_sha256": sha(rd.origin if self.mode == "replay" else rd.directory / "screening_complete.json"),
            "score": "signed single-point hull + 0.02 * max(0, max_force - 0.50); frozen geometry backfill",
            "units": {"hull": "eV/atom", "force": "eV/angstrom"},
            "rows": [{k: r.get(k) for k in ("candidate_id", "cif_sha256", "formula", "v3_prefilter", "spe_status",
                      "spe_signed_hull_distance_ev_atom", "spe_max_force_ev_ang", "funnel_score")} for r in rows]})

    def _physics(self, rd, backend, number):
        rows, refs = self.adapter.evaluate(rd, backend, number)
        selected = rd.screening["selected"]
        require(len(rows) == len(refs) == len(selected), "evaluated_slot_count")
        findings = []
        for row, ref, target in zip(rows, refs, selected):
            require(row["original_cif_sha256"] == target["cif_sha256"] and
                    row["physical_candidate_id"] == target["candidate_id"], "sealed_candidate_mismatch")
            eid = digest([self.run_id, rd.key.identifier, backend, row["slot"], ref])
            self.sources[eid] = ref
            findings.append(CandidateFinding.model_validate(finding(row, eid)).model_dump())
        save(self.root / "sources.json", self.sources)
        return {"pool_id": rd.key.identifier, "findings": findings,
                "credited": sum(f["discovery_credited"] for f in findings)}

    def evaluate_candidates(self, arg):
        rd = self._current(arg, "screened")
        selected = [r["candidate_id"] for r in rd.screening["selected"]]
        self._reject(arg.candidate_refs == selected, "ordered_selection_required")
        self.stage = "evaluating"
        self._charge("chgnet", len(selected))
        data = self._physics(rd, "chgnet", len(self.rounds))
        self.stage = "ready"
        return self._publish("chgnet", arg.pool_id, data)

    def inspect_evidence(self, arg):
        if arg.evidence_ref is not None:
            self._reject(arg.view in ("chgnet","mattersim"), "physical_evidence_view_required")
            self._reject(arg.view != "mattersim" or self.stage == "final", "independent_results_not_released")
            rows = [f for (kind, pool), data in self.visible.items() if kind == arg.view
                    and (arg.pool_id is None or pool == arg.pool_id)
                    for f in data["findings"] if f["evidence_ref"] == arg.evidence_ref]
            self._reject(len(rows) == 1, "evidence_not_released")
            origin = self.sources[arg.evidence_ref]
            return {"finding": rows[0], "physical_identity": origin["physical_identity"],
                    "source": origin["source"], "reference": origin["reference"]}
        if arg.view == "history":
            return {"operations": [{k: e[k] for k in ("index", "tool", "stage", "status", "logical")}
                    for e in self.events if e["phase"] == "receipt"]}
        if arg.view == "mattersim":
            self._reject(self.stage == "final", "independent_results_not_released")
        values = [v for (kind, pool), v in self.visible.items() if kind == arg.view and
                  (arg.pool_id is None or pool == arg.pool_id)]
        self._reject(bool(values), "evidence_not_released")
        return {"records": values}

    def seal_and_validate(self, arg):
        self._reject(self.stage == "ready" and self.rounds, "cannot_seal_current_state")
        if arg.stop_reason == "budget_reached":
            self._reject(self.ledger.generation == self.limits["generation"], "budget_still_available")
        if arg.stop_reason == "no_legal_action":
            self._reject(not self.adapter.coverage(self.pulls), "actions_still_available")
        sealed = []
        for rd in self.rounds:
            pool = rd.key.identifier
            fingerprint, _ = verify_pool(rd.directory / "generation", rd.key)
            require(fingerprint == self.visible["generation", pool]["pool_manifest_sha256"], "raw_pool_changed")
            sealed.append({"pool_id": pool, "selected": [(r["candidate_id"], r["cif_sha256"]) for r in rd.screening["selected"]],
                           "chgnet_digest": digest(self.visible["chgnet", pool]), "manifest_hash": fingerprint})
        seal = {"ordered_pools": sealed, "stop_reason": arg.stop_reason, "logical": self.ledger.model_dump(),
                "protocol": self.archive.protocol, "run_id": self.run_id}
        save(self.root / "seal.json", seal)
        self.stage = "sealed"
        self._persist()
        self._event("seal_and_validate", "seal_committed", seal_sha256=sha(self.root / "seal.json"))
        results = []
        for n, rd in enumerate(self.rounds, 1):
            self._charge("mattersim", len(rd.screening["selected"]))
            data = self._physics(rd, "mattersim", n)
            results.append(self._publish("mattersim", rd.key.identifier, data))
        self.stage = "final"
        return {"seal_sha256": sha(self.root / "seal.json"), "pools": results,
                "credited": {b: sum(v["credited"] for (kind, _), v in self.visible.items() if kind == b)
                             for b in ("chgnet", "mattersim")}}

    def close(self):
        self.adapter.close()

