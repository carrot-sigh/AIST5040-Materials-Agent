from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from materials_codex.baselines.random_selectors.matched import METHODS, REFERENCE, SEEDS, MatchedBuffer, objective, schedule
from materials_codex.baselines.random_selectors.policy import RNG_NAMESPACE, choose, rng_key
from materials_codex.baselines.random_selectors.runner import search
from materials_codex.made_plus_v2.study import read
from materials_codex.multigenerator.contracts import Generation, generation_plan


def test_uniform_support_beyond_top_four():
    legal = [f"candidate_{i:02}" for i in range(11)]
    trials = 22_000
    counts = Counter(choose(legal, rng_key("R-MG", seed), 0) for seed in range(trials))
    assert set(counts) == set(legal)
    expected = trials / len(legal)
    assert all(abs(count - expected) < expected * 0.10 for count in counts.values())
    print(f"Uniformity check with {trials} independent seed keys over {len(legal)} IDs yielded {sorted(counts.values())}")


def test_reproducible_and_domain_separated_with_no_replacement():
    legal = [f"candidate_{i:02}" for i in range(16)]

    def sample(ids, method, seed):
        ids = list(ids)
        result = []
        key = rng_key(method, seed)
        for decision in range(len(ids)):
            pick = choose(ids, key, decision)
            ids.remove(pick)
            result.append(pick)
        return result

    first = sample(legal, "R-MG", 79601)
    assert first == sample(reversed(legal), "R-MG", 79601)
    assert set(first) == set(legal)
    assert len({tuple(sample(legal, method, seed)) for method in METHODS for seed in SEEDS}) == 10
    assert RNG_NAMESPACE != "matched-v2"
    assert len({rng_key(method, seed) for method in METHODS for seed in SEEDS}) == 10
    assert choose([], rng_key("R-MG", 79601), 1) is None
    with pytest.raises(ValueError, match="duplicate_eligible_ids"):
        choose(["same", "same"], rng_key("R-MG", 79601), 1)


def test_selection_projection_excludes_private_fields_and_keeps_older_candidates():
    class Candidate(dict):
        def __getitem__(self, key):
            assert key in {"status", "original_cif_hash"}, f"selector touched {key}"
            return super().__getitem__(key)

    session = MatchedBuffer.__new__(MatchedBuffer)
    session.lock = nullcontext
    session.s = {"stage": "open", "order": ["bought"], "candidates": {
        "old": Candidate(status="eligible", original_cif_hash="abc", chgnet=object(), mattersim=object()),
        "new": Candidate(status="eligible", original_cif_hash="xyz", spe=object(), origin=object()),
        "bought": Candidate(status="eligible", original_cif_hash="ghi"),
        "duplicate": Candidate(status="duplicate", original_cif_hash="abc"),
        "invalid": Candidate(status="out_of_domain", original_cif_hash="jkl"),
    }}
    assert session.eligible_cifs() == {"new": "xyz", "old": "abc"}
    session.s["stage"] = "sealed"
    with pytest.raises(ValueError, match="search_is_sealed"):
        session.eligible_cifs()


@pytest.mark.parametrize("method", METHODS)
def test_reference_request_schedule_and_attempt_semantics(method):
    obj = objective(read(REFERENCE / "protocol_frozen.json"))
    reference, generator = METHODS[method]
    for seed in SEEDS:
        state = read(REFERENCE / "episodes" / f"{reference}-{seed}" / "state.json")
        batches = schedule(method, seed, obj)
        assert [batch["request"] for batch in batches] == [op["params"] for op in state["operations"] if op["action"] == "generate"]
        assert sum(batch["request"]["num_attempts"] for batch in batches) == 64
        for batch in batches:
            q = Generation.model_validate(batch["request"])
            assert q.generator_id == generator
            assert batch["seed"] in {c["dispatch_seed"] for c in state["candidates"].values()}
            if generator == "chemeleon":
                assert q.formula in {"AlBC", "BNV"}
                assert q.max_factor == 1
                (_, atoms, samples), = generation_plan(q, obj)
                assert atoms == 3 and samples == q.num_attempts == 8
                with pytest.raises(ValueError, match="submitted_attempt_count_mismatch"):
                    generation_plan(q.model_copy(update={"num_attempts": 7}), obj)
            else:
                assert q.mode == "chemical_system" and q.target_hull == 0.05 and q.num_attempts == 8


def test_failed_purchase_consumes_slot_and_stops_without_replacement(tmp_path):
    class FailedSession:
        def __init__(self):
            self.root = tmp_path
            self.obj = SimpleNamespace(limits=SimpleNamespace(chgnet=16))
            self.s = {"ledger": {"chgnet": 0}}
            self.actions = []

        def checked(self, action, params):
            self.actions.append(action)
            if action == "evaluate":
                self.s["ledger"]["chgnet"] += 1
                raise RuntimeError("charged_failed_evaluation")

        def eligible_cifs(self):
            return {"a": "aaa", "b": "bbb"}

        def unscreened_cifs(self):
            return ["a", "b"]

        lock = staticmethod(nullcontext)

    session = FailedSession()
    with pytest.raises(RuntimeError, match="charged_failed_evaluation"):
        search(session, [{"stage": 0, "request": {}}], "R-MG", 79601)
    assert session.actions == ["generate", "screen", "screen", "evaluate"]
    entry, = read(Path(tmp_path) / "selection.json")["decisions"]
    assert entry["budget_before"]["chgnet"]["used"] == 0
    assert entry["budget_after"]["chgnet"]["used"] == 1
    assert entry["sampling_probability"] == {"numerator": 1, "denominator": 2}
