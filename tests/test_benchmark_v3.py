import numpy as np
import pytest
from ase.calculators.calculator import Calculator, all_changes
from pymatgen.core import Lattice, Structure

from materials_agent.evaluation.v3.constraints import ElementConstraintConfig, check_elements, prescreen_structures
from materials_agent.evaluation.v3.eos import EOSConfig, EV_A3_TO_GPA, evaluate_eos
from materials_agent.evaluation.v3.benchmark import conjunction


def test_element_blacklist_and_allowlist():
    result = check_elements(["Fe", "Cd"])
    assert result["elemental_constraint_pass"] is False
    assert result["forbidden_elements"] == ["Cd"]
    assert "Cd" in result["failure_reason"]
    assert check_elements(["Si", "C"])["elemental_constraint_pass"] is True
    custom = ElementConstraintConfig(forbidden_elements=frozenset(), allowed_elements=frozenset({"Si", "O"}))
    result = check_elements(["Si", "C"], custom)
    assert result["elemental_constraint_pass"] is False
    assert result["elements_outside_allowlist"] == ["C"]


def test_invalid_symbols_fail_closed():
    result = check_elements(["Xx"])
    assert not result["elemental_constraint_pass"]
    assert result["invalid_elements"] == ["Xx"]


def test_prescreen_keeps_ids_and_separates_forbidden_candidates():
    candidates = [{"candidate_id": "ok", "elements": ["Si"]},
                  {"candidate_id": "excluded", "elements": ["Si", "Cd"]}]
    accepted, excluded = prescreen_structures(candidates, lambda c: c["elements"])
    assert [r["candidate"]["candidate_id"] for r in accepted] == ["ok"]
    assert [r["candidate"]["candidate_id"] for r in excluded] == ["excluded"]
    assert excluded[0]["forbidden_elements"] == ["Cd"]


class AnalyticEOSCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, equilibrium_volume, b0_gpa, atoms_per_cell):
        super().__init__()
        self.v0 = equilibrium_volume
        self.b0 = b0_gpa / EV_A3_TO_GPA
        self.n = atoms_per_cell

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        volume = atoms.get_volume()
        eta=(self.v0/volume)**(2/3)
        x=eta-1
        energy=(9*self.v0*self.b0/16)*(4*x**3+(6-4*eta)*x**2)
        self.results = {"energy": energy,
                        "forces": np.zeros((len(atoms), 3))}


def test_eos_fit_recovers_bulk_modulus_and_records_units():
    structure = Structure(Lattice.cubic(4.0), ["Si"], [[0,0,0]])
    expected = 110.0
    result = evaluate_eos(structure, AnalyticEOSCalculator(structure.volume, expected, 1))
    assert result.status == "success"
    assert result.bulk_modulus_gpa == pytest.approx(expected, rel=1e-5)
    assert len(result.sampled_volumes_ang3) == 7
    assert len(result.total_energies_ev) == 7
    assert result.ionic_converged == [True]*7
    assert result.fit_rmse_ev_atom < 1e-10
    assert result.config["volume_min_ratio"] == 0.94
    assert result.config["volume_max_ratio"] == 1.06


def test_eos_failed_point_is_not_encoded_as_zero_bulk_modulus():
    class Failing(Calculator):
        implemented_properties = ["energy", "forces"]
        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            raise RuntimeError("fixture failure")
    structure = Structure(Lattice.cubic(4.0), ["Si"], [[0,0,0]])
    result = evaluate_eos(structure, Failing())
    assert result.status == "ionic_nonconvergence"
    assert result.bulk_modulus_gpa is None
    assert all(value is None for value in result.total_energies_ev)
    assert all("fixture failure" in value for value in result.point_errors)


def test_eos_rejects_too_few_points():
    with pytest.raises(ValueError):
        EOSConfig(n_points=4)


def test_sunp_intersection_keeps_missing_metrics_unavailable():
    assert conjunction([True, True, False]) is False
    assert conjunction([True, None, True]) is None
    assert conjunction([True, True, True]) is True
