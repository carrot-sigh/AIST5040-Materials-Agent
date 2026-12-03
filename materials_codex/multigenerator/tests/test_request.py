import unittest
from materials_codex.multigenerator.request import compile_request,assess
from materials_codex.multigenerator.contracts import Limits
class RequestTests(unittest.TestCase):
    def test_units_and_exact(self):
        x=compile_request("Allow systems B-C-Ti; require elements B and C; exclude elements V; exact composition Ti2BC; EOS bulk modulus > 0.25 TPa; relaxed signed local hull < 0.04 eV/atom",Limits())
        self.assertEqual((x.min_gpa,x.max_hull,x.exact_formula),(250.,.04,"Ti2BC"))
        self.assertIsNone(assess(None,x)["qualified"])
    def test_unknown_clause(self):
        with self.assertRaisesRegex(ValueError,"uninterpreted"):compile_request("allow systems B-C-Ti; measured superconductivity",Limits())
    def test_conflicting_scope(self):
        with self.assertRaisesRegex(ValueError,"invalid allowed"):compile_request("allow systems B-C-Ti; exclude elements Ti",Limits())

