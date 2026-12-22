"""Unit and negative (bug-catching) tests for sympy-physics-verifier."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout

import sympy as sp

from sympy_verifier import (
    check_dimensional_equation,
    parse_dimensional_spec,
    run_all_checks,
    verify_dimensions,
    verify_lindblad,
    verify_mohr_euler,
    verify_ssh,
)
from sympy_verifier.cli import main as cli_main


class TestDimensionalAnalysis(unittest.TestCase):
    def test_builtin_si_identities_pass(self) -> None:
        res = verify_dimensions()
        self.assertTrue(res.passed, res.errors)
        self.assertEqual(res.details["equations_checked"], 4)
        self.assertEqual(res.details["equations_passed"], 4)

    def test_custom_valid_equations_pass(self) -> None:
        f_eq = check_dimensional_equation("F", {"m": 1, "a": 1})
        p_eq = check_dimensional_equation("p", {"m": 1, "v": 1})
        lhs, rhs, _ = parse_dimensional_spec("omega=k^(1/2)*m^(-1/2)")
        om_eq = check_dimensional_equation(lhs, rhs)
        lhs2, rhs2, _ = parse_dimensional_spec("E:p=2,m=-1")
        ke_eq = check_dimensional_equation(lhs2, rhs2)
        self.assertTrue(f_eq["passed"])
        self.assertTrue(p_eq["passed"])
        self.assertTrue(om_eq["passed"])
        self.assertTrue(ke_eq["passed"])

    def test_negative_wrong_exponent_caught(self) -> None:
        bad = check_dimensional_equation("E", {"m": 1, "c": 3}, name="E = m*c^3")
        self.assertFalse(bad["passed"])
        self.assertNotEqual(bad["residual"], ["0", "0", "0"])

    def test_negative_custom_mismatch_via_verify_dimensions(self) -> None:
        res = verify_dimensions(
            custom_equations=[("P_cr", {"E_mod": 1, "I": 1, "L": -3}, "P_cr = E*I/L^3")]
        )
        self.assertFalse(res.passed)
        self.assertEqual(len(res.errors), 1)
        self.assertIn("P_cr = E*I/L^3", res.errors[0])

    def test_parse_custom_division_and_invalid_symbol(self) -> None:
        lhs, rhs, _ = parse_dimensional_spec("sigma=F/A")
        check = check_dimensional_equation(lhs, rhs)
        self.assertTrue(check["passed"])
        with self.assertRaises(ValueError):
            check_dimensional_equation("E", {"unknown_var": 1})


class TestSSHChiralAndWinding(unittest.TestCase):
    def test_ssh_default_n12_passes(self) -> None:
        res = verify_ssh()
        self.assertTrue(res.passed, res.errors)
        d = res.details
        self.assertTrue(d["chiral_exact_zero"])
        self.assertTrue(d["hermitian_exact_zero"])
        self.assertEqual(d["chiral_residual"], "[[0, 0], [0, 0]]")
        self.assertAlmostEqual(d["winding_trivial"], 0.0, places=6)
        self.assertAlmostEqual(d["winding_topological"], 1.0, places=6)
        self.assertEqual(d["n_cells"], 12)
        self.assertEqual(d["matrix_dim"], 24)
        self.assertLess(d["open_chain_edge_modes_topological"][0], 1e-3)
        self.assertGreater(d["open_chain_min_abs_E_trivial"], 0.4)

    def test_negative_chiral_symmetry_breaking_caught(self) -> None:
        res = verify_ssh(chiral_delta=0.25)
        self.assertFalse(res.passed)
        self.assertFalse(res.details["chiral_exact_zero"])
        self.assertTrue(any("Chiral symmetry broken" in e for e in res.errors))

    def test_negative_gap_closed_critical_point_caught(self) -> None:
        res = verify_ssh(v_topo=1.0, w_topo=1.0)
        self.assertFalse(res.passed)
        self.assertTrue(any("gap closed" in e for e in res.errors))


class TestLindbladCPTP(unittest.TestCase):
    def test_lindblad_symbolic_and_rk4_cptp_pass(self) -> None:
        res = verify_lindblad()
        self.assertTrue(res.passed, res.errors)
        d = res.details
        self.assertEqual(d["symbolic_trace_expr"], "0")
        self.assertTrue(d["symbolic_trace_zero"])
        self.assertTrue(d["symbolic_hermiticity_zero"])
        self.assertGreaterEqual(d["min_eigenvalue"], 0.0)
        self.assertLess(d["max_trace_error"], 1e-12)
        self.assertLess(d["max_hermiticity_error"], 1e-12)
        self.assertLess(d["min_purity"], d["initial_purity"])

    def test_negative_missing_anticommutator_caught(self) -> None:
        res = verify_lindblad(include_anticommutator=False, t_end=1.0)
        self.assertFalse(res.passed)
        self.assertFalse(res.details["symbolic_trace_zero"])
        self.assertTrue(any("trace preservation failed" in e for e in res.errors))

    def test_negative_decay_rate_violates_cptp(self) -> None:
        res = verify_lindblad(gamma_1=-0.5, gamma_phi=0.0, t_end=1.0)
        self.assertFalse(res.passed)
        self.assertTrue(any("Negative Lindblad decay rate" in e for e in res.errors))


class TestMohrEuler(unittest.TestCase):
    def test_mohr_invariants_and_euler_buckling_pass(self) -> None:
        res = verify_mohr_euler()
        self.assertTrue(res.passed, res.errors)
        d = res.details
        self.assertEqual(d["mohr_first_invariant_residual"], "0")
        self.assertEqual(d["mohr_second_invariant_residual"], "0")
        self.assertEqual(d["mohr_radius_residual"], "0")
        self.assertEqual(d["mohr_rotation_i1_residual"], "0")
        self.assertEqual(d["mohr_rotation_i2_residual"], "0")
        self.assertEqual(d["mohr_char_poly_residuals"], ["0", "0"])
        self.assertEqual(d["euler_ode_residual"], "0")
        self.assertEqual(d["euler_slenderness_stress_residual"], "0")
        self.assertTrue(d["euler_boundary_conditions_ok"])

    def test_negative_wrong_buckling_prefactor_caught(self) -> None:
        res = verify_mohr_euler(buckling_prefactor=sp.pi)
        self.assertFalse(res.passed)
        self.assertNotEqual(res.details["euler_ode_residual"], "0")
        self.assertTrue(any("Euler buckling identity failed" in e for e in res.errors))

    def test_negative_wrong_mohr_det_sign_caught(self) -> None:
        res = verify_mohr_euler(tau_sign=-1)
        self.assertFalse(res.passed)
        self.assertNotEqual(res.details["mohr_second_invariant_residual"], "0")


class TestCLIAndIntegration(unittest.TestCase):
    def test_run_all_checks_passes(self) -> None:
        results = run_all_checks()
        self.assertEqual(len(results), 4)
        self.assertTrue(all(r.passed for r in results))

    def test_cli_json_and_custom_dim_exit_codes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--json", "--dim-check", "F:m=1,a=1"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["modules_passed"], 4)

        buf_fail = io.StringIO()
        with redirect_stdout(buf_fail):
            code_fail = cli_main(["--module", "dimensions", "--json", "--dim-check", "E:m=1,c=1"])
        self.assertEqual(code_fail, 1)
        fail_payload = json.loads(buf_fail.getvalue())
        self.assertFalse(fail_payload["passed"])

    def test_cli_markdown_output(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--markdown"])
        self.assertEqual(code, 0)
        md = buf.getvalue()
        self.assertIn("SymPy Physics Verifier", md)
        self.assertIn("img.shields.io/badge/SymPy_Verification-PASS-brightgreen", md)
        self.assertIn("**Modules Passed:** `4/4`", md)
        self.assertIn("PASS", md)
        self.assertIn("dimensional_analysis", md)
        self.assertIn("ssh_chiral_winding", md)
        self.assertIn("chiral_res=`[[0, 0], [0, 0]]`", md)
        self.assertIn("lindblad_cptp", md)
        self.assertIn("Tr(drho/dt)=`0`", md)
        self.assertIn("mohr_euler", md)
        self.assertIn("SI `[M, L, T]` Dimensional Checks", md)
        self.assertIn("E = m*c^2", md)

    def test_cli_markdown_dimensional_mismatch_fail(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--module", "dimensions", "--markdown", "--dim-check", "E:m=1,c=3"])
        self.assertEqual(code, 1)
        md = buf.getvalue()
        self.assertIn("SymPy Physics Verifier — `FAIL`", md)
        self.assertIn("img.shields.io/badge/SymPy_Verification-FAIL-critical", md)
        self.assertIn("**Modules Passed:** `0/1`", md)
        self.assertIn("| `dimensional_analysis` | SI [M, L, T] Dimensional Analysis | **FAIL** |", md)
        self.assertIn("E:m=1,c=3", md)
        self.assertIn("['0', '-1', '1']", md)
        self.assertIn("### Errors", md)
        self.assertIn("Dimensional mismatch", md)


if __name__ == "__main__":
    unittest.main()
