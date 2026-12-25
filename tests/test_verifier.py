"""Unit and negative (bug-catching) tests for sympy-physics-verifier."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

import sympy as sp

from sympy_verifier import (
    VERDICT_REFUTED,
    VERDICT_UNDECIDED,
    VERDICT_VERIFIED,
    check_dimensional_equation,
    parse_assumption_spec,
    parse_dimensional_spec,
    parse_probe_spec,
    run_all_checks,
    verify_dimensions,
    verify_lindblad,
    verify_mohr_euler,
    verify_ssh,
    verify_symbolic_residual,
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


class TestSymbolicResidual(unittest.TestCase):
    def test_verified_pythagorean_identity(self) -> None:
        res = verify_symbolic_residual("sin(x)**2 + cos(x)**2 - 1")
        self.assertEqual(res["verdict"], VERDICT_VERIFIED)
        self.assertEqual(res["simplified"], "0")
        self.assertEqual(res["method"], "symbolic_exact")
        self.assertIsNone(res["hint"])
        self.assertIsNone(res["counterexample"])

    def test_verified_sqrt_square_with_positive_assumption(self) -> None:
        res = verify_symbolic_residual("sqrt(x**2) - x", assumptions={"x": {"positive": True}})
        self.assertEqual(res["verdict"], VERDICT_VERIFIED)
        self.assertEqual(res["simplified"], "0")
        self.assertEqual(res["assumptions"], {"x": {"positive": True}})

    def test_verified_log_product_with_string_assumptions(self) -> None:
        res = verify_symbolic_residual(
            "log(x*y) - log(x) - log(y)",
            assumptions={"x": "positive", "y": "positive"},
        )
        self.assertEqual(res["verdict"], VERDICT_VERIFIED)
        self.assertEqual(res["simplified"], "0")

    def test_verified_log_exp_with_sequence_assumption(self) -> None:
        res = verify_symbolic_residual("log(exp(x)) - x", assumptions={"x": ["real"]})
        self.assertEqual(res["verdict"], VERDICT_VERIFIED)
        self.assertEqual(res["simplified"], "0")

    def test_verified_sin_pi_integer(self) -> None:
        res = verify_symbolic_residual("sin(pi*n)", assumptions={"n": {"integer": True}})
        self.assertEqual(res["verdict"], VERDICT_VERIFIED)
        self.assertEqual(res["simplified"], "0")

    def test_verified_algebraic_expansion(self) -> None:
        res = verify_symbolic_residual("(x + y)**2 - (x**2 + 2*x*y + y**2)")
        self.assertEqual(res["verdict"], VERDICT_VERIFIED)
        self.assertEqual(res["simplified"], "0")

    def test_refuted_nonzero_constant(self) -> None:
        res = verify_symbolic_residual("sin(x)**2 + cos(x)**2 - 2")
        self.assertEqual(res["verdict"], VERDICT_REFUTED)
        self.assertEqual(res["method"], "symbolic_constant")
        self.assertEqual(res["simplified"], "-1")
        self.assertIsNotNone(res["counterexample"])
        self.assertAlmostEqual(res["counterexample"]["value"], -1.0, places=9)

    def test_refuted_sqrt_square_negative_probe(self) -> None:
        res = verify_symbolic_residual("sqrt(x**2) - x", probes=[{"x": -2}])
        self.assertEqual(res["verdict"], VERDICT_REFUTED)
        self.assertEqual(res["method"], "numeric_probe")
        self.assertEqual(res["counterexample"]["point"], {"x": -2})
        self.assertAlmostEqual(res["counterexample"]["value"], 4.0, places=9)

    def test_refuted_polynomial_via_default_probes(self) -> None:
        res = verify_symbolic_residual("x**2 - 1")
        self.assertEqual(res["verdict"], VERDICT_REFUTED)
        self.assertEqual(res["method"], "numeric_probe")
        self.assertGreater(res["counterexample"]["abs_value"], 1e-6)

    def test_refuted_sqrt_square_negative_assumption(self) -> None:
        res = verify_symbolic_residual("sqrt(x**2) - x", assumptions={"x": {"negative": True}})
        self.assertEqual(res["verdict"], VERDICT_REFUTED)
        self.assertEqual(res["method"], "numeric_probe")
        self.assertGreater(res["counterexample"]["abs_value"], 0.1)

    def test_undecided_sqrt_square_no_assumptions_with_hint(self) -> None:
        res = verify_symbolic_residual("sqrt(x**2) - x")
        self.assertEqual(res["verdict"], VERDICT_UNDECIDED)
        self.assertEqual(res["method"], "domain_probe_agreement")
        self.assertIsNotNone(res["hint"])
        self.assertIn("missing assumptions", res["hint"])
        self.assertIn("positive=True", res["hint"])
        self.assertIn("probes agree", res["hint"])
        self.assertEqual(res["suggested_assumptions"], {"x": {"positive": True}})

    def test_undecided_log_product_without_positive(self) -> None:
        res = verify_symbolic_residual("log(x*y) - log(x) - log(y)")
        self.assertEqual(res["verdict"], VERDICT_UNDECIDED)
        self.assertIn("missing assumptions", res["hint"])
        self.assertIn("positive=True", res["hint"])
        self.assertIn("probes agree", res["hint"])
        self.assertIsNotNone(res["suggested_assumptions"])
        # The minimal suggested assumption must actually close the symbolic proof!
        closed = verify_symbolic_residual(
            "log(x*y) - log(x) - log(y)",
            assumptions=res["suggested_assumptions"],
        )
        self.assertEqual(closed["verdict"], VERDICT_VERIFIED)

    def test_refuted_log_product_negative_branch_cut_probe(self) -> None:
        res = verify_symbolic_residual(
            "log(x*y) - log(x) - log(y)",
            probes=[{"x": -1, "y": -2}],
        )
        self.assertEqual(res["verdict"], VERDICT_REFUTED)
        self.assertEqual(res["method"], "numeric_probe")
        self.assertGreater(res["counterexample"]["abs_value"], 6.0)

    def test_undecided_log_exp_without_real(self) -> None:
        res = verify_symbolic_residual("log(exp(x)) - x")
        self.assertEqual(res["verdict"], VERDICT_UNDECIDED)
        self.assertEqual(res["suggested_assumptions"], {"x": {"real": True}})
        self.assertIn("real=True", res["hint"])

    def test_undecided_sqrt_square_real_only_still_hints_positive(self) -> None:
        res = verify_symbolic_residual("sqrt(x**2) - x", assumptions={"x": {"real": True}})
        self.assertEqual(res["verdict"], VERDICT_UNDECIDED)
        self.assertEqual(res["suggested_assumptions"], {"x": {"positive": True}})
        self.assertIn("positive=True", res["hint"])

    def test_unsafe_and_malformed_inputs_rejected(self) -> None:
        bad_inputs = [
            "",
            "   ",
            "sin(x) + ",
            "__import__('os').system('echo nope')",
            "().__class__.__bases__[0].__subclasses__()",
            "open('/etc/passwd')",
            "x.__class__",
            "getattr(x, 'is_real')",
            "eval('1+1')",
            "exec('x=1')",
            "lambda x: x",
            "[x for x in (1, 2)]",
            "x[0]",
            "sin(x=1)",
            "unknown_fn(x)",
            "x == 1",
            "9**9**9",
            "10**5000",
        ]
        for expr in bad_inputs:
            with self.subTest(expr=expr):
                with self.assertRaises(ValueError):
                    verify_symbolic_residual(expr)

    def test_parse_assumption_and_probe_specs(self) -> None:
        self.assertEqual(parse_assumption_spec("x:positive"), ("x", {"positive": True}))
        self.assertEqual(
            parse_assumption_spec("y:real,negative=false"),
            ("y", {"real": True, "negative": False}),
        )
        self.assertEqual(parse_probe_spec("x=-2,y=3.5"), {"x": -2.0, "y": 3.5})
        for bad_assume in ("", "x", "x:", "x:madeup", "x:positive=maybe", "__x:real", "sin:real"):
            with self.subTest(bad_assume=bad_assume):
                with self.assertRaises(ValueError):
                    parse_assumption_spec(bad_assume)
        for bad_probe in ("", "x", "x=nan", "x=inf", "x=abc"):
            with self.subTest(bad_probe=bad_probe):
                with self.assertRaises(ValueError):
                    parse_probe_spec(bad_probe)


class TestResidualCLI(unittest.TestCase):
    def test_cli_residual_verified_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["residual", "sin(x)**2 + cos(x)**2 - 1", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["verdict"], VERDICT_VERIFIED)
        self.assertTrue(payload["passed"])
        self.assertTrue(payload["verified"])

    def test_cli_residual_refuted_json_exit_1(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["residual", "sin(x)**2 + cos(x)**2 - 2", "--json"])
        self.assertEqual(code, 1)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["verdict"], VERDICT_REFUTED)
        self.assertFalse(payload["passed"])
        self.assertFalse(payload["verified"])
        self.assertIsNotNone(payload["counterexample"])

    def test_cli_residual_undecided_and_strict_flag(self) -> None:
        buf_loose = io.StringIO()
        with redirect_stdout(buf_loose):
            code_loose = cli_main(["residual", "sqrt(x**2) - x", "--json"])
        self.assertEqual(code_loose, 0)
        loose_payload = json.loads(buf_loose.getvalue())
        self.assertEqual(loose_payload["verdict"], VERDICT_UNDECIDED)
        self.assertTrue(loose_payload["passed"])
        self.assertFalse(loose_payload["verified"])
        self.assertIn("positive=True", loose_payload["hint"])

        buf_strict = io.StringIO()
        with redirect_stdout(buf_strict):
            code_strict = cli_main(["--module", "residual", "--expr", "sqrt(x**2) - x", "--strict", "--json"])
        self.assertEqual(code_strict, 1)
        strict_payload = json.loads(buf_strict.getvalue())
        self.assertEqual(strict_payload["verdict"], VERDICT_UNDECIDED)
        self.assertFalse(strict_payload["passed"])
        self.assertTrue(strict_payload["strict"])

    def test_cli_residual_assume_and_probe(self) -> None:
        buf_ok = io.StringIO()
        with redirect_stdout(buf_ok):
            code_ok = cli_main(["residual", "sqrt(x**2) - x", "--assume", "x:positive", "--strict", "--json"])
        self.assertEqual(code_ok, 0)
        self.assertEqual(json.loads(buf_ok.getvalue())["verdict"], VERDICT_VERIFIED)

        buf_bad = io.StringIO()
        with redirect_stdout(buf_bad):
            code_bad = cli_main(["residual", "sqrt(x**2) - x", "--probe", "x=-2", "--json"])
        self.assertEqual(code_bad, 1)
        self.assertEqual(json.loads(buf_bad.getvalue())["verdict"], VERDICT_REFUTED)

    def test_cli_residual_markdown_and_unsafe_rejection(self) -> None:
        buf_md = io.StringIO()
        with redirect_stdout(buf_md):
            code_md = cli_main(["residual", "sqrt(x**2) - x", "--markdown"])
        self.assertEqual(code_md, 0)
        md = buf_md.getvalue()
        self.assertIn("Symbolic_Residual-UNDECIDED-yellow", md)
        self.assertIn("positive=True", md)

        buf_err = io.StringIO()
        with redirect_stdout(buf_err):
            code_err = cli_main(["residual", "__import__('os').system('id')", "--json"])
        self.assertEqual(code_err, 2)
        err_payload = json.loads(buf_err.getvalue())
        self.assertEqual(err_payload["verdict"], "ERROR")
        self.assertFalse(err_payload["passed"])

        buf_stderr = io.StringIO()
        with redirect_stderr(buf_stderr):
            code_missing = cli_main(["--module", "residual"])
        self.assertEqual(code_missing, 2)
        self.assertIn("Missing residual expression", buf_stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
