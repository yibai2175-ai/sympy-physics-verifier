"""Command-line interface for sympy-physics-verifier."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .checks import (
    VerificationResult,
    parse_dimensional_spec,
    run_all_checks,
    verify_dimensions,
    verify_lindblad,
    verify_mohr_euler,
    verify_ssh,
)

MODULE_CHOICES = ("all", "dimensions", "ssh", "lindblad", "mohr-euler")


def _format_markdown(results: Sequence[VerificationResult]) -> str:
    all_passed = all(r.passed for r in results)
    status = "PASS" if all_passed else "FAIL"
    lines = [
        f"## SymPy Physics Verifier — `{status}`",
        "",
        "| Module | Check | Status | Key Metric |",
        "| :--- | :--- | :---: | :--- |",
    ]
    for r in results:
        badge = "PASS" if r.passed else "FAIL"
        d = r.details
        if r.module == "dimensional_analysis":
            metric = f"{d['equations_passed']}/{d['equations_checked']} exact `[M, L, T]`"
        elif r.module == "ssh_chiral_winding":
            wt = d["winding_trivial"]
            wp = d["winding_topological"]
            me = d["open_chain_edge_modes_topological"][0]
            metric = f"W={wt}/{wp}, chiral_zero={d['chiral_exact_zero']}, N={d['n_cells']} min|E|={me:.2e}"
        elif r.module == "lindblad_cptp":
            metric = (
                f"Tr={d['symbolic_trace_expr']}, max|Tr-1|={d['max_trace_error']:.2e}, "
                f"min_eig={d['min_eigenvalue']:.2e}"
            )
        elif r.module == "mohr_euler":
            metric = f"dI1={d['mohr_first_invariant_residual']}, dI2={d['mohr_second_invariant_residual']}, ODE={d['euler_ode_residual']}"
        else:
            metric = ""
        lines.append(f"| `{r.module}` | {r.title} | **{badge}** | {metric} |")

    errors = [(r.module, e) for r in results for e in r.errors]
    if errors:
        lines.extend(["", "### Errors"])
        for mod, err in errors:
            lines.append(f"- `{mod}`: {err}")
    return "\n".join(lines) + "\n"


def _format_text(results: Sequence[VerificationResult]) -> str:
    lines: list[str] = []
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        lines.append(f"[{tag}] {r.title} ({r.module})")
        d = r.details
        if r.module == "dimensional_analysis":
            for c in d["checks"]:
                ctag = "OK" if c["passed"] else "ERR"
                lines.append(
                    f"  - [{ctag}] {c['equation']}  LHS={c['lhs_dimensions']}  RHS={c['rhs_dimensions']}  res={c['residual']}"
                )
        elif r.module == "ssh_chiral_winding":
            lines.append(f"  - symbolic chiral residual: {d['chiral_residual']}")
            lines.append(f"  - winding trivial: {d['winding_trivial']} | topological: {d['winding_topological']}")
            lines.append(
                f"  - open chain N={d['n_cells']} (dim {d['matrix_dim']}): trivial min|E|={d['open_chain_min_abs_E_trivial']:.6f}, "
                f"topo edge min|E|={d['open_chain_edge_modes_topological'][0]:.3e}, bulk min|E|={d['open_chain_bulk_min_abs_E_topological']:.6f}"
            )
        elif r.module == "lindblad_cptp":
            lines.append(
                f"  - symbolic Tr(drho/dt) = {d['symbolic_trace_expr']} | Hermitian preservation = {d['symbolic_hermiticity_zero']}"
            )
            lines.append(
                f"  - RK4 CPTP ({d['params']['steps']} steps, dt={d['params']['dt']}): "
                f"max|Tr-1|={d['max_trace_error']:.3e}, max_herm={d['max_hermiticity_error']:.3e}, "
                f"min_eig={d['min_eigenvalue']:.6e}, purity={d['initial_purity']:.4f}->{d['min_purity']:.4f}->{d['final_purity']:.4f}"
            )
        elif r.module == "mohr_euler":
            lines.append(
                f"  - Mohr residuals: I1={d['mohr_first_invariant_residual']}, I2={d['mohr_second_invariant_residual']}, "
                f"R={d['mohr_radius_residual']}, rot=({d['mohr_rotation_i1_residual']}, {d['mohr_rotation_i2_residual']})"
            )
            lines.append(
                f"  - Euler buckling: P_cr={d['euler_derived_P_cr']}, ODE residual={d['euler_ode_residual']}, "
                f"BC ok={d['euler_boundary_conditions_ok']}, slenderness residual={d['euler_slenderness_stress_residual']}"
            )
        for err in r.errors:
            lines.append(f"  ! ERROR: {err}")

    overall = "PASS" if all(r.passed for r in results) else "FAIL"
    passed_count = sum(1 for r in results if r.passed)
    lines.append(f"Overall: {overall} ({passed_count}/{len(results)} modules passed)")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sympy-physics-verifier",
        description="Deterministic SymPy symbolic verifier for dimensional analysis, 1D SSH, Lindblad CPTP, and Mohr/Euler identities.",
    )
    parser.add_argument(
        "--module",
        choices=MODULE_CHOICES,
        default="all",
        help="Verification module to execute (default: all).",
    )
    parser.add_argument(
        "--dim-check",
        action="append",
        default=[],
        metavar="SPEC",
        help="Custom [M, L, T] equation check, e.g. 'E:m=1,c=2' or 'omega=k^(1/2)*m^(-1/2)'. May be repeated.",
    )
    parser.add_argument(
        "--ssh-cells",
        type=int,
        default=12,
        help="Number of unit cells N in the finite open SSH chain (default: 12).",
    )
    parser.add_argument(
        "--lindblad-dt",
        type=float,
        default=0.005,
        help="RK4 step size for 2-level Lindblad CPTP positivity check (default: 0.005).",
    )
    parser.add_argument(
        "--lindblad-t-end",
        type=float,
        default=10.0,
        help="End time for 2-level Lindblad RK4 integration (default: 10.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Emit GitHub-flavored Markdown summary table.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        custom_dims = [parse_dimensional_spec(spec) for spec in args.dim_check]
    except ValueError as exc:
        if args.json:
            print(json.dumps({"passed": False, "error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.module == "all":
        results = run_all_checks(
            custom_dim_equations=custom_dims or None,
            n_cells=args.ssh_cells,
            dt=args.lindblad_dt,
            t_end=args.lindblad_t_end,
        )
    elif args.module == "dimensions":
        results = [verify_dimensions(custom_equations=custom_dims or None)]
    elif args.module == "ssh":
        results = [verify_ssh(n_cells=args.ssh_cells)]
    elif args.module == "lindblad":
        results = [verify_lindblad(dt=args.lindblad_dt, t_end=args.lindblad_t_end)]
    elif args.module == "mohr-euler":
        results = [verify_mohr_euler()]
    else:
        parser.error(f"Unknown module: {args.module}")
        return 2

    all_passed = all(r.passed for r in results)

    if args.json:
        payload = {
            "passed": all_passed,
            "modules_passed": sum(1 for r in results if r.passed),
            "modules_total": len(results),
            "results": [r.to_dict() for r in results],
        }
        print(json.dumps(payload, indent=2))
    elif args.markdown:
        print(_format_markdown(results), end="")
    else:
        print(_format_text(results), end="")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
