"""Four deterministic SymPy symbolic verification modules for physics & engineering.

Modules:
  1. SI [M, L, T] dimensional analysis (built-in identities + custom RHS exponent checker)
  2. 1D SSH chiral symmetry, Zak-phase topological winding, and N=12 open-chain zero-mode gap
  3. 2-level Lindblad master equation trace/hermiticity symbolic proof + RK4 CPTP positivity check
  4. Mohr's Circle principal stress invariants & Euler critical buckling load symbolic identity
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import sympy as sp

DimTriple = tuple[sp.Rational, sp.Rational, sp.Rational]


def _rat(value: int | float | str | sp.Rational) -> sp.Rational:
    return sp.Rational(value)


def _dim(m: int | str, l: int | str, t: int | str) -> DimTriple:
    return (_rat(m), _rat(l), _rat(t))


# Exact SI base dimension triples: (Mass M, Length L, Time T)
SI_DIMENSIONS: dict[str, DimTriple] = {
    "1": _dim(0, 0, 0),
    "pi": _dim(0, 0, 0),
    "E": _dim(1, 2, -2),        # Energy [J = kg m^2 s^-2]
    "m": _dim(1, 0, 0),         # Mass [kg]
    "c": _dim(0, 1, -1),        # Speed of light [m s^-1]
    "v": _dim(0, 1, -1),        # Velocity [m s^-1]
    "a": _dim(0, 1, -2),        # Acceleration [m s^-2]
    "F": _dim(1, 1, -2),        # Force [N = kg m s^-2]
    "P_cr": _dim(1, 1, -2),     # Euler critical buckling load [N]
    "P": _dim(1, 1, -2),        # Axial load [N]
    "E_mod": _dim(1, -1, -2),   # Young's modulus [Pa = kg m^-1 s^-2]
    "sigma": _dim(1, -1, -2),   # Stress [Pa = kg m^-1 s^-2]
    "I": _dim(0, 4, 0),         # Area moment of inertia [m^4]
    "A": _dim(0, 2, 0),         # Area [m^2]
    "L": _dim(0, 1, 0),         # Length [m]
    "x": _dim(0, 1, 0),         # Position [m]
    "t": _dim(0, 0, 1),         # Time [s]
    "omega": _dim(0, 0, -1),    # Angular frequency [rad s^-1]
    "k": _dim(1, 0, -2),        # Spring constant [N m^-1 = kg s^-2]
    "L_hbar": _dim(1, 2, -1),   # Action / reduced Planck constant hbar [J s]
    "p": _dim(1, 1, -1),        # Linear momentum [kg m s^-1]
}

# Built-in canonical equations in [M, L, T].
# Note: in Euler buckling P_cr = pi^2 * E * I / L^2, Young's modulus is keyed as "E_mod"
# to distinguish it cleanly from energy "E" in the global basis table.
DEFAULT_DIM_EQUATIONS: list[tuple[str, str, dict[str, sp.Rational]]] = [
    ("E = m*c^2", "E", {"m": _rat(1), "c": _rat(2)}),
    (
        "P_cr = pi^2*E*I/L^2",
        "P_cr",
        {"pi": _rat(2), "E_mod": _rat(1), "I": _rat(1), "L": _rat(-2)},
    ),
    ("omega = sqrt(k/m)", "omega", {"k": sp.Rational(1, 2), "m": sp.Rational(-1, 2)}),
    ("L_hbar = E*t", "L_hbar", {"E": _rat(1), "t": _rat(1)}),
]


@dataclass
class VerificationResult:
    """Structured result emitted by each symbolic verification module."""

    module: str
    title: str
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "title": self.title,
            "passed": self.passed,
            "details": self.details,
            "errors": self.errors,
        }


def format_dimensions(dims: DimTriple, *, latex: bool = False) -> str:
    """Format an exact (M, L, T) exponent triple as plain text or LaTeX."""
    labels = ("M", "L", "T")
    parts: list[str] = []
    for label, exp in zip(labels, dims):
        if latex:
            parts.append(f"{label}^{{{exp}}}")
        else:
            parts.append(f"{label}^{exp}")
    return "[" + " ".join(parts) + "]"


def _resolve_dimension(
    symbol: str | Sequence[int | str | sp.Rational],
    table: Mapping[str, DimTriple],
) -> DimTriple:
    if isinstance(symbol, str):
        if symbol not in table:
            known = ", ".join(sorted(table))
            raise ValueError(f"Unknown SI symbol '{symbol}'. Known symbols: {known}")
        return table[symbol]
    if len(symbol) != 3:
        raise ValueError(f"Dimension triple must have 3 entries (M, L, T), got {len(symbol)}")
    return (_rat(symbol[0]), _rat(symbol[1]), _rat(symbol[2]))


def check_dimensional_equation(
    lhs: str | Sequence[int | str | sp.Rational],
    rhs_exponents: Mapping[str, int | float | str | sp.Rational],
    *,
    name: str | None = None,
    extra_dimensions: Mapping[str, DimTriple] | None = None,
) -> dict[str, Any]:
    """Verify exact [M, L, T] exponent balance between LHS and a product of RHS powers."""
    table: dict[str, DimTriple] = dict(SI_DIMENSIONS)
    if extra_dimensions:
        for sym, triple in extra_dimensions.items():
            table[sym] = (_rat(triple[0]), _rat(triple[1]), _rat(triple[2]))

    lhs_dim = _resolve_dimension(lhs, table)
    rhs_m = sp.Rational(0)
    rhs_l = sp.Rational(0)
    rhs_t = sp.Rational(0)
    for sym, exp_raw in rhs_exponents.items():
        if sym not in table:
            known = ", ".join(sorted(table))
            raise ValueError(f"Unknown RHS symbol '{sym}'. Known symbols: {known}")
        exp = _rat(exp_raw)
        dm, dl, dt = table[sym]
        rhs_m += exp * dm
        rhs_l += exp * dl
        rhs_t += exp * dt

    rhs_dim: DimTriple = (sp.simplify(rhs_m), sp.simplify(rhs_l), sp.simplify(rhs_t))
    residual: DimTriple = (
        lhs_dim[0] - rhs_dim[0],
        lhs_dim[1] - rhs_dim[1],
        lhs_dim[2] - rhs_dim[2],
    )
    passed = residual == (0, 0, 0)
    eq_label = name or (
        f"{lhs} = " + " * ".join(f"{s}^{exp}" for s, exp in rhs_exponents.items())
    )
    return {
        "equation": eq_label,
        "lhs_dimensions": format_dimensions(lhs_dim),
        "rhs_dimensions": format_dimensions(rhs_dim),
        "lhs_latex": format_dimensions(lhs_dim, latex=True),
        "rhs_latex": format_dimensions(rhs_dim, latex=True),
        "residual": [str(r) for r in residual],
        "passed": passed,
    }


def parse_dimensional_spec(spec: str) -> tuple[str, dict[str, sp.Rational], str]:
    """Parse a CLI custom dimensional equation spec.

    Supported formats:
      - ``"E:m=1,c=2"`` (explicit symbol=exponent pairs)
      - ``"omega:k=1/2,m=-1/2"`` (exact rational exponents)
      - ``"E=m^1*c^2"`` (compact product syntax with optional ``/`` denominator)
    """
    raw = spec.strip()
    if not raw:
        raise ValueError("Dimensional spec cannot be empty.")

    if ":" in raw:
        lhs_part, rhs_part = raw.split(":", 1)
        lhs = lhs_part.strip()
        if not lhs:
            raise ValueError(f"Missing LHS symbol in spec '{spec}'.")
        exponents: dict[str, sp.Rational] = {}
        for item in rhs_part.split(","):
            token = item.strip()
            if not token:
                continue
            if "=" not in token:
                raise ValueError(f"Expected 'symbol=exponent' in '{token}' (spec '{spec}').")
            sym, exp_str = token.split("=", 1)
            sym = sym.strip()
            exp = _rat(exp_str.strip())
            exponents[sym] = exponents.get(sym, _rat(0)) + exp
        if not exponents:
            raise ValueError(f"No RHS factors provided in spec '{spec}'.")
        return lhs, exponents, raw

    if "=" in raw:
        lhs_part, rhs_part = raw.split("=", 1)
        lhs = lhs_part.strip()
        if not lhs:
            raise ValueError(f"Missing LHS symbol in spec '{spec}'.")
        exponents = {}
        # Split into top-level numerator/denominator tokens delimited by * or / outside parentheses
        rhs_compact = rhs_part.replace(" ", "")
        tokens: list[str] = []
        buf: list[str] = []
        depth = 0
        for ch in rhs_compact:
            if ch == "(":
                depth += 1
                buf.append(ch)
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    raise ValueError(f"Unbalanced parentheses in spec '{spec}'.")
                buf.append(ch)
            elif ch in "*/" and depth == 0:
                if buf:
                    tokens.append("".join(buf))
                    buf = []
                tokens.append(ch)
            else:
                buf.append(ch)
        if depth != 0:
            raise ValueError(f"Unbalanced parentheses in spec '{spec}'.")
        if buf:
            tokens.append("".join(buf))
        sign = 1
        for tok in tokens:
            if not tok:
                continue
            if tok == "*":
                sign = 1
                continue
            if tok == "/":
                sign = -1
                continue
            if "^" in tok:
                sym, exp_str = tok.split("^", 1)
                exp_str = exp_str.strip("()")
                exp = _rat(exp_str) * sign
            else:
                sym = tok
                exp = _rat(sign)
            exponents[sym] = exponents.get(sym, _rat(0)) + exp
        if not exponents:
            raise ValueError(f"No RHS factors provided in spec '{spec}'.")
        return lhs, exponents, raw

    raise ValueError(
        f"Invalid dimensional spec '{spec}'. Use 'LHS:sym=exp,...' or 'LHS=sym^exp*sym^exp'."
    )


def verify_dimensions(
    custom_equations: Sequence[tuple[str, Mapping[str, int | float | str | sp.Rational], str | None]]
    | None = None,
    *,
    include_defaults: bool = True,
    extra_dimensions: Mapping[str, DimTriple] | None = None,
) -> VerificationResult:
    """Verify built-in and optional custom [M, L, T] SI dimensional identities."""
    checks: list[dict[str, Any]] = []
    errors: list[str] = []

    if include_defaults:
        for label, lhs, rhs in DEFAULT_DIM_EQUATIONS:
            res = check_dimensional_equation(lhs, rhs, name=label, extra_dimensions=extra_dimensions)
            checks.append(res)
            if not res["passed"]:
                errors.append(
                    f"Dimensional mismatch in '{label}': LHS {res['lhs_dimensions']} != RHS {res['rhs_dimensions']}"
                )

    if custom_equations:
        for lhs, rhs, label in custom_equations:
            res = check_dimensional_equation(lhs, rhs, name=label, extra_dimensions=extra_dimensions)
            checks.append(res)
            if not res["passed"]:
                errors.append(
                    f"Dimensional mismatch in '{res['equation']}': LHS {res['lhs_dimensions']} != RHS {res['rhs_dimensions']}"
                )

    return VerificationResult(
        module="dimensional_analysis",
        title="SI [M, L, T] Dimensional Analysis",
        passed=len(errors) == 0,
        details={
            "equations_checked": len(checks),
            "equations_passed": sum(1 for c in checks if c["passed"]),
            "checks": checks,
        },
        errors=errors,
    )


def _jacobi_symmetric_eigenvalues(matrix: list[list[float]], *, max_sweeps: int = 100, tol: float = 1e-14) -> list[float]:
    """Pure-Python deterministic Jacobi eigensolver for small real symmetric matrices."""
    n = len(matrix)
    a = [[float(matrix[i][j]) for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        # Find largest off-diagonal element
        max_val = 0.0
        p = 0
        q = 1
        for i in range(n):
            row = a[i]
            for j in range(i + 1, n):
                val = abs(row[j])
                if val > max_val:
                    max_val = val
                    p = i
                    q = j
        if max_val < tol:
            break

        app = a[p][p]
        aqq = a[q][q]
        apq = a[p][q]
        if abs(apq) < 1e-30:
            continue

        tau = (aqq - app) / (2.0 * apq)
        if tau >= 0.0:
            t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
        else:
            t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c

        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = 0.0
        a[q][p] = 0.0

        for r in range(n):
            if r != p and r != q:
                arp = a[r][p]
                arq = a[r][q]
                a[r][p] = c * arp - s * arq
                a[p][r] = a[r][p]
                a[r][q] = s * arp + c * arq
                a[q][r] = a[r][q]

    return sorted(a[i][i] for i in range(n))


def _ssh_winding_number(v: float, w: float, *, n_k: int = 512) -> tuple[float, float]:
    """Compute SSH winding number W via periodic trapezoidal quadrature of h'(k)/h(k).

    Returns (winding_number, min_bulk_gap).
    """
    dk = (2.0 * math.pi) / n_k
    total = 0.0 + 0.0j
    min_gap = float("inf")
    for idx in range(n_k):
        k = -math.pi + idx * dk
        ek = cmath.exp(1j * k)
        hk = v + w * ek
        mag = abs(hk)
        if mag < min_gap:
            min_gap = mag
        if mag < 1e-12:
            return (float("nan"), 0.0)
        dhk = 1j * w * ek
        total += (dhk / hk) * dk
    winding = (total / (2j * math.pi)).real
    return (winding, min_gap)


def _ssh_open_chain_matrix(n_cells: int, v: float, w: float, delta: float = 0.0) -> list[list[float]]:
    """Build finite 2N x 2N open-boundary 1D SSH Hamiltonian matrix."""
    size = 2 * n_cells
    h = [[0.0 for _ in range(size)] for _ in range(size)]
    for cell in range(n_cells):
        a = 2 * cell
        b = 2 * cell + 1
        h[a][a] = delta
        h[b][b] = -delta
        h[a][b] = v
        h[b][a] = v
        if cell + 1 < n_cells:
            next_a = 2 * (cell + 1)
            h[b][next_a] = w
            h[next_a][b] = w
    return h


def verify_ssh(
    *,
    v_triv: float = 1.0,
    w_triv: float = 0.5,
    v_topo: float = 0.5,
    w_topo: float = 1.0,
    n_cells: int = 12,
    chiral_delta: float = 0.0,
    n_k: int = 512,
    edge_tol: float = 1e-3,
    winding_tol: float = 1e-6,
) -> VerificationResult:
    """Verify 1D SSH chiral symmetry, topological winding W=0 vs W=1, and N=12 open-chain modes."""
    errors: list[str] = []

    v_sym, w_sym, k_sym = sp.symbols("v w k", real=True)
    delta_sym = sp.Rational(0) if chiral_delta == 0.0 else sp.Float(chiral_delta)
    sigma_z = sp.Matrix([[1, 0], [0, -1]])
    h_k = sp.Matrix(
        [
            [delta_sym, v_sym + w_sym * sp.exp(-sp.I * k_sym)],
            [v_sym + w_sym * sp.exp(sp.I * k_sym), -delta_sym],
        ]
    )

    chiral_residual_mat = (sigma_z * h_k * sigma_z + h_k).applyfunc(
        lambda expr: sp.simplify(sp.expand(expr))
    )
    chiral_ok = all(entry == 0 for entry in chiral_residual_mat)
    if not chiral_ok:
        errors.append(
            f"Chiral symmetry broken: sigma_z H(k) sigma_z + H(k) = {chiral_residual_mat.tolist()}"
        )

    hermitian_residual_mat = (h_k.H - h_k).applyfunc(lambda expr: sp.simplify(sp.expand(expr)))
    hermitian_ok = all(entry == 0 for entry in hermitian_residual_mat)
    if not hermitian_ok:
        errors.append(f"Bloch Hamiltonian is not Hermitian: residual {hermitian_residual_mat.tolist()}")

    w_triv_val, gap_triv = _ssh_winding_number(v_triv, w_triv, n_k=n_k)
    w_topo_val, gap_topo = _ssh_winding_number(v_topo, w_topo, n_k=n_k)

    if math.isnan(w_triv_val) or gap_triv < 1e-9:
        errors.append(f"Trivial phase gap closed at (v={v_triv}, w={w_triv}); winding undefined.")
    elif abs(w_triv_val - 0.0) > winding_tol:
        errors.append(f"Expected trivial winding W=0, got W={w_triv_val:.6f}.")

    if math.isnan(w_topo_val) or gap_topo < 1e-9:
        errors.append(f"Topological phase gap closed at (v={v_topo}, w={w_topo}); winding undefined.")
    elif abs(w_topo_val - 1.0) > winding_tol:
        errors.append(f"Expected topological winding W=1, got W={w_topo_val:.6f}.")

    # Finite open chain spectra (default N=12 => 24x24 Hamiltonian)
    h_open_triv = _ssh_open_chain_matrix(n_cells, v_triv, w_triv, delta=chiral_delta)
    h_open_topo = _ssh_open_chain_matrix(n_cells, v_topo, w_topo, delta=chiral_delta)

    # Check discrete chiral anticommutator max|sigma_z H_open + H_open sigma_z|
    max_open_chiral_res = 0.0
    for i in range(2 * n_cells):
        si = 1.0 if i % 2 == 0 else -1.0
        for j in range(2 * n_cells):
            sj = 1.0 if j % 2 == 0 else -1.0
            res = abs(si * h_open_topo[i][j] * sj + h_open_topo[i][j])
            if res > max_open_chiral_res:
                max_open_chiral_res = res

    evals_triv = _jacobi_symmetric_eigenvalues(h_open_triv)
    evals_topo = _jacobi_symmetric_eigenvalues(h_open_topo)

    abs_triv = sorted(abs(e) for e in evals_triv)
    abs_topo = sorted(abs(e) for e in evals_topo)

    min_abs_triv = abs_triv[0]
    edge_pair_topo = abs_topo[:2]
    min_edge_topo = edge_pair_topo[0]
    bulk_min_topo = abs_topo[2] if len(abs_topo) > 2 else float("nan")
    edge_gap_ratio = (bulk_min_topo / min_edge_topo) if min_edge_topo > 0 else float("inf")

    if min_edge_topo >= edge_tol:
        errors.append(
            f"Topological open chain (N={n_cells}) lacks zero-mode: min|E|={min_edge_topo:.3e} >= {edge_tol:.1e}."
        )
    if min_abs_triv <= edge_tol * 10:
        errors.append(
            f"Trivial open chain (N={n_cells}) unexpectedly shows near-zero mode: min|E|={min_abs_triv:.3e}."
        )

    return VerificationResult(
        module="ssh_chiral_winding",
        title="1D SSH Chiral Symmetry & Topological Winding",
        passed=len(errors) == 0,
        details={
            "chiral_residual": str(chiral_residual_mat.tolist()),
            "chiral_exact_zero": chiral_ok,
            "hermitian_exact_zero": hermitian_ok,
            "chiral_delta": chiral_delta,
            "n_cells": n_cells,
            "matrix_dim": 2 * n_cells,
            "n_k": n_k,
            "trivial_params": {"v": v_triv, "w": w_triv},
            "topological_params": {"v": v_topo, "w": w_topo},
            "winding_trivial": None if math.isnan(w_triv_val) else round(w_triv_val, 8),
            "winding_topological": None if math.isnan(w_topo_val) else round(w_topo_val, 8),
            "bulk_gap_trivial": round(2.0 * gap_triv, 8),
            "bulk_gap_topological": round(2.0 * gap_topo, 8),
            "open_chain_min_abs_E_trivial": min_abs_triv,
            "open_chain_edge_modes_topological": edge_pair_topo,
            "open_chain_bulk_min_abs_E_topological": bulk_min_topo,
            "edge_to_bulk_ratio": edge_gap_ratio,
            "open_chain_chiral_max_residual": max_open_chiral_res,
        },
        errors=errors,
    )


def _mat2_mul(
    a: tuple[tuple[complex, complex], tuple[complex, complex]],
    b: tuple[tuple[complex, complex], tuple[complex, complex]],
) -> tuple[tuple[complex, complex], tuple[complex, complex]]:
    return (
        (
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ),
        (
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ),
    )


def _mat2_dag(
    a: tuple[tuple[complex, complex], tuple[complex, complex]],
) -> tuple[tuple[complex, complex], tuple[complex, complex]]:
    return ((a[0][0].conjugate(), a[1][0].conjugate()), (a[0][1].conjugate(), a[1][1].conjugate()))


def _mat2_add(
    a: tuple[tuple[complex, complex], tuple[complex, complex]],
    b: tuple[tuple[complex, complex], tuple[complex, complex]],
    scale_b: float = 1.0,
) -> tuple[tuple[complex, complex], tuple[complex, complex]]:
    return (
        (a[0][0] + scale_b * b[0][0], a[0][1] + scale_b * b[0][1]),
        (a[1][0] + scale_b * b[1][0], a[1][1] + scale_b * b[1][1]),
    )


def _mat2_eig_hermitian(
    rho: tuple[tuple[complex, complex], tuple[complex, complex]],
) -> tuple[float, float]:
    r00 = rho[0][0].real
    r11 = rho[1][1].real
    r01 = rho[0][1]
    half_tr = 0.5 * (r00 + r11)
    half_diff = 0.5 * (r00 - r11)
    rad = math.sqrt(half_diff * half_diff + (r01.real * r01.real + r01.imag * r01.imag))
    return (half_tr - rad, half_tr + rad)


def verify_lindblad(
    *,
    omega: float = 4.5,
    gamma_1: float = 0.26,
    gamma_phi: float = 0.14,
    t_end: float = 10.0,
    dt: float = 0.005,
    trace_tol: float = 1e-12,
    herm_tol: float = 1e-12,
    eig_tol: float = 0.0,
    include_anticommutator: bool = True,
) -> VerificationResult:
    """Symbolically prove Tr(drho/dt)=0 & Hermiticity, then run RK4 CPTP positivity check."""
    errors: list[str] = []

    om_s, g1_s, gp_s = sp.symbols("omega gamma_1 gamma_phi", nonnegative=True, real=True)
    rho00, rho11 = sp.symbols("rho_00 rho_11", real=True)
    x_s, y_s = sp.symbols("x y", real=True)
    rho01 = x_s + sp.I * y_s
    rho10 = x_s - sp.I * y_s
    rho_s = sp.Matrix([[rho00, rho01], [rho10, rho11]])

    h_s = (om_s / 2) * sp.Matrix([[1, 0], [0, -1]])
    # |0> = ground [1,0]^T, |1> = excited [0,1]^T => sigma_- = |0><1|
    l1_s = sp.sqrt(g1_s) * sp.Matrix([[0, 1], [0, 0]])
    lp_s = sp.sqrt(gp_s / 2) * sp.Matrix([[1, 0], [0, -1]])

    anti_coeff = sp.Rational(1, 2) if include_anticommutator else sp.Integer(0)
    drho_s = -sp.I * (h_s * rho_s - rho_s * h_s)
    for l_op in (l1_s, lp_s):
        ldag_l = l_op.H * l_op
        drho_s += l_op * rho_s * l_op.H - anti_coeff * (ldag_l * rho_s + rho_s * ldag_l)

    trace_expr = sp.simplify(sp.expand(sp.trace(drho_s)))
    trace_ok = trace_expr == 0
    if not trace_ok:
        errors.append(f"Symbolic trace preservation failed: Tr(drho/dt) = {trace_expr}")

    herm_res_mat = (drho_s.H - drho_s).applyfunc(lambda e: sp.simplify(sp.expand(e)))
    herm_ok = all(entry == 0 for entry in herm_res_mat)
    if not herm_ok:
        errors.append(f"Symbolic Hermiticity preservation failed: {herm_res_mat.tolist()}")

    if gamma_1 < 0.0 or gamma_phi < 0.0:
        errors.append(
            f"Negative Lindblad decay rate violates GKSL complete positivity: gamma_1={gamma_1}, gamma_phi={gamma_phi}"
        )

    # Numerical RK4 integration starting in pure coherent superposition |+>
    # 0.5 is exact in IEEE-754 binary floating point => lambda_min(0) == 0.0 exactly.
    rho: tuple[tuple[complex, complex], tuple[complex, complex]] = (
        (0.5 + 0.0j, 0.5 + 0.0j),
        (0.5 + 0.0j, 0.5 + 0.0j),
    )
    h_num = ((0.5 * omega + 0.0j, 0.0j), (0.0j, -0.5 * omega + 0.0j))
    s1 = math.sqrt(abs(gamma_1))
    s1_sign = -1.0 if gamma_1 < 0.0 else 1.0
    sp_phi = math.sqrt(abs(gamma_phi) / 2.0)
    sp_sign = -1.0 if gamma_phi < 0.0 else 1.0
    l1_num = ((0.0j, complex(s1, 0.0)), (0.0j, 0.0j))
    l1_dag = _mat2_dag(l1_num)
    l1_dag_l1 = _mat2_mul(l1_dag, l1_num)
    lp_num = ((complex(sp_phi, 0.0), 0.0j), (0.0j, complex(-sp_phi, 0.0)))
    lp_dag = _mat2_dag(lp_num)
    lp_dag_lp = _mat2_mul(lp_dag, lp_num)
    anti_f = 0.5 if include_anticommutator else 0.0

    def rhs(state: tuple[tuple[complex, complex], tuple[complex, complex]]) -> tuple[tuple[complex, complex], tuple[complex, complex]]:
        comm = _mat2_add(_mat2_mul(h_num, state), _mat2_mul(state, h_num), -1.0)
        out = (
            (-1j * comm[0][0], -1j * comm[0][1]),
            (-1j * comm[1][0], -1j * comm[1][1]),
        )
        for l_op, l_dag, ld_l, sign in (
            (l1_num, l1_dag, l1_dag_l1, s1_sign),
            (lp_num, lp_dag, lp_dag_lp, sp_sign),
        ):
            jump = _mat2_mul(_mat2_mul(l_op, state), l_dag)
            anti = _mat2_add(_mat2_mul(ld_l, state), _mat2_mul(state, ld_l), 1.0)
            diss = _mat2_add(jump, anti, -anti_f)
            out = _mat2_add(out, diss, sign)
        return out

    def record_stats(
        state: tuple[tuple[complex, complex], tuple[complex, complex]],
    ) -> tuple[float, float, float, float]:
        tr_err = abs((state[0][0] + state[1][1]) - 1.0)
        h_err = max(
            abs(state[0][0].imag),
            abs(state[1][1].imag),
            abs(state[0][1] - state[1][0].conjugate()),
        )
        lmin, _ = _mat2_eig_hermitian(state)
        r2 = _mat2_mul(state, state)
        purity = (r2[0][0] + r2[1][1]).real
        return tr_err, h_err, lmin, purity

    n_steps = max(1, int(round(t_end / dt)))
    tr_err0, h_err0, lmin0, purity0 = record_stats(rho)
    max_tr_err = tr_err0
    max_h_err = h_err0
    min_eig = lmin0
    min_purity = purity0
    overflow = False

    for _ in range(n_steps):
        k1 = rhs(rho)
        k2 = rhs(_mat2_add(rho, k1, 0.5 * dt))
        k3 = rhs(_mat2_add(rho, k2, 0.5 * dt))
        k4 = rhs(_mat2_add(rho, k3, dt))
        rho = (
            (
                rho[0][0] + (dt / 6.0) * (k1[0][0] + 2.0 * k2[0][0] + 2.0 * k3[0][0] + k4[0][0]),
                rho[0][1] + (dt / 6.0) * (k1[0][1] + 2.0 * k2[0][1] + 2.0 * k3[0][1] + k4[0][1]),
            ),
            (
                rho[1][0] + (dt / 6.0) * (k1[1][0] + 2.0 * k2[1][0] + 2.0 * k3[1][0] + k4[1][0]),
                rho[1][1] + (dt / 6.0) * (k1[1][1] + 2.0 * k2[1][1] + 2.0 * k3[1][1] + k4[1][1]),
            ),
        )
        if not all(
            math.isfinite(z.real) and math.isfinite(z.imag)
            for row in rho
            for z in row
        ):
            overflow = True
            break
        tr_err, h_err, lmin, purity = record_stats(rho)
        if tr_err > max_tr_err:
            max_tr_err = tr_err
        if h_err > max_h_err:
            max_h_err = h_err
        if lmin < min_eig:
            min_eig = lmin
        if purity < min_purity:
            min_purity = purity

    final_purity = record_stats(rho)[3] if not overflow else float("nan")

    if overflow:
        errors.append("Numerical RK4 integration overflowed / produced non-finite density matrix.")
    else:
        if max_tr_err >= trace_tol:
            errors.append(
                f"RK4 trace drift exceeded tolerance: max|Tr(rho)-1|={max_tr_err:.3e} >= {trace_tol:.1e}"
            )
        if max_h_err >= herm_tol:
            errors.append(
                f"RK4 Hermiticity drift exceeded tolerance: max_err={max_h_err:.3e} >= {herm_tol:.1e}"
            )
        if min_eig < eig_tol:
            errors.append(
                f"CPTP positivity violated: min(lambda_min)={min_eig:.3e} < {eig_tol:.1e}"
            )

    return VerificationResult(
        module="lindblad_cptp",
        title="2-Level Lindblad Master Equation (Trace & CPTP Positivity)",
        passed=len(errors) == 0,
        details={
            "symbolic_trace_expr": str(trace_expr),
            "symbolic_trace_zero": trace_ok,
            "symbolic_hermiticity_zero": herm_ok,
            "include_anticommutator": include_anticommutator,
            "params": {
                "omega": omega,
                "gamma_1": gamma_1,
                "gamma_phi": gamma_phi,
                "t_end": t_end,
                "dt": dt,
                "steps": n_steps,
            },
            "max_trace_error": max_tr_err,
            "max_hermiticity_error": max_h_err,
            "min_eigenvalue": min_eig,
            "initial_purity": purity0,
            "min_purity": min_purity,
            "final_purity": final_purity,
            "final_rho00": None if overflow else rho[0][0].real,
            "final_rho11": None if overflow else rho[1][1].real,
        },
        errors=errors,
    )


def verify_mohr_euler(
    *,
    buckling_prefactor: sp.Expr | int | float = sp.pi**2,
    tau_sign: int = 1,
) -> VerificationResult:
    """Verify Mohr's Circle principal stress invariants & Euler critical buckling identity."""
    errors: list[str] = []

    sx, sy, txy, theta = sp.symbols("sigma_x sigma_y tau_xy theta", real=True)
    # Optional tau_sign != 1 enables negative-test verification of wrong shear sign
    txy_eff = txy * tau_sign

    s_avg = (sx + sy) / 2
    radius = sp.sqrt(((sx - sy) / 2) ** 2 + txy_eff**2)
    s1 = s_avg + radius
    s2 = s_avg - radius

    i1_residual = sp.simplify(sp.expand((s1 + s2) - (sx + sy)))
    i1_ok = i1_residual == 0
    if not i1_ok:
        errors.append(f"Mohr first invariant violated: (sigma1+sigma2)-(sigmax+sigmay) = {i1_residual}")

    det_target = (sx * sy - txy**2) if tau_sign == 1 else (sx * sy + txy**2)
    i2_residual = sp.simplify(sp.expand((s1 * s2) - det_target))
    i2_ok = i2_residual == 0
    if not i2_ok:
        errors.append(f"Mohr second invariant violated: (sigma1*sigma2)-(sigmax*sigmay-tauxy^2) = {i2_residual}")

    radius_residual = sp.simplify(
        sp.expand(((s1 - s2) / 2) ** 2 - (((sx - sy) / 2) ** 2 + txy**2))
    )
    radius_ok = radius_residual == 0
    if not radius_ok:
        errors.append(f"Mohr radius identity violated: residual = {radius_residual}")

    # Arbitrary rotation invariance proof via 2D stress transformation
    sx_p = s_avg + ((sx - sy) / 2) * sp.cos(2 * theta) + txy_eff * sp.sin(2 * theta)
    sy_p = s_avg - ((sx - sy) / 2) * sp.cos(2 * theta) - txy_eff * sp.sin(2 * theta)
    txy_p = -((sx - sy) / 2) * sp.sin(2 * theta) + txy_eff * sp.cos(2 * theta)

    rot_i1_res = sp.simplify(sp.trigsimp(sp.expand((sx_p + sy_p) - (sx + sy))))
    rot_i2_res = sp.simplify(sp.trigsimp(sp.expand((sx_p * sy_p - txy_p**2) - (sx * sy - txy**2))))
    rot_ok = rot_i1_res == 0 and rot_i2_res == 0
    if not rot_ok:
        errors.append(
            f"Mohr rotation invariance violated: dI1={rot_i1_res}, dI2={rot_i2_res}"
        )

    # Characteristic polynomial check: det(sigma - lambda I) = 0
    lam = sp.symbols("lambda", real=True)
    stress_mat = sp.Matrix([[sx, txy_eff], [txy_eff, sy]])
    char_poly = sp.expand(stress_mat.det() - lam * stress_mat.trace() + lam**2)
    char_s1 = sp.simplify(sp.expand(char_poly.subs(lam, s1)))
    char_s2 = sp.simplify(sp.expand(char_poly.subs(lam, s2)))
    char_ok = char_s1 == 0 and char_s2 == 0
    if not char_ok:
        errors.append(f"Principal stresses do not satisfy characteristic equation: s1->{char_s1}, s2->{char_s2}")

    # Euler critical buckling load: E*I*w''(x) + P*w(x) = 0, w(0)=w(L)=0
    x_s, L_s, E_s, I_s, A_s = sp.symbols("x L E I A", positive=True, real=True)
    prefactor = sp.sympify(buckling_prefactor)
    p_cr_candidate = prefactor * E_s * I_s / L_s**2

    # Symbolic derivation via dsolve for the lowest nontrivial mode
    k_buck = sp.symbols("k_b", positive=True, real=True)
    w_fn = sp.Function("w")
    ode_gen = sp.Eq(sp.diff(w_fn(x_s), x_s, 2) + k_buck**2 * w_fn(x_s), 0)
    sol_gen = sp.dsolve(ode_gen, w_fn(x_s))
    c1_s, c2_s = sp.symbols("C1 C2")
    w_expr = sol_gen.rhs
    c2_sol = sp.solve(w_expr.subs(x_s, 0), c2_s)[0]
    w_bc0 = w_expr.subs(c2_s, c2_sol)
    # Lowest positive root of sin(k_b * L) = 0 is k_b * L = pi
    p_cr_derived = sp.solve(sp.Eq(sp.sqrt(sp.Symbol("P_cr", positive=True) / (E_s * I_s)) * L_s, sp.pi), sp.Symbol("P_cr", positive=True))[0]

    # Substitute candidate P_cr with first buckling mode w_1(x) = sin(pi*x/L)
    w1 = sp.sin(sp.pi * x_s / L_s)
    ode_residual = sp.simplify(E_s * I_s * sp.diff(w1, x_s, 2) + p_cr_candidate * w1)
    ode_ok = ode_residual == 0
    bc_ok = sp.simplify(w1.subs(x_s, 0)) == 0 and sp.simplify(w1.subs(x_s, L_s)) == 0
    match_ok = sp.simplify(p_cr_candidate - p_cr_derived) == 0

    r_gyr = sp.sqrt(I_s / A_s)
    slenderness = L_s / r_gyr
    sigma_cr_res = sp.simplify((p_cr_candidate / A_s) - (sp.pi**2 * E_s / slenderness**2))
    sigma_cr_ok = sigma_cr_res == 0

    if not (ode_ok and bc_ok and match_ok and sigma_cr_ok):
        errors.append(
            f"Euler buckling identity failed: ode_res={ode_residual}, match_res={sp.simplify(p_cr_candidate - p_cr_derived)}, sigma_cr_res={sigma_cr_res}"
        )

    return VerificationResult(
        module="mohr_euler",
        title="Mohr's Circle Invariants & Euler Critical Buckling",
        passed=len(errors) == 0,
        details={
            "mohr_first_invariant_residual": str(i1_residual),
            "mohr_second_invariant_residual": str(i2_residual),
            "mohr_radius_residual": str(radius_residual),
            "mohr_rotation_i1_residual": str(rot_i1_res),
            "mohr_rotation_i2_residual": str(rot_i2_res),
            "mohr_char_poly_residuals": [str(char_s1), str(char_s2)],
            "euler_general_solution": str(w_bc0),
            "euler_derived_P_cr": str(p_cr_derived),
            "euler_candidate_P_cr": str(p_cr_candidate),
            "euler_ode_residual": str(ode_residual),
            "euler_boundary_conditions_ok": bc_ok,
            "euler_slenderness_stress_residual": str(sigma_cr_res),
        },
        errors=errors,
    )


def run_all_checks(
    *,
    custom_dim_equations: Sequence[tuple[str, Mapping[str, int | float | str | sp.Rational], str | None]]
    | None = None,
    n_cells: int = 12,
    dt: float = 0.005,
    t_end: float = 10.0,
) -> list[VerificationResult]:
    """Run all four deterministic symbolic verification modules."""
    return [
        verify_dimensions(custom_equations=custom_dim_equations),
        verify_ssh(n_cells=n_cells),
        verify_lindblad(dt=dt, t_end=t_end),
        verify_mohr_euler(),
    ]
