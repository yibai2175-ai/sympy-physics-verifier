# sympy-physics-verifier

[![CI](https://github.com/yibai2175-ai/sympy-physics-verifier/actions/workflows/ci.yml/badge.svg)](https://github.com/yibai2175-ai/sympy-physics-verifier/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Deterministic **Python 3.12 + SymPy** symbolic verification CLI and composite GitHub Action for checking physics derivations, quantum Hamiltonians, open-system master equations, and continuum mechanics identities — with exact zero-residual proofs and negative bug-catching tests.

Built by **Yibai Studio / ActionBridge Labs** as the 10th MIT open-source repository in the research verification suite.

- **Free Interactive Cheatsheet (EN):** [https://yibai2175-ai.github.io/tools/sympy-physics-verifier-cheatsheet/](https://yibai2175-ai.github.io/tools/sympy-physics-verifier-cheatsheet/)
- **Free Interactive Cheatsheet (JP):** [https://yibai2175-ai.github.io/jp/tools/sympy-physics-verifier-cheatsheet/](https://yibai2175-ai.github.io/jp/tools/sympy-physics-verifier-cheatsheet/)
- **Interactive 24-Model Physics & Quantum Sandbox (`/lab v6.5`):** [actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab#lab-featured-strip](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab#lab-featured-strip) *(with `#lab-featured-strip` & `?model=` permalinks)*
- **Companion LaTeX Linter:** [yibai2175-ai/physics-latex-referee](https://github.com/yibai2175-ai/physics-latex-referee)

---

## Visual Preview & Case Study

![Catching LLM Physics Hallucinations with SymPy Symbolic Residuals and LaTeX Linting](https://yibai2175-ai.github.io/assets/devto/fig_5306172.png)

> **See this verification & visual pipeline in production:** [SymPy-Verified STEM Physics Explainer Reel Case Study](https://yibai2175-ai.github.io/case-studies/stem-physics-explainer-reel/)

---

## 4 Deterministic Symbolic Verification Modules

| Module Flag | Check | What It Proves Symbolically & Numerically |
| :--- | :--- | :--- |
| `dimensions` | **SI `[M, L, T]` Dimensional Analysis** | Exact SymPy `Rational` exponent balance for `E = m*c^2`, `P_cr = pi^2*E*I/L^2`, `omega = sqrt(k/m)`, `L_hbar = E*t`, plus custom CLI/API RHS exponent specs (`--dim-check`). |
| `ssh` | **1D SSH Chiral Symmetry & Winding** | Exact symbolic `sigma_z H(k) sigma_z + H(k) = [[0, 0], [0, 0]]` and Hermiticity, Zak-phase winding `W = 0` (trivial) vs `W = 1` (topological), and finite open chain `N = 12` (`24x24`) edge zero-mode gap via deterministic Jacobi eigensolver. |
| `lindblad` | **2-Level Lindblad Trace & CPTP** | Exact symbolic `Tr(drho/dt) = 0` and Hermiticity preservation for amplitude damping (`gamma_1`) + pure dephasing (`gamma_phi`), plus 2,000-step RK4 CPTP check (`min_eig >= 0`, `max|Tr(rho)-1| < 1e-12`). |
| `mohr-euler` | **Mohr's Circle & Euler Buckling** | Exact symbolic `sigma_1 + sigma_2 = sigma_x + sigma_y`, `sigma_1 * sigma_2 = sigma_x * sigma_y - tau_xy^2`, rotation invariance, characteristic polynomial roots, and `P_cr = pi^2 * E * I / L^2` ODE derivation via `sympy.dsolve` + slenderness stress identity. |

Only runtime dependency: **`sympy>=1.12`** (no NumPy/SciPy ABI overhead required).

---

## Quick Start

### Install locally

```bash
git clone https://github.com/yibai2175-ai/sympy-physics-verifier.git
cd sympy-physics-verifier
pip install -e .
```

### Run the CLI

```bash
# Run all 4 modules (default text summary)
sympy-physics-verifier

# Machine-readable JSON or GitHub Actions Markdown table
sympy-physics-verifier --json
sympy-physics-verifier --markdown

# Check custom [M, L, T] dimensional equations (both syntaxes supported)
sympy-physics-verifier --module dimensions --dim-check "F:m=1,a=1" --dim-check "omega=k^(1/2)*m^(-1/2)"

# Run a single module
python3 -W error::RuntimeWarning -m sympy_verifier.cli --module ssh --ssh-cells 12
python3 -W error::RuntimeWarning -m sympy_verifier.cli --module lindblad --lindblad-dt 0.005 --lindblad-t-end 10.0
python3 -W error::RuntimeWarning -m sympy_verifier.cli --module mohr-euler
```

### Verified Sample Output (`v1.0.0`)

```text
[PASS] SI [M, L, T] Dimensional Analysis (dimensional_analysis)
  - [OK] E = m*c^2  LHS=[M^1 L^2 T^-2]  RHS=[M^1 L^2 T^-2]  res=['0', '0', '0']
  - [OK] P_cr = pi^2*E*I/L^2  LHS=[M^1 L^1 T^-2]  RHS=[M^1 L^1 T^-2]  res=['0', '0', '0']
  - [OK] omega = sqrt(k/m)  LHS=[M^0 L^0 T^-1]  RHS=[M^0 L^0 T^-1]  res=['0', '0', '0']
  - [OK] L_hbar = E*t  LHS=[M^1 L^2 T^-1]  RHS=[M^1 L^2 T^-1]  res=['0', '0', '0']
[PASS] 1D SSH Chiral Symmetry & Topological Winding (ssh_chiral_winding)
  - symbolic chiral residual: [[0, 0], [0, 0]]
  - winding trivial: 0.0 | topological: 1.0
  - open chain N=12 (dim 24): trivial min|E|=0.590827, topo edge min|E|=7.038e-05, bulk min|E|=0.618546
[PASS] 2-Level Lindblad Master Equation (Trace & CPTP Positivity) (lindblad_cptp)
  - symbolic Tr(drho/dt) = 0 | Hermitian preservation = True
  - RK4 CPTP (2000 steps, dt=0.005): max|Tr-1|=1.998e-15, max_herm=0.000e+00, min_eig=0.000000e+00, purity=1.0000->0.7435->0.9307
[PASS] Mohr's Circle Invariants & Euler Critical Buckling (mohr_euler)
  - Mohr residuals: I1=0, I2=0, R=0, rot=(0, 0)
  - Euler buckling: P_cr=pi**2*E*I/L**2, ODE residual=0, BC ok=True, slenderness residual=0
Overall: PASS (4/4 modules passed)
```

### GitHub PR-Comment Report (`--markdown`, verbatim stdout)

Run `sympy-physics-verifier --markdown` to emit a ready-to-post PR comment with a shields.io PASS/FAIL badge, module residual table, and per-equation SI `[M, L, T]` breakdown:

```markdown
## SymPy Physics Verifier — `PASS`

![SymPy Verification: PASS](https://img.shields.io/badge/SymPy_Verification-PASS-brightgreen)

**Status:** `PASS` | **Modules Passed:** `4/4`

| Module | Check | Status | Residual / Key Metric |
| :--- | :--- | :---: | :--- |
| `dimensional_analysis` | SI [M, L, T] Dimensional Analysis | **PASS** | 4/4 exact `[M, L, T]`, res=`['0', '0', '0']` |
| `ssh_chiral_winding` | 1D SSH Chiral Symmetry & Topological Winding | **PASS** | chiral_res=`[[0, 0], [0, 0]]`, W=`0.0`/`1.0`, N=12 min|E|=`7.04e-05` |
| `lindblad_cptp` | 2-Level Lindblad Master Equation (Trace & CPTP Positivity) | **PASS** | Tr(drho/dt)=`0`, herm=`True`, max|Tr-1|=`2.00e-15`, min_eig=`0.00e+00` |
| `mohr_euler` | Mohr's Circle Invariants & Euler Critical Buckling | **PASS** | dI1=`0`, dI2=`0`, R=`0`, ODE=`0`, slenderness=`0` |

### SI `[M, L, T]` Dimensional Checks

| Equation | LHS | RHS | Residual | Status |
| :--- | :--- | :--- | :--- | :---: |
| `E = m*c^2` | `[M^1 L^2 T^-2]` | `[M^1 L^2 T^-2]` | `['0', '0', '0']` | **PASS** |
| `P_cr = pi^2*E*I/L^2` | `[M^1 L^1 T^-2]` | `[M^1 L^1 T^-2]` | `['0', '0', '0']` | **PASS** |
| `omega = sqrt(k/m)` | `[M^0 L^0 T^-1]` | `[M^0 L^0 T^-1]` | `['0', '0', '0']` | **PASS** |
| `L_hbar = E*t` | `[M^1 L^2 T^-1]` | `[M^1 L^2 T^-1]` | `['0', '0', '0']` | **PASS** |

---
*Generated by [sympy-physics-verifier](https://github.com/yibai2175-ai/sympy-physics-verifier) — Yibai Studio / ActionBridge Labs*
```

Example dimensional-mismatch failure (`python3 -W error::RuntimeWarning -m sympy_verifier.cli --module dimensions --markdown --dim-check "E:m=1,c=3"`, exit code `1`):

```markdown
## SymPy Physics Verifier — `FAIL`

![SymPy Verification: FAIL](https://img.shields.io/badge/SymPy_Verification-FAIL-critical)

**Status:** `FAIL` | **Modules Passed:** `0/1`

| Module | Check | Status | Residual / Key Metric |
| :--- | :--- | :---: | :--- |
| `dimensional_analysis` | SI [M, L, T] Dimensional Analysis | **FAIL** | 4/5 exact `[M, L, T]` (mismatch: `E:m=1,c=3 res=['0', '-1', '1']`) |

### SI `[M, L, T]` Dimensional Checks

| Equation | LHS | RHS | Residual | Status |
| :--- | :--- | :--- | :--- | :---: |
| `E = m*c^2` | `[M^1 L^2 T^-2]` | `[M^1 L^2 T^-2]` | `['0', '0', '0']` | **PASS** |
| `P_cr = pi^2*E*I/L^2` | `[M^1 L^1 T^-2]` | `[M^1 L^1 T^-2]` | `['0', '0', '0']` | **PASS** |
| `omega = sqrt(k/m)` | `[M^0 L^0 T^-1]` | `[M^0 L^0 T^-1]` | `['0', '0', '0']` | **PASS** |
| `L_hbar = E*t` | `[M^1 L^2 T^-1]` | `[M^1 L^2 T^-1]` | `['0', '0', '0']` | **PASS** |
| `E:m=1,c=3` | `[M^1 L^2 T^-2]` | `[M^1 L^3 T^-3]` | `['0', '-1', '1']` | **FAIL** |

### Errors

- **`dimensional_analysis`**: Dimensional mismatch in 'E:m=1,c=3': LHS [M^1 L^2 T^-2] != RHS [M^1 L^3 T^-3]

---
*Generated by [sympy-physics-verifier](https://github.com/yibai2175-ai/sympy-physics-verifier) — Yibai Studio / ActionBridge Labs*
```

---

## 3-State Symbolic Residual Engine (`residual`)

Verify arbitrary symbolic residual expressions against `0` with **safe AST-allowlisted parsing** (no raw `eval`, `sympy.parsing.sympy_parser.parse_expr` with restricted `global_dict`/`local_dict`, zero extra dependencies beyond `sympy>=1.12`):

| Verdict | Meaning | Exit Code (Default) | Exit Code (`--strict`) |
| :--- | :--- | :---: | :---: |
| **`VERIFIED`** | Exact assumption-respecting SymPy simplification proves residual `== 0`. | `0` | `0` |
| **`REFUTED`** | Simplifies to a nonzero constant, or a numeric probe yields `\|residual\| > tol`. | `1` | `1` |
| **`UNDECIDED`** | Cannot be proven zero without stronger domain assumptions while probes agree; emits an actionable `hint` (with minimal suggested assumptions). | `0` | `1` |

Malformed, attribute-access, dunder, keyword-argument, or disallowed function-call inputs raise `ValueError` and exit with code `2`.

```bash
# Subcommand form (also supports: --module residual --expr "<EXPR>")
sympy-physics-verifier residual "sin(x)**2 + cos(x)**2 - 1"
sympy-physics-verifier residual "sqrt(x**2) - x" --assume x:positive --strict
sympy-physics-verifier residual "sin(x)**2 + cos(x)**2 - 2"
sympy-physics-verifier residual "sqrt(x**2) - x" --probe x=-2
sympy-physics-verifier residual "sqrt(x**2) - x"          # UNDECIDED, exit 0
sympy-physics-verifier residual "sqrt(x**2) - x" --strict # UNDECIDED, exit 1
sympy-physics-verifier residual "log(x*y) - log(x) - log(y)" --json
```

Verbatim CLI smoke outputs:

```text
[VERIFIED] Symbolic Residual Check (symbolic_residual)
  - expression: sin(x)**2 + cos(x)**2 - 1
  - simplified: 0
  - method: symbolic_exact
Verdict: VERIFIED

[REFUTED] Symbolic Residual Check (symbolic_residual)
  - expression: sqrt(x**2) - x
  - simplified: -x + sqrt(x**2)
  - method: numeric_probe
  - counterexample: point={'x': -2.0}, value=4.0
  - hint: counterexample found at {'x': -2.0}: residual = 4.0
Verdict: REFUTED

[UNDECIDED] Symbolic Residual Check (symbolic_residual)
  - expression: sqrt(x**2) - x
  - simplified: -x + sqrt(x**2)
  - method: domain_probe_agreement
  - hint: missing assumptions (e.g. x: positive=True); probes agree on positive domain
Verdict: UNDECIDED (strict mode: exit 1)
```

---

## Programmatic Python API

```python
from sympy_verifier import (
    check_dimensional_equation,
    verify_dimensions,
    verify_lindblad,
    verify_mohr_euler,
    verify_ssh,
    verify_symbolic_residual,
)

# Custom dimensional exponent check (catches wrong exponents immediately)
assert check_dimensional_equation("E", {"m": 1, "c": 2})["passed"] is True
assert check_dimensional_equation("E", {"m": 1, "c": 3})["passed"] is False

# 3-state symbolic residual check (VERIFIED / REFUTED / UNDECIDED)
assert verify_symbolic_residual("sin(x)**2 + cos(x)**2 - 1")["verdict"] == "VERIFIED"
assert verify_symbolic_residual("sqrt(x**2) - x", {"x": {"positive": True}})["verdict"] == "VERIFIED"
assert verify_symbolic_residual("sqrt(x**2) - x", probes=[{"x": -2}])["verdict"] == "REFUTED"
assert verify_symbolic_residual("sqrt(x**2) - x")["verdict"] == "UNDECIDED"

# Verify SSH, Lindblad CPTP, and Mohr/Euler
assert verify_ssh(n_cells=12).passed is True
assert verify_lindblad(omega=4.5, gamma_1=0.26, gamma_phi=0.14).passed is True
assert verify_mohr_euler().passed is True
```

All negative tests (wrong exponents, broken chiral symmetry `delta != 0`, gap-closed SSH critical point, missing Lindblad anticommutator, negative decay rates, wrong Euler buckling prefactor, and flipped Mohr shear sign) return `passed=False` with structured error diagnostics and exit code `1` from the CLI.

---

## GitHub Action Usage

Add automated symbolic verification to any physics, quantum, or engineering CI workflow:

```yaml
name: Symbolic Physics Verification
on: [push, pull_request]

jobs:
  verify:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: yibai2175-ai/sympy-physics-verifier@v1.0.0
        with:
          module: all
          dim-check: "F:m=1,a=1"
          ssh-cells: "12"
```

Outputs: `passed` (`true`/`false`), `modules-passed`, and `modules-total`, plus a Markdown summary written to `GITHUB_STEP_SUMMARY`.

---

## Running Tests

```bash
python3 -W error::RuntimeWarning -m unittest -v tests/test_verifier.py
```

Runs `40` deterministic unit and negative bug-catching tests covering all 4 physics modules, custom dimensional parsing, JSON/Markdown PR-comment formatting (PASS and dimensional-mismatch FAIL), the safe 3-state symbolic residual engine (`VERIFIED` / `REFUTED` / `UNDECIDED`, assumptions/probes, unsafe AST rejection), `--strict` exit codes, and CLI outputs.

---

## Go Deeper: Complete Verification & Interactive Lab Suite

| Resource | What You Get | Access | Link |
| :--- | :--- | :---: | :--- |
| **Cheatsheet Tool (EN)** | Quick-reference `[M, L, T]` basis, SSH/Lindblad/Mohr formulas & SymPy verification patterns | **Free** | [Open Cheatsheet (EN)](https://yibai2175-ai.github.io/tools/sympy-physics-verifier-cheatsheet/) |
| **Cheatsheet Tool (JP)** | Japanese edition quick-reference `[M, L, T]` basis, SSH/Lindblad/Mohr formulas & SymPy verification patterns | **Free** | [Open Cheatsheet (JP)](https://yibai2175-ai.github.io/jp/tools/sympy-physics-verifier-cheatsheet/) |
| **24-Model Interactive Sandbox (`/lab v6.5`)** | Real-time 60fps browser simulations (`#lab-featured-strip` & `?model=` permalinks: SSH, Lindblad, Lorenz, double-slit, etc.) | **Free** | [Launch `/lab#lab-featured-strip`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab#lab-featured-strip) |
| **Free Browser Tools (`30/30` EN/JP) & `/playground` (`actionbridge-mcp` `v2.2.0`)** | `60` localized pages (`135` sitemap routes, `60/60` reciprocal `hreflang`) + `22` live read-only `/mcp` tools (`44` presets, `5,883` tok / `95/100 PASS`, `BURIED_NORMATIVE_CONSTRAINT`, `HTTPS_DOWNGRADE_REDIRECT`, `BROWSER_ORIGIN_BLOCKED`) | **Free** | [EN `/tools/`](https://yibai2175-ai.github.io/tools/) · [JP `/jp/tools/`](https://yibai2175-ai.github.io/jp/tools/) · [Dogfood preset](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/playground?tool=audit_mcp_token_budget&preset=dogfood) · [Glama MCP Connector (`TDQS 4.2/5.0`)](https://glama.ai/mcp/connectors/io.github.yibai2175-ai/actionbridge-mcp) |
| **Pack 02 `v3.0` — AI Physics Referee & SymPy Cross-Audit Suite** | Full SymPy Hamiltonian Hermiticity, TRS/PHS/chiral symmetry, Berry curvature, residual verification & referee checklists | **`$24`** | [Get Pack 02 `v3.0`](https://yibai4.gumroad.com/l/lekie) |
| **Pack 04 `v2.0` — AP/IB/Olympiad Math & Physics Kit** | 6 Spring 2027 `.tex` workbooks, compiled PDFs, rubrics & Python sims | **`$14 w/ CALC14`** | [Get Pack 04 `v2.0` (`CALC14`)](https://yibai4.gumroad.com/l/evgdqu) |
| **All-Access Bundle `v5.0` (Packs 01–06)** | `341` entries (`338` files across Packs 01–06; promo codes: `BUNDLE45`, `MCP19`, `EARLY19`, `ALGO14`, `CALC14`, `DECK9`) | **`$135 → $45 w/ BUNDLE45`** (`67% OFF`, reg. `$59`) | [Get All-Access Bundle `v5.0`](https://yibai4.gumroad.com/l/hrtmnw) |

---

## Live 24-Model Interactive Physics Lab & STEM Kits

Explore 24 deterministic, browser-native 60fps physics and math simulations (zero install, dark cinema & lecture paper themes, `#lab-featured-strip` & `?model=` permalinks, `1920x1080` PNG & WebM export) alongside our production STEM kits:

| Resource | Link |
| :--- | :--- |
| **Live 24-Model Interactive Physics Lab (`/lab v6.5`)** | [actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab#lab-featured-strip](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab#lab-featured-strip) |
| **Live 1080p Showcase (`/showcase`)** | [actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase) |
| **Live MCP Playground (`actionbridge-mcp` `v2.2.0`, `22` `/mcp` tools, `5,883` tok / `95/100 PASS`)** | [Dogfood Audit (`?tool=audit_mcp_token_budget&preset=dogfood`)](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/playground?tool=audit_mcp_token_budget&preset=dogfood) |
| **Glama MCP Connector (`TDQS 4.2/5.0`)** | [glama.ai/mcp/connectors/io.github.yibai2175-ai/actionbridge-mcp](https://glama.ai/mcp/connectors/io.github.yibai2175-ai/actionbridge-mcp) |
| **All-Access Bundle `v5.0` (Packs 01–06, `341` entries, `$135 → $45 w/ BUNDLE45`, reg. `$59`)** | [yibai4.gumroad.com/l/hrtmnw](https://yibai4.gumroad.com/l/hrtmnw) |

---

## License

MIT License — Copyright (c) 2026 Yibai Studio / ActionBridge Labs. Contact: `yibai2175@gmail.com`.
