# AGENTS.md — sympy-physics-verifier

## 1. Architecture & Key Paths
- `sympy_verifier/checks.py`: 4 deterministic symbolic/numeric modules (`dimensions`, `ssh`, `lindblad`, `mohr-euler`).
- `sympy_verifier/cli.py`: CLI entry point (`sympy-physics-verifier`) and Markdown/JSON report output.
- `tests/test_verifier.py`: stdlib `unittest` suite for zero-residual proofs and negative bug-catching tests.
- `action.yml`, `pyproject.toml`, `.github/workflows/ci.yml`: composite GitHub Action, packaging (`>=3.11`), and CI matrix.

## 2. Verification Commands
```bash
python3 -m pip install .
python3 -W error::RuntimeWarning -m unittest discover -s tests -v
sympy-physics-verifier --module all --markdown
```

## 3. Non-Negotiable Invariants
- **Minimal runtime deps**: Keep `sympy>=1.12` as the sole runtime dependency; do not add NumPy, SciPy, or compiled extensions.
- **Deterministic proofs**: Preserve exact symbolic zero-residual checks, deterministic solvers, and zero-`RuntimeWarning` tests.
- **Interface stability**: Keep `sympy-physics-verifier` CLI flags, module names, and `action.yml` inputs backwards-compatible.
- **No retired subscription copy**: Never introduce retired monthly subscription wording in docs, metadata, or CLI output.
- **Public OPSEC hygiene**: Never commit internal Drive IDs, private emails/drafts, local paths, secrets, or personal identifying info.
