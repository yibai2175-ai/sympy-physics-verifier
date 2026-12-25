"""Deterministic SymPy symbolic physics verification suite."""

from .checks import (
    SI_DIMENSIONS,
    VerificationResult,
    check_dimensional_equation,
    format_dimensions,
    parse_dimensional_spec,
    run_all_checks,
    verify_dimensions,
    verify_lindblad,
    verify_mohr_euler,
    verify_ssh,
)

from .residual import (
    ALLOWED_ASSUMPTIONS,
    VERDICT_REFUTED,
    VERDICT_UNDECIDED,
    VERDICT_VERIFIED,
    parse_assumption_spec,
    parse_probe_spec,
    verify_symbolic_residual,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ALLOWED_ASSUMPTIONS",
    "SI_DIMENSIONS",
    "VERDICT_REFUTED",
    "VERDICT_UNDECIDED",
    "VERDICT_VERIFIED",
    "VerificationResult",
    "check_dimensional_equation",
    "format_dimensions",
    "parse_assumption_spec",
    "parse_dimensional_spec",
    "parse_probe_spec",
    "run_all_checks",
    "verify_dimensions",
    "verify_lindblad",
    "verify_mohr_euler",
    "verify_ssh",
    "verify_symbolic_residual",
]
