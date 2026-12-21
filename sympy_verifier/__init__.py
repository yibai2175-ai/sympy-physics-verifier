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

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "SI_DIMENSIONS",
    "VerificationResult",
    "check_dimensional_equation",
    "format_dimensions",
    "parse_dimensional_spec",
    "run_all_checks",
    "verify_dimensions",
    "verify_lindblad",
    "verify_mohr_euler",
    "verify_ssh",
]
