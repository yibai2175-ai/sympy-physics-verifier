"""Safe 3-state symbolic residual verification engine (VERIFIED / REFUTED / UNDECIDED).

Zero extra runtime dependencies beyond ``sympy>=1.12``.
Input expressions are validated against a strict Python AST allowlist before
being passed to ``sympy.parsing.sympy_parser.parse_expr`` with a restricted
``global_dict`` and explicit ``local_dict`` (no raw ``eval``).
"""

from __future__ import annotations

import ast
import keyword
import math
from typing import Any, Mapping, Sequence

import sympy as sp
from sympy.parsing.sympy_parser import (
    auto_number,
    auto_symbol,
    parse_expr,
    repeated_decimals,
)

VERDICT_VERIFIED = "VERIFIED"
VERDICT_REFUTED = "REFUTED"
VERDICT_UNDECIDED = "UNDECIDED"

ALLOWED_ASSUMPTIONS: frozenset[str] = frozenset(
    {
        "real",
        "positive",
        "negative",
        "nonnegative",
        "nonpositive",
        "nonzero",
        "zero",
        "integer",
        "even",
        "odd",
        "rational",
        "irrational",
        "finite",
        "complex",
        "imaginary",
    }
)

SAFE_FUNCTIONS: dict[str, Any] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "sec": sp.sec,
    "csc": sp.csc,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "atan2": sp.atan2,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "asinh": sp.asinh,
    "acosh": sp.acosh,
    "atanh": sp.atanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "cbrt": sp.cbrt,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "sign": sp.sign,
    "floor": sp.floor,
    "ceiling": sp.ceiling,
    "factorial": sp.factorial,
    "gamma": sp.gamma,
    "erf": sp.erf,
    "erfc": sp.erfc,
    "re": sp.re,
    "im": sp.im,
    "conjugate": sp.conjugate,
    "arg": sp.arg,
    "Rational": sp.Rational,
}

SAFE_CONSTANTS: dict[str, sp.Basic] = {
    "pi": sp.pi,
    "E": sp.E,
    "I": sp.I,
    "oo": sp.oo,
}

_SAFE_TRANSFORMATIONS = (
    auto_symbol,
    auto_number,
    repeated_decimals,
)

_RESTRICTED_GLOBALS: dict[str, Any] = {
    "__builtins__": {},
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Symbol": sp.Symbol,
}

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)
_MAX_EXPR_LENGTH = 2048
_MAX_AST_NODES = 256
_MAX_AST_DEPTH = 32
_MAX_CONST_EXPONENT = 1000

_POSITIVE_PROBE_POOL = (0.73, 1.37, 2.41, 3.89)
_NEGATIVE_PROBE_POOL = (-0.73, -1.37, -2.41, -3.89)
_NONNEG_PROBE_POOL = (0.0, 0.73, 1.37, 2.41)
_NONPOS_PROBE_POOL = (0.0, -0.73, -1.37, -2.41)
_INT_POS_POOL = (1, 2, 3, 5)
_INT_NEG_POOL = (-1, -2, -3, -5)
_EVEN_POS_POOL = (2, 4, 6, 8)
_EVEN_NEG_POOL = (-2, -4, -6, -8)
_ODD_POS_POOL = (1, 3, 5, 7)
_ODD_NEG_POOL = (-1, -3, -5, -7)

_RESERVED_NAMES = frozenset(SAFE_FUNCTIONS) | frozenset(SAFE_CONSTANTS) | frozenset(
    {"Integer", "Float", "Symbol"}
)


def _validate_symbol_name(name: str) -> str:
    clean = name.strip()
    if not clean or not clean.isidentifier() or keyword.iskeyword(clean):
        raise ValueError(f"Invalid symbol name: '{name}'.")
    if clean.startswith("_") or "__" in clean:
        raise ValueError(f"Disallowed symbol name: '{name}'.")
    if clean in _RESERVED_NAMES:
        raise ValueError(f"Symbol name '{clean}' collides with a reserved function or constant.")
    return clean


def _parse_bool(raw: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in ("true", "1", "yes"):
        return True
    if lowered in ("false", "0", "no"):
        return False
    raise ValueError(f"Invalid boolean value '{raw}' in assumption spec.")


def parse_assumption_spec(spec: str) -> tuple[str, dict[str, bool]]:
    """Parse a CLI assumption spec such as ``'x:positive'`` or ``'x:real,positive=true'``."""
    raw = spec.strip()
    if not raw or ":" not in raw:
        raise ValueError(
            f"Invalid assumption spec '{spec}'. Use 'symbol:assumption' (e.g. 'x:positive')."
        )
    sym_part, flags_part = raw.split(":", 1)
    sym_name = _validate_symbol_name(sym_part)
    flags: dict[str, bool] = {}
    for token in flags_part.split(","):
        item = token.strip()
        if not item:
            continue
        if "=" in item:
            flag_raw, val_raw = item.split("=", 1)
            flag = flag_raw.strip().lower()
            val = _parse_bool(val_raw)
        else:
            flag = item.lower()
            val = True
        if flag not in ALLOWED_ASSUMPTIONS:
            allowed = ", ".join(sorted(ALLOWED_ASSUMPTIONS))
            raise ValueError(f"Unknown assumption '{flag}' for '{sym_name}'. Allowed: {allowed}.")
        flags[flag] = val
    if not flags:
        raise ValueError(f"No assumptions provided in spec '{spec}'.")
    return sym_name, flags


def parse_probe_spec(spec: str) -> dict[str, float]:
    """Parse a CLI probe point spec such as ``'x=-2'`` or ``'x=1.5,y=-3'``."""
    raw = spec.strip()
    if not raw:
        raise ValueError("Probe spec cannot be empty.")
    point: dict[str, float] = {}
    for token in raw.split(","):
        item = token.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid probe entry '{item}' in '{spec}'. Use 'sym=value'.")
        sym_raw, val_raw = item.split("=", 1)
        sym_name = _validate_symbol_name(sym_raw)
        try:
            value = float(val_raw.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid numeric probe value '{val_raw}' for '{sym_name}'.") from exc
        if not math.isfinite(value):
            raise ValueError(f"Probe value for '{sym_name}' must be finite, got {value}.")
        point[sym_name] = value
    if not point:
        raise ValueError(f"No coordinates provided in probe spec '{spec}'.")
    return point


def _normalize_assumptions(
    assumptions: Mapping[str, Mapping[str, bool] | str | Sequence[str]] | None,
) -> dict[str, dict[str, bool]]:
    if not assumptions:
        return {}
    normalized: dict[str, dict[str, bool]] = {}
    for sym_raw, spec in assumptions.items():
        sym_name = _validate_symbol_name(sym_raw)
        flags: dict[str, bool] = {}
        if isinstance(spec, str):
            for token in spec.split(","):
                item = token.strip()
                if not item:
                    continue
                if "=" in item:
                    k, v = item.split("=", 1)
                    flag = k.strip().lower()
                    val = _parse_bool(v)
                else:
                    flag = item.lower()
                    val = True
                if flag not in ALLOWED_ASSUMPTIONS:
                    allowed = ", ".join(sorted(ALLOWED_ASSUMPTIONS))
                    raise ValueError(
                        f"Unknown assumption '{flag}' for '{sym_name}'. Allowed: {allowed}."
                    )
                flags[flag] = val
        elif isinstance(spec, Mapping):
            for k, v in spec.items():
                flag = str(k).strip().lower()
                if flag not in ALLOWED_ASSUMPTIONS:
                    allowed = ", ".join(sorted(ALLOWED_ASSUMPTIONS))
                    raise ValueError(
                        f"Unknown assumption '{flag}' for '{sym_name}'. Allowed: {allowed}."
                    )
                if not isinstance(v, bool):
                    raise ValueError(
                        f"Assumption '{flag}' for '{sym_name}' must be a boolean, got {type(v).__name__}."
                    )
                flags[flag] = v
        elif isinstance(spec, Sequence):
            for item in spec:
                flag = str(item).strip().lower()
                if flag not in ALLOWED_ASSUMPTIONS:
                    allowed = ", ".join(sorted(ALLOWED_ASSUMPTIONS))
                    raise ValueError(
                        f"Unknown assumption '{flag}' for '{sym_name}'. Allowed: {allowed}."
                    )
                flags[flag] = True
        else:
            raise ValueError(
                f"Unsupported assumption format for '{sym_name}': {type(spec).__name__}."
            )
        if flags:
            normalized[sym_name] = flags
    return normalized


def _const_numeric_value(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(
        node.value, bool
    ):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, _ALLOWED_UNARYOPS):
        inner = _const_numeric_value(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _validate_ast_and_collect_symbols(expr_str: str) -> set[str]:
    if not isinstance(expr_str, str):
        raise ValueError("Expression must be a string.")
    stripped = expr_str.strip()
    if not stripped:
        raise ValueError("Expression cannot be empty.")
    if len(stripped) > _MAX_EXPR_LENGTH:
        raise ValueError(f"Expression exceeds maximum length ({_MAX_EXPR_LENGTH} characters).")
    if "\x00" in stripped or "__" in stripped:
        raise ValueError("Unsafe or disallowed token in expression.")

    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Malformed expression syntax: {exc.msg}") from exc

    node_count = 0
    symbols: set[str] = set()

    def walk(node: ast.AST, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > _MAX_AST_NODES:
            raise ValueError(f"Expression exceeds maximum complexity ({_MAX_AST_NODES} AST nodes).")
        if depth > _MAX_AST_DEPTH:
            raise ValueError(f"Expression exceeds maximum nesting depth ({_MAX_AST_DEPTH}).")

        if isinstance(node, ast.Expression):
            walk(node.body, depth + 1)
            return

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"Unsupported literal type: {type(node.value).__name__}.")
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise ValueError("Non-finite float literal in expression.")
            return

        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                raise ValueError("Disallowed name context in expression.")
            if node.id.startswith("_") or "__" in node.id or keyword.iskeyword(node.id):
                raise ValueError(f"Disallowed identifier '{node.id}' in expression.")
            if node.id not in SAFE_FUNCTIONS and node.id not in SAFE_CONSTANTS:
                symbols.add(node.id)
            return

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARYOPS):
                raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}.")
            walk(node.operand, depth + 1)
            return

        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}.")
            if isinstance(node.op, ast.Pow):
                exp_val = _const_numeric_value(node.right)
                if exp_val is not None and abs(exp_val) > _MAX_CONST_EXPONENT:
                    raise ValueError(
                        f"Exponent magnitude {abs(exp_val)} exceeds safety cap ({_MAX_CONST_EXPONENT})."
                    )
                if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, ast.Pow):
                    base_val = _const_numeric_value(node.left)
                    if base_val is not None:
                        raise ValueError("Nested constant power towers are disallowed for safety.")
            walk(node.left, depth + 1)
            walk(node.right, depth + 1)
            return

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Attribute or indirect calls are disallowed in expression.")
            fn_name = node.func.id
            if fn_name not in SAFE_FUNCTIONS:
                raise ValueError(f"Disallowed function call '{fn_name}' in expression.")
            if node.keywords:
                raise ValueError(f"Keyword arguments are disallowed in call to '{fn_name}'.")
            if not node.args:
                raise ValueError(f"Function '{fn_name}' requires at least one argument.")
            for arg in node.args:
                if isinstance(arg, ast.Starred):
                    raise ValueError("Starred arguments are disallowed in expression.")
                walk(arg, depth + 1)
            return

        raise ValueError(f"Unsafe or unsupported syntax in expression: {type(node).__name__}.")

    walk(tree, 0)
    return symbols


def _safe_parse_expression(
    expr_str: str,
    assumptions: Mapping[str, Mapping[str, bool]],
) -> sp.Expr:
    symbols_found = _validate_ast_and_collect_symbols(expr_str)
    local_dict: dict[str, Any] = {}
    local_dict.update(SAFE_CONSTANTS)
    local_dict.update(SAFE_FUNCTIONS)

    for sym_name in sorted(symbols_found | set(assumptions)):
        sym_flags = assumptions.get(sym_name, {})
        local_dict[sym_name] = sp.Symbol(sym_name, **sym_flags)

    try:
        parsed = parse_expr(
            expr_str.strip(),
            local_dict=local_dict,
            global_dict=dict(_RESTRICTED_GLOBALS),
            transformations=_SAFE_TRANSFORMATIONS,
            evaluate=True,
        )
    except (SyntaxError, TypeError, ValueError, NameError, AttributeError) as exc:
        raise ValueError(f"Failed to parse expression: {exc}") from exc

    if not isinstance(parsed, sp.Expr):
        raise ValueError(f"Expression did not evaluate to a symbolic Expr (got {type(parsed).__name__}).")
    return parsed


def _exact_simplify_to_zero(expr: sp.Expr) -> tuple[bool, sp.Expr]:
    """Run exact, assumption-respecting SymPy simplifiers (never ``force=True``)."""
    candidates = (
        expr,
        sp.simplify(expr),
        sp.trigsimp(expr),
        sp.expand_trig(expr),
        sp.expand(expr),
        sp.expand_log(expr),
        sp.logcombine(expr),
        sp.powsimp(expr),
        sp.radsimp(expr),
        sp.cancel(expr),
    )
    best = candidates[1]
    for cand in candidates:
        if cand == 0 or cand.is_zero is True:
            return True, sp.Integer(0)
    return False, best


def _eval_numeric_point(expr: sp.Expr, point: Mapping[sp.Symbol, float | int | complex]) -> tuple[complex | None, str | None]:
    try:
        val = expr.subs(point).evalf(30)
        if val in (sp.nan, sp.zoo, sp.oo, -sp.oo) or val.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
            return None, "singular or non-finite"
        cval = complex(val)
        if not (math.isfinite(cval.real) and math.isfinite(cval.imag)):
            return None, "non-finite"
        return cval, None
    except (ZeroDivisionError, TypeError, ValueError, OverflowError):
        return None, "evaluation error"


def _format_complex(cval: complex) -> float | str:
    if abs(cval.imag) < 1e-12:
        return round(cval.real, 12)
    return f"{cval.real:.12g}{cval.imag:+.12g}j"


def _sample_values_for_symbol(
    flags: Mapping[str, bool],
    *,
    count: int = 3,
    offset: int = 0,
) -> list[float | int]:
    if flags.get("zero") is True:
        return [0] * count
    if flags.get("integer") is True:
        if flags.get("even") is True:
            pool = _EVEN_NEG_POOL if flags.get("negative") is True else _EVEN_POS_POOL
        elif flags.get("odd") is True:
            pool = _ODD_NEG_POOL if flags.get("negative") is True else _ODD_POS_POOL
        else:
            pool = _INT_NEG_POOL if flags.get("negative") is True else _INT_POS_POOL
        return [pool[(i + offset) % len(pool)] for i in range(count)]
    if flags.get("negative") is True:
        pool_f = _NEGATIVE_PROBE_POOL
    elif flags.get("nonpositive") is True:
        pool_f = _NONPOS_PROBE_POOL
    elif flags.get("nonnegative") is True:
        pool_f = _NONNEG_PROBE_POOL
    else:
        pool_f = _POSITIVE_PROBE_POOL
    return [pool_f[(i + offset) % len(pool_f)] for i in range(count)]


def _build_default_probes(
    free_syms: Sequence[sp.Symbol],
    assumptions: Mapping[str, Mapping[str, bool]],
    *,
    n_probes: int = 3,
) -> list[dict[str, float | int]]:
    if not free_syms:
        return []
    per_sym = {
        sym.name: _sample_values_for_symbol(
            assumptions.get(sym.name, {}),
            count=n_probes,
            offset=idx,
        )
        for idx, sym in enumerate(free_syms)
    }
    return [
        {sym.name: per_sym[sym.name][probe_idx] for sym in free_syms}
        for probe_idx in range(n_probes)
    ]


def _substitute_assumptions(
    expr: sp.Expr,
    free_syms: Sequence[sp.Symbol],
    new_flags_map: Mapping[str, Mapping[str, bool]],
) -> sp.Expr:
    subs_map = {
        sym: sp.Symbol(sym.name, **new_flags_map.get(sym.name, {}))
        for sym in free_syms
    }
    return expr.xreplace(subs_map)


def _suggest_missing_assumptions(
    expr: sp.Expr,
    free_syms: Sequence[sp.Symbol],
    current_assumptions: Mapping[str, Mapping[str, bool]],
) -> dict[str, dict[str, bool]] | None:
    if not free_syms:
        return None

    candidate_trials: list[dict[str, bool]] = [
        {"real": True},
        {"positive": True},
        {"nonnegative": True},
    ]

    for extra in candidate_trials:
        merged: dict[str, dict[str, bool]] = {}
        changed = False
        for sym in free_syms:
            cur = dict(current_assumptions.get(sym.name, {}))
            if any(cur.get(k) is v for k, v in extra.items()):
                merged[sym.name] = cur
                continue
            # Avoid contradicting an explicit opposite sign constraint
            if extra.get("positive") and (cur.get("negative") or cur.get("nonpositive") or cur.get("zero")):
                merged[sym.name] = cur
                continue
            if extra.get("nonnegative") and cur.get("negative"):
                merged[sym.name] = cur
                continue
            if extra.get("real") and cur.get("imaginary"):
                merged[sym.name] = cur
                continue
            cur.update(extra)
            merged[sym.name] = cur
            changed = True

        if not changed:
            continue

        rebuilt = _substitute_assumptions(expr, free_syms, merged)
        ok, _ = _exact_simplify_to_zero(rebuilt)
        if not ok:
            continue

        # Greedily drop assumptions not strictly required for the proof
        minimal: dict[str, dict[str, bool]] = {}
        for sym in free_syms:
            cur = dict(current_assumptions.get(sym.name, {}))
            if merged[sym.name] != cur:
                minimal[sym.name] = dict(extra)

        for sym_name in list(minimal):
            trial_merged = {
                s.name: (
                    dict(current_assumptions.get(s.name, {}))
                    if s.name == sym_name
                    else merged[s.name]
                )
                for s in free_syms
            }
            trial_expr = _substitute_assumptions(expr, free_syms, trial_merged)
            trial_ok, _ = _exact_simplify_to_zero(trial_expr)
            if trial_ok:
                merged[sym_name] = dict(current_assumptions.get(sym_name, {}))
                del minimal[sym_name]

        if minimal:
            return minimal

    return None


def _format_assumption_hint(suggested: Mapping[str, Mapping[str, bool]] | None, domain_label: str) -> str:
    if suggested:
        parts = [
            f"{sym}: " + ", ".join(f"{k}={v}" for k, v in flags.items())
            for sym, flags in sorted(suggested.items())
        ]
        return f"missing assumptions (e.g. {', '.join(parts)}); probes agree on {domain_label}"
    return (
        f"symbolic residual could not be proven zero under current assumptions; "
        f"probes agree on {domain_label}"
    )


def verify_symbolic_residual(
    expr_str: str,
    assumptions: Mapping[str, Mapping[str, bool] | str | Sequence[str]] | None = None,
    probes: Sequence[Mapping[str, int | float | complex]] | None = None,
    *,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Verify whether a symbolic residual expression equals zero.

    Returns a dictionary with a 3-state ``verdict``:
      - ``"VERIFIED"``: exact symbolic simplification reduces the residual to ``0``.
      - ``"REFUTED"``: residual simplifies to a nonzero constant, or a numeric probe
        produces ``|residual| > tol``.
      - ``"UNDECIDED"``: symbolic residual cannot be proven zero under the supplied
        assumptions, while probes agree within ``tol``. Includes an actionable ``hint``.
    """
    if tol <= 0 or not math.isfinite(tol):
        raise ValueError(f"Tolerance must be positive and finite, got {tol}.")

    norm_assumptions = _normalize_assumptions(assumptions)
    expr = _safe_parse_expression(expr_str, norm_assumptions)
    free_syms = sorted(expr.free_symbols, key=lambda s: s.name)
    sym_by_name = {s.name: s for s in free_syms}

    is_zero, simplified = _exact_simplify_to_zero(expr)
    if is_zero:
        return {
            "expression": expr_str,
            "verdict": VERDICT_VERIFIED,
            "simplified": "0",
            "assumptions": norm_assumptions,
            "free_symbols": [s.name for s in free_syms],
            "tol": tol,
            "method": "symbolic_exact",
            "hint": None,
            "suggested_assumptions": None,
            "counterexample": None,
            "probes_checked": [],
        }

    # Check nonzero constant residual directly
    if not simplified.free_symbols:
        cval, err = _eval_numeric_point(simplified, {})
        if err is None and cval is not None and abs(cval) > tol:
            return {
                "expression": expr_str,
                "verdict": VERDICT_REFUTED,
                "simplified": str(simplified),
                "assumptions": norm_assumptions,
                "free_symbols": [s.name for s in free_syms],
                "tol": tol,
                "method": "symbolic_constant",
                "hint": f"residual simplifies to nonzero constant {simplified}",
                "suggested_assumptions": None,
                "counterexample": {
                    "point": {},
                    "value": _format_complex(cval),
                    "abs_value": abs(cval),
                },
                "probes_checked": [],
            }

    # Build probe list
    if probes is not None:
        probe_points = [dict(p) for p in probes]
        domain_label = "supplied probe points"
    else:
        probe_points = _build_default_probes(free_syms, norm_assumptions)
        if any(norm_assumptions.get(s.name, {}).get("negative") for s in free_syms):
            domain_label = "declared domain"
        elif norm_assumptions:
            domain_label = "declared/positive domain"
        else:
            domain_label = "positive domain"

    probes_checked: list[dict[str, Any]] = []
    valid_probe_count = 0

    for raw_point in probe_points:
        subs_point: dict[sp.Symbol, float | int | complex] = {}
        serial_point: dict[str, float | int | str] = {}
        for name, val in raw_point.items():
            if isinstance(val, complex):
                serial_point[name] = _format_complex(val)
            else:
                serial_point[name] = val
            if name in sym_by_name:
                subs_point[sym_by_name[name]] = val

        # Skip user probes that omit required free variables
        missing = [s.name for s in free_syms if s not in subs_point]
        if missing:
            probes_checked.append(
                {
                    "point": serial_point,
                    "skipped": True,
                    "reason": f"missing values for {missing}",
                }
            )
            continue

        cval, err = _eval_numeric_point(simplified, subs_point)
        if err is not None or cval is None:
            probes_checked.append(
                {"point": serial_point, "skipped": True, "reason": err or "non-finite"}
            )
            continue

        valid_probe_count += 1
        abs_val = abs(cval)
        entry: dict[str, Any] = {
            "point": serial_point,
            "value": _format_complex(cval),
            "abs_value": abs_val,
            "zero_within_tol": abs_val <= tol,
        }
        probes_checked.append(entry)

        if abs_val > tol:
            return {
                "expression": expr_str,
                "verdict": VERDICT_REFUTED,
                "simplified": str(simplified),
                "assumptions": norm_assumptions,
                "free_symbols": [s.name for s in free_syms],
                "tol": tol,
                "method": "numeric_probe",
                "hint": f"counterexample found at {serial_point}: residual = {_format_complex(cval)}",
                "suggested_assumptions": None,
                "counterexample": {
                    "point": serial_point,
                    "value": _format_complex(cval),
                    "abs_value": abs_val,
                },
                "probes_checked": probes_checked,
            }

    suggested = _suggest_missing_assumptions(simplified, free_syms, norm_assumptions)
    if valid_probe_count == 0 and free_syms:
        hint = (
            "no valid numeric probes could be evaluated; "
            "symbolic residual could not be proven zero"
        )
        if suggested:
            hint = _format_assumption_hint(suggested, "unprobed domain").replace(
                "probes agree on unprobed domain",
                "no valid numeric probes evaluated",
            )
    else:
        hint = _format_assumption_hint(suggested, domain_label)

    return {
        "expression": expr_str,
        "verdict": VERDICT_UNDECIDED,
        "simplified": str(simplified),
        "assumptions": norm_assumptions,
        "free_symbols": [s.name for s in free_syms],
        "tol": tol,
        "method": "domain_probe_agreement" if valid_probe_count > 0 else "symbolic_inconclusive",
        "hint": hint,
        "suggested_assumptions": suggested,
        "counterexample": None,
        "probes_checked": probes_checked,
    }
