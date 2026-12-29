#!/usr/bin/env python3
"""Reusable stdlib comparator for coupled 2D reinforced-concrete tie FE results.

Compares step-by-step or full-history FE results against the independent
analytical reference `reinforced/validation/tie2d_reference/reference.json`
without loosening any reference tolerance.

Uses only the Python standard library and never imports any solver or oracle.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any

DEFAULT_REFERENCE_PATH = (
    Path(__file__).resolve().parent.parent / "tie2d_reference" / "reference.json"
)

SUPPORTED_LAWS = (
    "elastic_concrete_ep_steel",
    "mazars_tension_concrete_ep_steel",
)

SUPPORTED_FORMULATIONS = (
    "local_net_volume",
    "uniform_smeared_net",
)

FORMULATION_AUDIT_KEYS = {
    "local_net_volume": "formulation_1_local_net_volume",
    "uniform_smeared_net": "formulation_2_uniform_smeared_net",
}

SUPPORTED_TANGENT_MODES = (
    "analytical",
    "fd_f64",
    "secant",
)

MAX_REFERENCE_TOLERANCES: dict[str, float] = {
    "displacement_rel": 1e-12,
    "displacement_abs_m": 1e-15,
    "reaction_rel": 1e-12,
    "reaction_abs_N": 1e-9,
    "tangent_analytical_rel": 1e-11,
    "tangent_fd_f64_rel": 1e-8,
    "energy_and_dissipation_rel": 1e-12,
    "energy_and_dissipation_abs_J": 1e-12,
    "free_nodal_residual_rel_to_reaction": 1e-12,
}

REQUIRED_TOLERANCE_KEYS = tuple(MAX_REFERENCE_TOLERANCES.keys())

ELASTIC_AUDIT_LAW = "elastic_concrete_ep_steel"
ELASTIC_AUDIT_STEP = 3
MAZARS_AUDIT_LAW = "mazars_tension_concrete_ep_steel"
MAZARS_AUDIT_STEP = 2

MANDATORY_RIGHT_REACTION_STEPS: dict[str, tuple[int, ...]] = {
    ELASTIC_AUDIT_LAW: (ELASTIC_AUDIT_STEP,),
    MAZARS_AUDIT_LAW: (MAZARS_AUDIT_STEP,),
}


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single quantitative or structural check."""

    name: str
    passed: bool
    message: str
    actual: Any = None
    expected: Any = None
    abs_error: float | None = None
    rel_error: float | None = None
    tolerance: float | None = None


@dataclass(frozen=True)
class StepComparison:
    """Comparison outcome for a single loading step."""

    law: str
    formulation: str
    step: int | None
    tangent_mode: str
    passed: bool
    checks: tuple[CheckResult, ...] = field(default_factory=tuple)

    @property
    def failures(self) -> tuple[CheckResult, ...]:
        return tuple(c for c in self.checks if not c.passed)

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_for_json(
            {
                "law": self.law,
                "formulation": self.formulation,
                "step": self.step,
                "tangent_mode": self.tangent_mode,
                "passed": self.passed,
                "check_count": len(self.checks),
                "failure_count": len(self.failures),
                "failures": [asdict(c) for c in self.failures],
            }
        )


@dataclass(frozen=True)
class HistoryComparison:
    """Comparison outcome for a full loading history."""

    law: str
    formulation: str
    tangent_mode: str
    passed: bool
    history_checks: tuple[CheckResult, ...] = field(default_factory=tuple)
    steps: tuple[StepComparison, ...] = field(default_factory=tuple)

    @property
    def failures(self) -> tuple[CheckResult, ...]:
        out: list[CheckResult] = [c for c in self.history_checks if not c.passed]
        for s in self.steps:
            out.extend(s.failures)
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_for_json(
            {
                "law": self.law,
                "formulation": self.formulation,
                "tangent_mode": self.tangent_mode,
                "passed": self.passed,
                "history_failures": [asdict(c) for c in self.history_checks if not c.passed],
                "step_count": len(self.steps),
                "steps": [s.to_dict() for s in self.steps],
            }
        )


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except OverflowError:
        return None
    if not math.isfinite(fval):
        return None
    return fval


def _sanitize_for_json(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        return value
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(v) for v in value]
    return value


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _load_json_strict(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh, object_pairs_hook=_reject_duplicate_keys)


def _requires_right_nodal_reactions(law: str, step_index: int | None) -> bool:
    return step_index in MANDATORY_RIGHT_REACTION_STEPS.get(law, ())


def _validate_reference_tolerances(reference: Mapping[str, Any]) -> None:
    tols = reference.get("tolerances")
    if not isinstance(tols, Mapping):
        raise ValueError("Reference missing required object section 'tolerances'")
    for key, max_val in MAX_REFERENCE_TOLERANCES.items():
        val = _as_finite_float(tols.get(key))
        if val is None or val <= 0.0:
            raise ValueError(f"Invalid reference tolerance {key!r}: {tols.get(key)!r}")
        if val > max_val:
            raise ValueError(
                f"Reference tolerance {key!r}={val} exceeds strict reference bound {max_val}"
            )


def _combined_tol(expected: float, rel_tol: float, abs_tol: float) -> float:
    return max(abs_tol, rel_tol * abs(expected))


def _check_close(
    name: str,
    actual_raw: Any,
    expected: float,
    *,
    rel_tol: float,
    abs_tol: float,
    non_negative: bool = False,
    unit: str = "",
) -> CheckResult:
    actual = _as_finite_float(actual_raw)
    if actual is None:
        return CheckResult(
            name=name,
            passed=False,
            message=f"{name}: missing or non-finite numeric value ({actual_raw!r})",
            actual=actual_raw,
            expected=expected,
        )
    if non_negative and actual < 0.0:
        return CheckResult(
            name=name,
            passed=False,
            message=f"{name}: must be >= 0, got {actual}{(' ' + unit) if unit else ''}",
            actual=actual,
            expected=expected,
        )
    tol = _combined_tol(expected, rel_tol, abs_tol)
    abs_err = abs(actual - expected)
    rel_err: float | None = (
        abs_err / abs(expected) if expected != 0.0 else (0.0 if abs_err == 0.0 else None)
    )
    passed = abs_err <= tol
    suffix = f" {unit}" if unit else ""
    if passed:
        msg = f"{name}: ok (err={abs_err:.3e}{suffix} <= tol={tol:.3e}{suffix})"
    else:
        msg = (
            f"{name}: actual={actual:.16g}{suffix} != expected={expected:.16g}{suffix} "
            f"(abs_err={abs_err:.3e}{suffix} > tol={tol:.3e}{suffix})"
        )
    return CheckResult(
        name=name,
        passed=passed,
        message=msg,
        actual=actual,
        expected=expected,
        abs_error=abs_err,
        rel_error=rel_err,
        tolerance=tol,
    )


def _check_missing(name: str, reason: str) -> CheckResult:
    return CheckResult(name=name, passed=False, message=f"{name}: {reason}")


def load_reference(path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate the analytical reference JSON."""
    ref_path = Path(path) if path is not None else DEFAULT_REFERENCE_PATH
    data = _load_json_strict(ref_path)
    if not isinstance(data, dict):
        raise ValueError(f"Reference root must be a JSON object: {ref_path}")
    if not _is_strict_int(data.get("schema_version")) or data.get("schema_version") != 1:
        raise ValueError(f"Unsupported reference schema_version: {data.get('schema_version')!r}")

    for section in ("geometry", "tolerances", "histories", "discrete_equilibrium_audit_at_elastic_step_3"):
        if not isinstance(data.get(section), dict):
            raise ValueError(f"Reference missing required object section {section!r}")

    _validate_reference_tolerances(data)

    if ref_path != DEFAULT_REFERENCE_PATH:
        canonical = load_reference()
        if json.dumps(data, sort_keys=True, allow_nan=False) != json.dumps(canonical, sort_keys=True):
            raise ValueError("Reference must match the complete canonical tie2d_reference data")

    histories = data["histories"]
    for law in SUPPORTED_LAWS:
        hist = histories.get(law)
        if not isinstance(hist, dict) or not isinstance(hist.get("steps"), list) or not hist["steps"]:
            raise ValueError(f"Reference missing valid history {law!r}")

    audit = data["discrete_equilibrium_audit_at_elastic_step_3"]
    for formulation, audit_key in FORMULATION_AUDIT_KEYS.items():
        entry = audit.get(audit_key)
        if not isinstance(entry, dict) or not isinstance(entry.get("right_nodal_reactions_N"), list):
            raise ValueError(f"Reference missing audit reactions for formulation {formulation!r}")

    return data


def expected_mesh_nodes(reference: Mapping[str, Any]) -> list[tuple[float, float]]:
    """Return the exact 20 structured-mesh node coordinates in row-major order."""
    geom = reference["geometry"]
    nx = int(geom["nx"])
    ny = int(geom["ny"])
    hx = float(geom["hx_m"])
    hy = float(geom["hy_m"])
    nodes: list[tuple[float, float]] = []
    for iy in range(ny + 1):
        y_m = iy * hy
        for ix in range(nx + 1):
            x_m = ix * hx
            nodes.append((x_m, y_m))
    expected_count = int(geom["node_count"])
    if len(nodes) != expected_count:
        raise ValueError(f"Reference geometry inconsistency: {len(nodes)} != {expected_count}")
    return nodes


def expected_right_nodal_reactions(
    reference: Mapping[str, Any],
    law: str,
    formulation: str,
    step_index: int,
) -> list[dict[str, float | int]]:
    """Return expected nodal reactions on the right boundary x = L for a given step.

    For `elastic_concrete_ep_steel` step 3, returns the exact tabulated audit entries
    from `reference.json`. For any other step, derives them from the reference geometry
    and the step's reference concrete stress and steel axial force.
    """
    if law not in SUPPORTED_LAWS:
        raise ValueError(f"Unsupported law {law!r}; expected one of {SUPPORTED_LAWS}")
    if formulation not in SUPPORTED_FORMULATIONS:
        raise ValueError(
            f"Unsupported formulation {formulation!r}; expected one of {SUPPORTED_FORMULATIONS}"
        )

    if law == ELASTIC_AUDIT_LAW and step_index == ELASTIC_AUDIT_STEP:
        audit_key = FORMULATION_AUDIT_KEYS[formulation]
        audit_rows = reference["discrete_equilibrium_audit_at_elastic_step_3"][audit_key][
            "right_nodal_reactions_N"
        ]
        return [
            {
                "node": int(row["node"]),
                "y_m": float(row["y_m"]),
                "Rx_N": float(row["Rx_N"]),
                "Rx_concrete_N": float(row["Rx_concrete_N"]),
                "Rx_steel_N": float(row["Rx_steel_N"]),
            }
            for row in audit_rows
        ]

    geom = reference["geometry"]
    nx = int(geom["nx"])
    ny = int(geom["ny"])
    if ny != 3:
        raise ValueError(f"Expected ny=3 structured tie mesh, got ny={ny}")
    hy = float(geom["hy_m"])
    t_out = float(geom["t_concrete_outer_strips_m"])
    t_mid = float(geom["t_concrete_center_strip_local_net_m"])
    t_uni = float(geom["t_concrete_uniform_smeared_net_m"])

    ref_step = reference["histories"][law]["steps"][step_index]
    sigma_c = float(ref_step["concrete"]["stress_Pa"])
    steel_force = float(ref_step["steel"]["force_N"])

    if formulation == "local_net_volume":
        strip_t = (t_out, t_mid, t_out)
    else:
        strip_t = (t_uni, t_uni, t_uni)

    rows: list[dict[str, float | int]] = []
    stride = nx + 1
    for iy in range(ny + 1):
        node_id = (iy + 1) * stride - 1
        y_m = iy * hy
        if iy == 0:
            t_contrib = 0.5 * hy * strip_t[0]
            rx_s = 0.0
        elif iy == ny:
            t_contrib = 0.5 * hy * strip_t[ny - 1]
            rx_s = 0.0
        else:
            t_contrib = 0.5 * hy * (strip_t[iy - 1] + strip_t[iy])
            rx_s = 0.5 * steel_force
        rx_c = t_contrib * sigma_c
        rows.append(
            {
                "node": node_id,
                "y_m": y_m,
                "Rx_N": rx_c + rx_s,
                "Rx_concrete_N": rx_c,
                "Rx_steel_N": rx_s,
            }
        )
    return rows


def _check_nodal_field(
    checks: list[CheckResult],
    step_result: Mapping[str, Any],
    reference: Mapping[str, Any],
    ref_step: Mapping[str, Any],
) -> None:
    tols = reference["tolerances"]
    disp_rel = float(tols["displacement_rel"])
    disp_abs = float(tols["displacement_abs_m"])
    strain = float(ref_step["strain"])
    expected_nodes = expected_mesh_nodes(reference)

    nodes_raw = step_result.get("nodes")
    if not isinstance(nodes_raw, Sequence) or isinstance(nodes_raw, (str, bytes)):
        checks.append(_check_missing("nodes", "required list of 20 nodal records is missing"))
        return

    if len(nodes_raw) != len(expected_nodes):
        checks.append(
            CheckResult(
                name="nodes.count",
                passed=False,
                message=f"nodes.count: expected {len(expected_nodes)} nodes, got {len(nodes_raw)}",
                actual=len(nodes_raw),
                expected=len(expected_nodes),
            )
        )
        return

    checks.append(
        CheckResult(
            name="nodes.count",
            passed=True,
            message=f"nodes.count: ok ({len(nodes_raw)} nodes)",
            actual=len(nodes_raw),
            expected=len(expected_nodes),
        )
    )

    max_coord_err = 0.0
    max_ux_err = 0.0
    max_uy_err = 0.0
    coord_failures = 0
    order_failures = 0
    disp_failures = 0

    for idx, (exp_x, exp_y) in enumerate(expected_nodes):
        rec = nodes_raw[idx]
        if not isinstance(rec, Mapping):
            checks.append(_check_missing(f"nodes[{idx}]", "node entry must be a mapping"))
            order_failures += 1
            continue

        node_id = rec.get("node")
        if not _is_strict_int(node_id) or node_id != idx:
            checks.append(
                CheckResult(
                    name=f"nodes[{idx}].node",
                    passed=False,
                    message=f"nodes[{idx}].node: expected node id {idx} in row-major order, got {node_id!r}",
                    actual=node_id,
                    expected=idx,
                )
            )
            order_failures += 1

        cx = _check_close(
            f"nodes[{idx}].x_m", rec.get("x_m"), exp_x, rel_tol=disp_rel, abs_tol=disp_abs, unit="m"
        )
        cy = _check_close(
            f"nodes[{idx}].y_m", rec.get("y_m"), exp_y, rel_tol=disp_rel, abs_tol=disp_abs, unit="m"
        )
        if not cx.passed:
            checks.append(cx)
            coord_failures += 1
        elif cx.abs_error is not None:
            max_coord_err = max(max_coord_err, cx.abs_error)

        if not cy.passed:
            checks.append(cy)
            coord_failures += 1
        elif cy.abs_error is not None:
            max_coord_err = max(max_coord_err, cy.abs_error)

        exp_ux = strain * exp_x
        cux = _check_close(
            f"nodes[{idx}].ux_m", rec.get("ux_m"), exp_ux, rel_tol=disp_rel, abs_tol=disp_abs, unit="m"
        )
        cuy = _check_close(
            f"nodes[{idx}].uy_m", rec.get("uy_m"), 0.0, rel_tol=disp_rel, abs_tol=disp_abs, unit="m"
        )
        if not cux.passed:
            checks.append(cux)
            disp_failures += 1
        elif cux.abs_error is not None:
            max_ux_err = max(max_ux_err, cux.abs_error)

        if not cuy.passed:
            checks.append(cuy)
            disp_failures += 1
        elif cuy.abs_error is not None:
            max_uy_err = max(max_uy_err, cuy.abs_error)

    if order_failures == 0:
        checks.append(
            CheckResult(
                name="nodes.order",
                passed=True,
                message="nodes.order: ok (0..19 in row-major order)",
            )
        )
    if coord_failures == 0:
        checks.append(
            CheckResult(
                name="nodes.coordinates",
                passed=True,
                message=f"nodes.coordinates: ok (max_err={max_coord_err:.3e} m)",
                abs_error=max_coord_err,
            )
        )
    if disp_failures == 0:
        checks.append(
            CheckResult(
                name="nodes.affine_field",
                passed=True,
                message=(
                    f"nodes.affine_field: ok (max_ux_err={max_ux_err:.3e} m, "
                    f"max_uy_err={max_uy_err:.3e} m)"
                ),
                abs_error=max(max_ux_err, max_uy_err),
            )
        )


def _check_right_nodal_reactions(
    checks: list[CheckResult],
    step_result: Mapping[str, Any],
    reference: Mapping[str, Any],
    law: str,
    formulation: str,
    step_index: int,
    required: bool,
) -> None:
    if "right_nodal_reactions_N" not in step_result:
        if required:
            checks.append(
                _check_missing(
                    "right_nodal_reactions_N",
                    f"required for {law} step {step_index} ({formulation})",
                )
            )
        return

    raw = step_result["right_nodal_reactions_N"]
    if raw is None:
        checks.append(_check_missing("right_nodal_reactions_N", "explicit null is not allowed"))
        return

    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        checks.append(
            _check_missing("right_nodal_reactions_N", "must be a list of 4 right-edge nodal reactions")
        )
        return

    expected_rows = expected_right_nodal_reactions(reference, law, formulation, step_index)
    if len(raw) != len(expected_rows):
        checks.append(
            CheckResult(
                name="right_nodal_reactions_N.count",
                passed=False,
                message=(
                    f"right_nodal_reactions_N.count: expected {len(expected_rows)}, got {len(raw)}"
                ),
                actual=len(raw),
                expected=len(expected_rows),
            )
        )
        return

    tols = reference["tolerances"]
    disp_rel = float(tols["displacement_rel"])
    disp_abs = float(tols["displacement_abs_m"])
    rx_rel = float(tols["reaction_rel"])
    rx_abs = float(tols["reaction_abs_N"])
    geom = reference["geometry"]
    h_m = float(geom["H_m"])
    y_mid = 0.5 * h_m

    rx_sum = 0.0
    moment = 0.0
    all_finite = True

    for idx, exp in enumerate(expected_rows):
        rec = raw[idx]
        if not isinstance(rec, Mapping):
            checks.append(_check_missing(f"right_nodal_reactions_N[{idx}]", "must be a mapping"))
            all_finite = False
            continue

        node_id = rec.get("node")
        if not _is_strict_int(node_id) or node_id != exp["node"]:
            checks.append(
                CheckResult(
                    name=f"right_nodal_reactions_N[{idx}].node",
                    passed=False,
                    message=(
                        f"right_nodal_reactions_N[{idx}].node: expected {exp['node']}, got {node_id!r}"
                    ),
                    actual=node_id,
                    expected=exp["node"],
                )
            )

        checks.append(
            _check_close(
                f"right_nodal_reactions_N[{idx}].y_m",
                rec.get("y_m"),
                float(exp["y_m"]),
                rel_tol=disp_rel,
                abs_tol=disp_abs,
                unit="m",
            )
        )

        c_rx = _check_close(
            f"right_nodal_reactions_N[{idx}].Rx_N",
            rec.get("Rx_N"),
            float(exp["Rx_N"]),
            rel_tol=rx_rel,
            abs_tol=rx_abs,
            unit="N",
        )
        checks.append(c_rx)

        rx_val = _as_finite_float(rec.get("Rx_N"))
        if rx_val is None:
            all_finite = False
        else:
            rx_sum += rx_val
            moment += (float(exp["y_m"]) - y_mid) * rx_val

        if "Rx_concrete_N" in rec:
            checks.append(
                _check_close(
                    f"right_nodal_reactions_N[{idx}].Rx_concrete_N",
                    rec.get("Rx_concrete_N"),
                    float(exp["Rx_concrete_N"]),
                    rel_tol=rx_rel,
                    abs_tol=rx_abs,
                    unit="N",
                )
            )
        if "Rx_steel_N" in rec:
            checks.append(
                _check_close(
                    f"right_nodal_reactions_N[{idx}].Rx_steel_N",
                    rec.get("Rx_steel_N"),
                    float(exp["Rx_steel_N"]),
                    rel_tol=rx_rel,
                    abs_tol=rx_abs,
                    unit="N",
                )
            )

    if all_finite:
        ref_rx_total = float(reference["histories"][law]["steps"][step_index]["global"]["reaction_right_N"])
        checks.append(
            _check_close(
                "right_nodal_reactions_N.sum",
                rx_sum,
                ref_rx_total,
                rel_tol=rx_rel,
                abs_tol=rx_abs,
                unit="N",
            )
        )
        moment_tol = max(rx_abs * h_m, rx_rel * abs(ref_rx_total) * h_m)
        moment_ok = abs(moment) <= moment_tol
        checks.append(
            CheckResult(
                name="right_nodal_reactions_N.moment_about_mid_Nm",
                passed=moment_ok,
                message=(
                    f"right_nodal_reactions_N.moment_about_mid_Nm: "
                    f"{'ok' if moment_ok else 'failed'} (|M|={abs(moment):.3e} N*m "
                    f"{'<=' if moment_ok else '>'} tol={moment_tol:.3e} N*m)"
                ),
                actual=moment,
                expected=0.0,
                abs_error=abs(moment),
                tolerance=moment_tol,
            )
        )


def _check_free_residual(
    checks: list[CheckResult],
    step_result: Mapping[str, Any],
    reference: Mapping[str, Any],
    ref_step: Mapping[str, Any],
) -> None:
    tols = reference["tolerances"]
    rel_limit = float(tols["free_nodal_residual_rel_to_reaction"])
    ref_rx = abs(float(ref_step["global"]["reaction_right_N"]))
    scale = max(ref_rx, 1.0)
    limit_N = rel_limit * scale

    parsed: dict[str, float] = {}
    for key, required in (
        ("max_free_residual_N", True),
        ("max_free_residual_x_N", False),
        ("max_free_residual_y_N", False),
    ):
        if key not in step_result:
            if required:
                checks.append(_check_missing(key, "required normalized free nodal residual is missing"))
            continue
        val = _as_finite_float(step_result.get(key))
        if val is None:
            checks.append(
                CheckResult(
                    name=key,
                    passed=False,
                    message=f"{key}: non-finite or invalid numeric value ({step_result.get(key)!r})",
                    actual=step_result.get(key),
                )
            )
            continue
        if val < 0.0:
            checks.append(
                CheckResult(
                    name=key,
                    passed=False,
                    message=f"{key}: residual norm must be >= 0, got {val}",
                    actual=val,
                    expected=0.0,
                    tolerance=limit_N,
                )
            )
            continue
        parsed[key] = val
        norm_val = val / scale
        passed = norm_val <= rel_limit
        checks.append(
            CheckResult(
                name=key,
                passed=passed,
                message=(
                    f"{key}: {'ok' if passed else 'exceeds limit'} "
                    f"(normalized={norm_val:.3e} {'<=' if passed else '>'} {rel_limit:.3e}, "
                    f"abs={val:.3e} N, scale={scale:.3e} N)"
                ),
                actual=val,
                expected=0.0,
                abs_error=val,
                rel_error=norm_val,
                tolerance=limit_N,
            )
        )

    if "max_free_residual_N" in parsed:
        val_tot = parsed["max_free_residual_N"]
        for comp_key in ("max_free_residual_x_N", "max_free_residual_y_N"):
            if comp_key in parsed and val_tot < parsed[comp_key]:
                checks.append(
                    CheckResult(
                        name=f"max_free_residual_N.consistency_{comp_key}",
                        passed=False,
                        message=(
                            f"max_free_residual_N ({val_tot:.3e} N) < {comp_key} "
                            f"({parsed[comp_key]:.3e} N)"
                        ),
                        actual=val_tot,
                        expected=parsed[comp_key],
                    )
                )
        if "max_free_residual_x_N" in parsed and "max_free_residual_y_N" in parsed:
            comp_max = max(parsed["max_free_residual_x_N"], parsed["max_free_residual_y_N"])
            comp_tol = max(1e-30, 1e-12 * comp_max)
            if abs(val_tot - comp_max) > comp_tol:
                checks.append(
                    CheckResult(
                        name="max_free_residual_N.consistency_components",
                        passed=False,
                        message=(
                            f"max_free_residual_N ({val_tot:.3e} N) != "
                            f"max(x, y) ({comp_max:.3e} N)"
                        ),
                        actual=val_tot,
                        expected=comp_max,
                        abs_error=abs(val_tot - comp_max),
                        tolerance=comp_tol,
                    )
                )


def _check_tangent_and_secant(
    checks: list[CheckResult],
    step_result: Mapping[str, Any],
    reference: Mapping[str, Any],
    ref_step: Mapping[str, Any],
    tangent_mode: str,
) -> None:
    tols = reference["tolerances"]
    ref_global = ref_step["global"]
    tan_analytical_rel = float(tols["tangent_analytical_rel"])
    tan_fd_rel = float(tols["tangent_fd_f64_rel"])

    if tangent_mode == "analytical":
        checks.append(
            _check_close(
                "tangent_N_per_m",
                step_result.get("tangent_N_per_m"),
                float(ref_global["tangent_N_per_m"]),
                rel_tol=tan_analytical_rel,
                abs_tol=0.0,
                unit="N/m",
            )
        )
        if "secant_N_per_m" in step_result:
            checks.append(
                _check_close(
                    "secant_N_per_m",
                    step_result.get("secant_N_per_m"),
                    float(ref_global["secant_N_per_m"]),
                    rel_tol=tan_analytical_rel,
                    abs_tol=0.0,
                    unit="N/m",
                )
            )
    elif tangent_mode == "fd_f64":
        checks.append(
            _check_close(
                "tangent_N_per_m",
                step_result.get("tangent_N_per_m"),
                float(ref_global["tangent_N_per_m"]),
                rel_tol=tan_fd_rel,
                abs_tol=0.0,
                unit="N/m",
            )
        )
        if "secant_N_per_m" in step_result:
            checks.append(
                _check_close(
                    "secant_N_per_m",
                    step_result.get("secant_N_per_m"),
                    float(ref_global["secant_N_per_m"]),
                    rel_tol=tan_analytical_rel,
                    abs_tol=0.0,
                    unit="N/m",
                )
            )
    elif tangent_mode == "secant":
        checks.append(
            _check_close(
                "secant_N_per_m",
                step_result.get("secant_N_per_m"),
                float(ref_global["secant_N_per_m"]),
                rel_tol=tan_analytical_rel,
                abs_tol=0.0,
                unit="N/m",
            )
        )
        if "tangent_N_per_m" in step_result:
            checks.append(
                _check_close(
                    "tangent_N_per_m",
                    step_result.get("tangent_N_per_m"),
                    float(ref_global["tangent_N_per_m"]),
                    rel_tol=tan_analytical_rel,
                    abs_tol=0.0,
                    unit="N/m",
                )
            )


def _check_concrete_and_steel_states_and_energy(
    checks: list[CheckResult],
    step_result: Mapping[str, Any],
    reference: Mapping[str, Any],
    ref_step: Mapping[str, Any],
    tangent_mode: str,
) -> None:
    tols = reference["tolerances"]
    geom = reference["geometry"]
    disp_rel = float(tols["displacement_rel"])
    disp_abs = float(tols["displacement_abs_m"])
    rx_rel = float(tols["reaction_rel"])
    rx_abs = float(tols["reaction_abs_N"])
    en_rel = float(tols["energy_and_dissipation_rel"])
    en_abs = float(tols["energy_and_dissipation_abs_J"])
    tan_analytical_rel = float(tols["tangent_analytical_rel"])

    concrete_stress_abs = rx_abs / float(geom["Ac_net_m2"])
    steel_stress_abs = rx_abs / float(geom["As_m2"])

    ref_c = ref_step["concrete"]
    ref_s = ref_step["steel"]
    ref_g = ref_step["global"]

    c_raw = step_result.get("concrete")
    if not isinstance(c_raw, Mapping):
        checks.append(_check_missing("concrete", "required concrete state object is missing"))
        u_c = None
        phi_c = None
    else:
        c_regime = c_raw.get("regime")
        checks.append(
            CheckResult(
                name="concrete.regime",
                passed=isinstance(c_regime, str) and c_regime == ref_c["regime"],
                message=(
                    f"concrete.regime: ok ({c_regime!r})"
                    if isinstance(c_regime, str) and c_regime == ref_c["regime"]
                    else f"concrete.regime: actual={c_regime!r} != expected={ref_c['regime']!r}"
                ),
                actual=c_regime,
                expected=ref_c["regime"],
            )
        )
        checks.append(
            _check_close(
                "concrete.kappa",
                c_raw.get("kappa"),
                float(ref_c["kappa"]),
                rel_tol=disp_rel,
                abs_tol=disp_abs,
                non_negative=True,
            )
        )
        dmg_check = _check_close(
            "concrete.damage",
            c_raw.get("damage"),
            float(ref_c["damage"]),
            rel_tol=disp_rel,
            abs_tol=disp_abs,
            non_negative=True,
        )
        if dmg_check.passed and dmg_check.actual is not None and dmg_check.actual > 1.0:
            dmg_check = CheckResult(
                name="concrete.damage",
                passed=False,
                message=f"concrete.damage: must be <= 1, got {dmg_check.actual}",
                actual=dmg_check.actual,
                expected=float(ref_c["damage"]),
            )
        checks.append(dmg_check)
        checks.append(
            _check_close(
                "concrete.stress_Pa",
                c_raw.get("stress_Pa"),
                float(ref_c["stress_Pa"]),
                rel_tol=rx_rel,
                abs_tol=concrete_stress_abs,
                unit="Pa",
            )
        )
        checks.append(
            _check_close(
                "concrete.stored_energy_J",
                c_raw.get("stored_energy_J"),
                float(ref_c["stored_energy_J"]),
                rel_tol=en_rel,
                abs_tol=en_abs,
                non_negative=True,
                unit="J",
            )
        )
        checks.append(
            _check_close(
                "concrete.dissipation_cum_J",
                c_raw.get("dissipation_cum_J"),
                float(ref_c["dissipation_cum_J"]),
                rel_tol=en_rel,
                abs_tol=en_abs,
                non_negative=True,
                unit="J",
            )
        )
        if "force_N" in c_raw:
            checks.append(
                _check_close(
                    "concrete.force_N",
                    c_raw.get("force_N"),
                    float(ref_c["force_N"]),
                    rel_tol=rx_rel,
                    abs_tol=rx_abs,
                    unit="N",
                )
            )
        if "dissipation_step_J" in c_raw:
            checks.append(
                _check_close(
                    "concrete.dissipation_step_J",
                    c_raw.get("dissipation_step_J"),
                    float(ref_c["dissipation_step_J"]),
                    rel_tol=en_rel,
                    abs_tol=en_abs,
                    non_negative=True,
                    unit="J",
                )
            )
        if "tangent_Pa" in c_raw:
            checks.append(
                _check_close(
                    "concrete.tangent_Pa",
                    c_raw.get("tangent_Pa"),
                    float(ref_c["tangent_Pa"]),
                    rel_tol=tan_analytical_rel,
                    abs_tol=0.0,
                    unit="Pa",
                )
            )
        if "secant_Pa" in c_raw:
            checks.append(
                _check_close(
                    "concrete.secant_Pa",
                    c_raw.get("secant_Pa"),
                    float(ref_c["secant_Pa"]),
                    rel_tol=tan_analytical_rel,
                    abs_tol=0.0,
                    unit="Pa",
                )
            )
        u_c = _as_finite_float(c_raw.get("stored_energy_J"))
        phi_c = _as_finite_float(c_raw.get("dissipation_cum_J"))

    s_raw = step_result.get("steel")
    if not isinstance(s_raw, Mapping):
        checks.append(_check_missing("steel", "required steel state object is missing"))
        u_s = None
        phi_s = None
    else:
        s_regime = s_raw.get("regime")
        checks.append(
            CheckResult(
                name="steel.regime",
                passed=isinstance(s_regime, str) and s_regime == ref_s["regime"],
                message=(
                    f"steel.regime: ok ({s_regime!r})"
                    if isinstance(s_regime, str) and s_regime == ref_s["regime"]
                    else f"steel.regime: actual={s_regime!r} != expected={ref_s['regime']!r}"
                ),
                actual=s_regime,
                expected=ref_s["regime"],
            )
        )
        checks.append(
            _check_close(
                "steel.stress_Pa",
                s_raw.get("stress_Pa"),
                float(ref_s["stress_Pa"]),
                rel_tol=rx_rel,
                abs_tol=steel_stress_abs,
                unit="Pa",
            )
        )
        checks.append(
            _check_close(
                "steel.plastic_strain",
                s_raw.get("plastic_strain"),
                float(ref_s["plastic_strain"]),
                rel_tol=disp_rel,
                abs_tol=disp_abs,
            )
        )
        checks.append(
            _check_close(
                "steel.alpha",
                s_raw.get("alpha"),
                float(ref_s["alpha"]),
                rel_tol=disp_rel,
                abs_tol=disp_abs,
                non_negative=True,
            )
        )
        checks.append(
            _check_close(
                "steel.stored_energy_J",
                s_raw.get("stored_energy_J"),
                float(ref_s["stored_energy_J"]),
                rel_tol=en_rel,
                abs_tol=en_abs,
                non_negative=True,
                unit="J",
            )
        )
        checks.append(
            _check_close(
                "steel.dissipation_cum_J",
                s_raw.get("dissipation_cum_J"),
                float(ref_s["dissipation_cum_J"]),
                rel_tol=en_rel,
                abs_tol=en_abs,
                non_negative=True,
                unit="J",
            )
        )
        if "yield_Pa" in s_raw:
            checks.append(
                _check_close(
                    "steel.yield_Pa",
                    s_raw.get("yield_Pa"),
                    float(ref_s["yield_Pa"]),
                    rel_tol=rx_rel,
                    abs_tol=steel_stress_abs,
                    unit="Pa",
                )
            )
        if "force_N" in s_raw:
            checks.append(
                _check_close(
                    "steel.force_N",
                    s_raw.get("force_N"),
                    float(ref_s["force_N"]),
                    rel_tol=rx_rel,
                    abs_tol=rx_abs,
                    unit="N",
                )
            )
        if "dissipation_step_J" in s_raw:
            checks.append(
                _check_close(
                    "steel.dissipation_step_J",
                    s_raw.get("dissipation_step_J"),
                    float(ref_s["dissipation_step_J"]),
                    rel_tol=en_rel,
                    abs_tol=en_abs,
                    non_negative=True,
                    unit="J",
                )
            )
        if "tangent_Pa" in s_raw:
            checks.append(
                _check_close(
                    "steel.tangent_Pa",
                    s_raw.get("tangent_Pa"),
                    float(ref_s["tangent_Pa"]),
                    rel_tol=tan_analytical_rel,
                    abs_tol=0.0,
                    unit="Pa",
                )
            )
        u_s = _as_finite_float(s_raw.get("stored_energy_J"))
        phi_s = _as_finite_float(s_raw.get("dissipation_cum_J"))

    # Global energy & energy balance checks
    ref_u_tot = float(ref_g["stored_energy_J"])
    ref_phi_tot = float(ref_g["dissipation_cum_J"])
    ref_w_cum = float(ref_g["external_work_cum_exact_J"])

    if "stored_energy_J" in step_result:
        checks.append(
            _check_close(
                "stored_energy_J",
                step_result.get("stored_energy_J"),
                ref_u_tot,
                rel_tol=en_rel,
                abs_tol=en_abs,
                non_negative=True,
                unit="J",
            )
        )
    if "dissipation_cum_J" in step_result:
        checks.append(
            _check_close(
                "dissipation_cum_J",
                step_result.get("dissipation_cum_J"),
                ref_phi_tot,
                rel_tol=en_rel,
                abs_tol=en_abs,
                non_negative=True,
                unit="J",
            )
        )
    if "dissipation_step_J" in step_result:
        checks.append(
            _check_close(
                "dissipation_step_J",
                step_result.get("dissipation_step_J"),
                float(ref_g["dissipation_step_J"]),
                rel_tol=en_rel,
                abs_tol=en_abs,
                non_negative=True,
                unit="J",
            )
        )
    if "external_work_step_J" in step_result:
        checks.append(
            _check_close(
                "external_work_step_J",
                step_result.get("external_work_step_J"),
                float(ref_g["external_work_step_exact_J"]),
                rel_tol=en_rel,
                abs_tol=en_abs,
                unit="J",
            )
        )
    if "external_work_cum_J" in step_result:
        checks.append(
            _check_close(
                "external_work_cum_J",
                step_result.get("external_work_cum_J"),
                ref_w_cum,
                rel_tol=en_rel,
                abs_tol=en_abs,
                unit="J",
            )
        )

    if u_c is not None and u_s is not None and phi_c is not None and phi_s is not None:
        u_sum = u_c + u_s
        phi_sum = phi_c + phi_s
        checks.append(
            _check_close(
                "energy.total_stored_J",
                u_sum,
                ref_u_tot,
                rel_tol=en_rel,
                abs_tol=en_abs,
                unit="J",
            )
        )
        checks.append(
            _check_close(
                "energy.total_dissipation_cum_J",
                phi_sum,
                ref_phi_tot,
                rel_tol=en_rel,
                abs_tol=en_abs,
                unit="J",
            )
        )
        checks.append(
            _check_close(
                "energy.balance_vs_reference_work_J",
                u_sum + phi_sum,
                ref_w_cum,
                rel_tol=en_rel,
                abs_tol=en_abs,
                unit="J",
            )
        )
        if "stored_energy_J" in step_result:
            u_reported = _as_finite_float(step_result.get("stored_energy_J"))
            if u_reported is not None:
                checks.append(
                    _check_close(
                        "energy.stored_consistency_J",
                        u_reported - u_sum,
                        0.0,
                        rel_tol=0.0,
                        abs_tol=_combined_tol(ref_u_tot, en_rel, en_abs),
                        unit="J",
                    )
                )
        if "dissipation_cum_J" in step_result:
            phi_reported = _as_finite_float(step_result.get("dissipation_cum_J"))
            if phi_reported is not None:
                checks.append(
                    _check_close(
                        "energy.dissipation_consistency_J",
                        phi_reported - phi_sum,
                        0.0,
                        rel_tol=0.0,
                        abs_tol=_combined_tol(ref_phi_tot, en_rel, en_abs),
                        unit="J",
                    )
                )
        if "external_work_cum_J" in step_result:
            w_reported = _as_finite_float(step_result.get("external_work_cum_J"))
            if w_reported is not None:
                checks.append(
                    _check_close(
                        "energy.balance_vs_reported_work_J",
                        (u_sum + phi_sum) - w_reported,
                        0.0,
                        rel_tol=0.0,
                        abs_tol=_combined_tol(ref_w_cum, en_rel, en_abs),
                        unit="J",
                    )
                )


def compare_step(
    step_result: Mapping[str, Any],
    *,
    law: str,
    formulation: str,
    step_index: int | None = None,
    tangent_mode: str = "analytical",
    reference: Mapping[str, Any] | None = None,
    require_right_nodal_reactions: bool | None = None,
) -> StepComparison:
    """Compare a single FE step payload against `reference.json`."""
    ref = reference if reference is not None else load_reference()
    _validate_reference_tolerances(ref)
    checks: list[CheckResult] = []

    if law not in SUPPORTED_LAWS:
        checks.append(
            CheckResult(
                name="law",
                passed=False,
                message=f"law: unsupported law {law!r} (expected one of {SUPPORTED_LAWS})",
                actual=law,
            )
        )
        return StepComparison(
            law=law,
            formulation=formulation,
            step=step_index,
            tangent_mode=tangent_mode,
            passed=False,
            checks=tuple(checks),
        )

    if formulation not in SUPPORTED_FORMULATIONS:
        checks.append(
            CheckResult(
                name="formulation",
                passed=False,
                message=(
                    f"formulation: unsupported formulation {formulation!r} "
                    f"(expected one of {SUPPORTED_FORMULATIONS})"
                ),
                actual=formulation,
            )
        )
        return StepComparison(
            law=law,
            formulation=formulation,
            step=step_index,
            tangent_mode=tangent_mode,
            passed=False,
            checks=tuple(checks),
        )

    if tangent_mode not in SUPPORTED_TANGENT_MODES:
        checks.append(
            CheckResult(
                name="tangent_mode",
                passed=False,
                message=(
                    f"tangent_mode: unsupported mode {tangent_mode!r} "
                    f"(expected one of {SUPPORTED_TANGENT_MODES})"
                ),
                actual=tangent_mode,
            )
        )
        return StepComparison(
            law=law,
            formulation=formulation,
            step=step_index,
            tangent_mode=tangent_mode,
            passed=False,
            checks=tuple(checks),
        )

    if not isinstance(step_result, Mapping):
        checks.append(_check_missing("step_result", "step payload must be a mapping"))
        return StepComparison(
            law=law,
            formulation=formulation,
            step=step_index,
            tangent_mode=tangent_mode,
            passed=False,
            checks=tuple(checks),
        )

    for meta_key, expected_meta in (
        ("law", law),
        ("formulation", formulation),
        ("tangent_mode", tangent_mode),
    ):
        if meta_key in step_result:
            actual_meta = step_result[meta_key]
            if not isinstance(actual_meta, str) or actual_meta != expected_meta:
                checks.append(
                    CheckResult(
                        name=f"step.{meta_key}",
                        passed=False,
                        message=(
                            f"step.{meta_key}: step payload {meta_key}={actual_meta!r} "
                            f"contradicts expected {expected_meta!r}"
                        ),
                        actual=actual_meta,
                        expected=expected_meta,
                    )
                )

    if "schema_version" in step_result and (
        not _is_strict_int(step_result["schema_version"]) or step_result["schema_version"] != 1
    ):
        checks.append(_check_missing("step.schema_version", "expected version 1"))
    if step_result.get("converged", True) is not True:
        checks.append(_check_missing("step.converged", "expected true"))

    raw_step = step_result.get("step")
    if not _is_strict_int(raw_step):
        checks.append(
            CheckResult(
                name="step",
                passed=False,
                message=f"step: missing or non-integer step index ({raw_step!r})",
                actual=raw_step,
                expected=step_index,
            )
        )
        return StepComparison(
            law=law,
            formulation=formulation,
            step=step_index,
            tangent_mode=tangent_mode,
            passed=False,
            checks=tuple(checks),
        )

    resolved_step = raw_step if step_index is None else step_index
    if raw_step != resolved_step:
        checks.append(
            CheckResult(
                name="step",
                passed=False,
                message=f"step: payload step={raw_step} != expected step_index={resolved_step}",
                actual=raw_step,
                expected=resolved_step,
            )
        )
        return StepComparison(
            law=law,
            formulation=formulation,
            step=resolved_step,
            tangent_mode=tangent_mode,
            passed=False,
            checks=tuple(checks),
        )

    ref_steps = ref["histories"][law]["steps"]
    if not _is_strict_int(resolved_step) or resolved_step < 0 or resolved_step >= len(ref_steps):
        checks.append(
            CheckResult(
                name="step",
                passed=False,
                message=f"step: index {resolved_step} out of range 0..{len(ref_steps) - 1}",
                actual=resolved_step,
            )
        )
        return StepComparison(
            law=law,
            formulation=formulation,
            step=resolved_step,
            tangent_mode=tangent_mode,
            passed=False,
            checks=tuple(checks),
        )

    ref_step = ref_steps[resolved_step]
    tols = ref["tolerances"]
    disp_rel = float(tols["displacement_rel"])
    disp_abs = float(tols["displacement_abs_m"])
    rx_rel = float(tols["reaction_rel"])
    rx_abs = float(tols["reaction_abs_N"])

    # Prescribed displacement (and optional strain)
    checks.append(
        _check_close(
            "u_bar_m",
            step_result.get("u_bar_m"),
            float(ref_step["u_bar_m"]),
            rel_tol=disp_rel,
            abs_tol=disp_abs,
            unit="m",
        )
    )
    if "strain" in step_result:
        checks.append(
            _check_close(
                "strain",
                step_result.get("strain"),
                float(ref_step["strain"]),
                rel_tol=disp_rel,
                abs_tol=disp_abs,
            )
        )

    # Global reactions
    ref_g = ref_step["global"]
    checks.append(
        _check_close(
            "reaction_right_N",
            step_result.get("reaction_right_N"),
            float(ref_g["reaction_right_N"]),
            rel_tol=rx_rel,
            abs_tol=rx_abs,
            unit="N",
        )
    )
    checks.append(
        _check_close(
            "reaction_left_N",
            step_result.get("reaction_left_N"),
            float(ref_g["reaction_left_N"]),
            rel_tol=rx_rel,
            abs_tol=rx_abs,
            unit="N",
        )
    )
    checks.append(
        _check_close(
            "reaction_y_N",
            step_result.get("reaction_y_N"),
            float(ref_g["reaction_y_N"]),
            rel_tol=rx_rel,
            abs_tol=rx_abs,
            unit="N",
        )
    )

    # Affine nodal field (order, coordinates, ux, uy of all 20 nodes)
    _check_nodal_field(checks, step_result, ref, ref_step)

    # Right-edge nodal reaction distribution (mandatory at elastic step 3 & Mazars step 2)
    need_right_dist = (
        require_right_nodal_reactions
        if require_right_nodal_reactions is not None
        else _requires_right_nodal_reactions(law, resolved_step)
    )
    _check_right_nodal_reactions(
        checks, step_result, ref, law, formulation, resolved_step, required=need_right_dist
    )

    # Normalized free nodal residual
    _check_free_residual(checks, step_result, ref, ref_step)

    # Global tangent / secant
    _check_tangent_and_secant(checks, step_result, ref, ref_step, tangent_mode)

    # Concrete/steel constitutive states & energy balance
    _check_concrete_and_steel_states_and_energy(checks, step_result, ref, ref_step, tangent_mode)

    passed = all(c.passed for c in checks)
    return StepComparison(
        law=law,
        formulation=formulation,
        step=resolved_step,
        tangent_mode=tangent_mode,
        passed=passed,
        checks=tuple(checks),
    )


def compare_history(
    result: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    law: str | None = None,
    formulation: str | None = None,
    tangent_mode: str | None = None,
    reference: Mapping[str, Any] | None = None,
    require_right_nodal_reactions_all_steps: bool = False,
) -> HistoryComparison:
    """Compare a complete FE loading history against `reference.json`.

    Accepts either:
      - a history mapping `{"law", "formulation", "steps": [...], ...}`, or
      - a sequence of step mappings with explicit `law` and `formulation`.
    """
    ref = reference if reference is not None else load_reference()
    _validate_reference_tolerances(ref)
    history_checks: list[CheckResult] = []

    if isinstance(result, Mapping):
        if result.get("converged", True) is not True:
            history_checks.append(_check_missing("converged", "expected true"))
        if "schema_version" in result and (
            not _is_strict_int(result["schema_version"]) or result["schema_version"] != 1
        ):
            history_checks.append(
                CheckResult(
                    name="schema_version",
                    passed=False,
                    message=f"schema_version: expected 1, got {result['schema_version']!r}",
                    actual=result["schema_version"],
                    expected=1,
                )
            )
        has_law = "law" in result
        has_formulation = "formulation" in result
        has_tangent_mode = "tangent_mode" in result
        payload_law = result.get("law")
        payload_formulation = result.get("formulation")
        payload_tangent_mode = result.get("tangent_mode")

        if has_law and payload_law is None:
            history_checks.append(_check_missing("law", "explicit null is not allowed"))
        if has_formulation and payload_formulation is None:
            history_checks.append(_check_missing("formulation", "explicit null is not allowed"))
        if has_tangent_mode and payload_tangent_mode is None:
            history_checks.append(_check_missing("tangent_mode", "explicit null is not allowed"))

        resolved_law = law if law is not None else payload_law
        resolved_formulation = formulation if formulation is not None else payload_formulation
        resolved_tangent_mode = (
            tangent_mode
            if tangent_mode is not None
            else (payload_tangent_mode if has_tangent_mode else "analytical")
        )

        if law is not None and payload_law is not None and payload_law != law:
            history_checks.append(
                CheckResult(
                    name="law",
                    passed=False,
                    message=f"law: payload law={payload_law!r} != requested law={law!r}",
                    actual=payload_law,
                    expected=law,
                )
            )
        if (
            formulation is not None
            and payload_formulation is not None
            and payload_formulation != formulation
        ):
            history_checks.append(
                CheckResult(
                    name="formulation",
                    passed=False,
                    message=(
                        f"formulation: payload formulation={payload_formulation!r} "
                        f"!= requested formulation={formulation!r}"
                    ),
                    actual=payload_formulation,
                    expected=formulation,
                )
            )
        if (
            tangent_mode is not None
            and payload_tangent_mode is not None
            and payload_tangent_mode != tangent_mode
        ):
            history_checks.append(
                CheckResult(
                    name="tangent_mode",
                    passed=False,
                    message=(
                        f"tangent_mode: payload tangent_mode={payload_tangent_mode!r} "
                        f"!= requested tangent_mode={tangent_mode!r}"
                    ),
                    actual=payload_tangent_mode,
                    expected=tangent_mode,
                )
            )
        steps_raw = result.get("steps")
    elif isinstance(result, Sequence) and not isinstance(result, (str, bytes)):
        resolved_law = law
        resolved_formulation = formulation
        resolved_tangent_mode = tangent_mode if tangent_mode is not None else "analytical"
        steps_raw = result
    else:
        history_checks.append(
            _check_missing("result", "history payload must be a mapping or sequence of steps")
        )
        return HistoryComparison(
            law=str(law or ""),
            formulation=str(formulation or ""),
            tangent_mode=str(tangent_mode or "analytical"),
            passed=False,
            history_checks=tuple(history_checks),
        )

    if not isinstance(resolved_law, str) or resolved_law not in SUPPORTED_LAWS:
        history_checks.append(
            CheckResult(
                name="law",
                passed=False,
                message=f"law: unsupported or missing law {resolved_law!r} (expected one of {SUPPORTED_LAWS})",
                actual=resolved_law,
            )
        )
    if not isinstance(resolved_formulation, str) or resolved_formulation not in SUPPORTED_FORMULATIONS:
        history_checks.append(
            CheckResult(
                name="formulation",
                passed=False,
                message=(
                    f"formulation: unsupported or missing formulation {resolved_formulation!r} "
                    f"(expected one of {SUPPORTED_FORMULATIONS})"
                ),
                actual=resolved_formulation,
            )
        )
    if (
        not isinstance(resolved_tangent_mode, str)
        or resolved_tangent_mode not in SUPPORTED_TANGENT_MODES
    ):
        history_checks.append(
            CheckResult(
                name="tangent_mode",
                passed=False,
                message=(
                    f"tangent_mode: unsupported mode {resolved_tangent_mode!r} "
                    f"(expected one of {SUPPORTED_TANGENT_MODES})"
                ),
                actual=resolved_tangent_mode,
            )
        )

    if any(not c.passed for c in history_checks):
        return HistoryComparison(
            law=str(resolved_law or ""),
            formulation=str(resolved_formulation or ""),
            tangent_mode=str(resolved_tangent_mode or "analytical"),
            passed=False,
            history_checks=tuple(history_checks),
        )

    assert isinstance(resolved_law, str)
    assert isinstance(resolved_formulation, str)
    assert isinstance(resolved_tangent_mode, str)

    if not isinstance(steps_raw, Sequence) or isinstance(steps_raw, (str, bytes)):
        history_checks.append(_check_missing("steps", "required list of step results is missing"))
        return HistoryComparison(
            law=resolved_law,
            formulation=resolved_formulation,
            tangent_mode=resolved_tangent_mode,
            passed=False,
            history_checks=tuple(history_checks),
        )

    ref_steps = ref["histories"][resolved_law]["steps"]
    expected_indices = [int(s["step"]) for s in ref_steps]
    actual_indices: list[Any] = [
        s.get("step") if isinstance(s, Mapping) else None for s in steps_raw
    ]

    if len(steps_raw) != len(ref_steps):
        history_checks.append(
            CheckResult(
                name="steps.count",
                passed=False,
                message=f"steps.count: expected {len(ref_steps)} steps, got {len(steps_raw)}",
                actual=len(steps_raw),
                expected=len(ref_steps),
            )
        )
    else:
        history_checks.append(
            CheckResult(
                name="steps.count",
                passed=True,
                message=f"steps.count: ok ({len(steps_raw)} steps)",
                actual=len(steps_raw),
                expected=len(ref_steps),
            )
        )

    if not all(_is_strict_int(idx) for idx in actual_indices) or actual_indices != expected_indices:
        history_checks.append(
            CheckResult(
                name="steps.sequence",
                passed=False,
                message=(
                    f"steps.sequence: expected exact step sequence {expected_indices}, "
                    f"got {actual_indices}"
                ),
                actual=actual_indices,
                expected=expected_indices,
            )
        )
    else:
        history_checks.append(
            CheckResult(
                name="steps.sequence",
                passed=True,
                message=f"steps.sequence: ok ({expected_indices[0]}..{expected_indices[-1]})",
                actual=actual_indices,
                expected=expected_indices,
            )
        )

    step_results: list[StepComparison] = []
    for idx, step_payload in enumerate(steps_raw):
        expected_step_idx = expected_indices[idx] if idx < len(expected_indices) else None
        req_right = (
            True
            if require_right_nodal_reactions_all_steps
            else _requires_right_nodal_reactions(resolved_law, expected_step_idx)
        )
        step_results.append(
            compare_step(
                step_payload,
                law=resolved_law,
                formulation=resolved_formulation,
                step_index=expected_step_idx,
                tangent_mode=resolved_tangent_mode,
                reference=ref,
                require_right_nodal_reactions=req_right,
            )
        )

    passed = all(c.passed for c in history_checks) and all(s.passed for s in step_results)
    return HistoryComparison(
        law=resolved_law,
        formulation=resolved_formulation,
        tangent_mode=resolved_tangent_mode,
        passed=passed,
        history_checks=tuple(history_checks),
        steps=tuple(step_results),
    )


def _format_human(report: HistoryComparison | StepComparison) -> str:
    lines: list[str] = []
    if isinstance(report, HistoryComparison):
        status = "PASS" if report.passed else "FAIL"
        lines.append(
            f"[{status}] law={report.law} formulation={report.formulation} "
            f"tangent_mode={report.tangent_mode} steps={len(report.steps)} "
            f"failures={len(report.failures)}"
        )
        for chk in report.history_checks:
            if not chk.passed:
                lines.append(f"  history: {chk.message}")
        for step_cmp in report.steps:
            if not step_cmp.passed:
                lines.append(f"  step {step_cmp.step}: {len(step_cmp.failures)} failure(s)")
                for chk in step_cmp.failures:
                    lines.append(f"    - {chk.message}")
    else:
        status = "PASS" if report.passed else "FAIL"
        lines.append(
            f"[{status}] law={report.law} formulation={report.formulation} "
            f"step={report.step} tangent_mode={report.tangent_mode} "
            f"failures={len(report.failures)}"
        )
        for chk in report.failures:
            lines.append(f"  - {chk.message}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare coupled 2D reinforced-concrete tie FE results against reference.json."
    )
    parser.add_argument("result_json", type=Path, help="Path to FE result JSON (history or single step)")
    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_REFERENCE_PATH,
        help="Path to tie2d_reference/reference.json",
    )
    parser.add_argument("--law", choices=SUPPORTED_LAWS, default=None, help="Constitutive history law")
    parser.add_argument(
        "--formulation",
        choices=SUPPORTED_FORMULATIONS,
        default=None,
        help="Net concrete volume formulation",
    )
    parser.add_argument(
        "--tangent-mode",
        choices=SUPPORTED_TANGENT_MODES,
        default=None,
        help="Tangent comparison mode (default: analytical or payload tangent_mode)",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Compare a single-step JSON payload at this step index",
    )
    parser.add_argument(
        "--require-right-nodal-reactions-all-steps",
        action="store_true",
        help="Require right_nodal_reactions_N on every step (default: elastic step 3 and Mazars step 2)",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report")

    args = parser.parse_args(argv)
    try:
        reference = load_reference(args.reference)
        payload = _load_json_strict(args.result_json)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.step is not None:
        if args.law is None or args.formulation is None:
            print("ERROR: --step requires --law and --formulation", file=sys.stderr)
            return 2
        report: HistoryComparison | StepComparison = compare_step(
            payload,
            law=args.law,
            formulation=args.formulation,
            step_index=args.step,
            tangent_mode=args.tangent_mode or (
                payload.get("tangent_mode", "analytical") if isinstance(payload, dict) else "analytical"
            ),
            reference=reference,
            require_right_nodal_reactions=(
                True if args.require_right_nodal_reactions_all_steps else None
            ),
        )
    else:
        report = compare_history(
            payload,
            law=args.law,
            formulation=args.formulation,
            tangent_mode=args.tangent_mode,
            reference=reference,
            require_right_nodal_reactions_all_steps=args.require_right_nodal_reactions_all_steps,
        )

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False))
    else:
        print(_format_human(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
