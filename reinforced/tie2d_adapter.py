"""Adapter from coupled reinforced-tie Blood output to the tie2d comparator schema.

Standard library only.  It never reads reference.json and never copies oracle
values.  Before emitting the scalar concrete/steel state of a step it verifies
that the 24 concrete T3 elements and the 8 steel segments actually carry a
uniform mechanical state (element thickness may differ for local_net_volume);
a heterogeneous field is rejected instead of being averaged.  External work is
integrated independently from the endpoint stress/strain and steel states, with
explicit splitting at the steel yield threshold, and checked against the
stored-energy plus dissipation balance.
"""
from __future__ import annotations

import math

import pilot


class AdapterError(Exception):
    """The coupled result cannot be converted without hiding an inconsistency."""


_UNIFORM_STRAIN_RTOL = 1e-10
_UNIFORM_STRAIN_ATOL = 1e-15
_UNIFORM_STRESS_RTOL = 1e-10
_UNIFORM_STRESS_ATOL = 1e-5
_UNIFORM_ENERGY_RTOL = 1e-10
_UNIFORM_ENERGY_ATOL = 1e-8


def _close(got, want, scale, tol=1e-9):
    return abs(got - want) <= tol * max(abs(got), abs(want), abs(scale), 1e-300)


def _require_uniform(values, label, step, *, rtol, atol):
    values = list(values)
    if not values:
        raise AdapterError(f"step {step}: no values for uniform check {label}")
    low = min(values)
    high = max(values)
    scale = max(abs(v) for v in values)
    tol = max(atol, rtol * scale)
    if high - low > tol:
        raise AdapterError(
            f"step {step}: {label} is not uniform: min={low:.17g} "
            f"max={high:.17g} spread={high - low:.3e} > tol={tol:.3e}"
        )
    return math.fsum(values) / len(values)


def _steel_parallel(steel):
    if steel.H == 0.0:
        return 0.0
    if steel.H > steel.Es:
        return steel.Es / (1.0 + steel.Es / steel.H)
    return steel.H / (1.0 + steel.H / steel.Es)


def steel_work_density(steel, eps0, eps1, eps_p0, alpha0):
    """Exact integral of sigma d epsilon along monotone strain with yield cuts."""
    eps0 = float(eps0)
    eps1 = float(eps1)
    if eps1 == eps0:
        return 0.0
    eps = eps0
    eps_p = float(eps_p0)
    alpha = float(alpha0)
    total = 0.0
    slope = _steel_parallel(steel)
    for _ in range(16):
        if eps == eps1:
            return total
        yield_stress = steel.fy + steel.H * alpha
        stress = steel.Es * (eps - eps_p)
        tol = 1e-12 * max(
            steel.fy,
            steel.Es * (abs(eps0) + abs(eps1) + abs(eps_p) + 1e-300),
        )
        if eps1 > eps:
            if stress >= yield_stress - tol:
                sigma1 = stress + slope * (eps1 - eps)
                total += 0.5 * (stress + sigma1) * (eps1 - eps)
                return total
            eps_yield = eps_p + yield_stress / steel.Es
            if eps_yield >= eps1:
                sigma1 = steel.Es * (eps1 - eps_p)
                total += 0.5 * (stress + sigma1) * (eps1 - eps)
                return total
            total += 0.5 * (stress + yield_stress) * (eps_yield - eps)
            eps = eps_yield
        else:
            if stress <= -yield_stress + tol:
                sigma1 = stress + slope * (eps1 - eps)
                total += 0.5 * (stress + sigma1) * (eps1 - eps)
                return total
            eps_yield = eps_p - yield_stress / steel.Es
            if eps_yield <= eps1:
                sigma1 = steel.Es * (eps1 - eps_p)
                total += 0.5 * (stress + sigma1) * (eps1 - eps)
                return total
            total += 0.5 * (stress - yield_stress) * (eps_yield - eps)
            eps = eps_yield
    raise AdapterError("steel work integration did not reach a yield threshold")


def _concrete_work(element_prev, element_cur):
    volume = element_cur.volume
    if element_prev is None:
        exx0 = eyy0 = gxy0 = 0.0
        sxx0 = syy0 = sxy0 = 0.0
    else:
        if not _close(element_prev.volume, volume, volume, 1e-9):
            raise AdapterError("concrete element volume changed between steps")
        exx0, eyy0, gxy0 = element_prev.exx, element_prev.eyy, element_prev.gxy
        sxx0, syy0, sxy0 = element_prev.sxx, element_prev.syy, element_prev.sxy
    work_density = 0.5 * (
        (sxx0 + element_cur.sxx) * (element_cur.exx - exx0)
        + (syy0 + element_cur.syy) * (element_cur.eyy - eyy0)
        + (sxy0 + element_cur.sxy) * (element_cur.gxy - gxy0)
    )
    return volume * work_density


def build_history_payload(
    result: pilot.CoupledResult,
    *,
    law: str = "elastic_concrete_ep_steel",
    tangent_mode: str = "analytical",
):
    """Convert a CoupledResult into a comparator history payload."""
    if not isinstance(result, pilot.CoupledResult):
        raise AdapterError("result must be a pilot.CoupledResult instance")
    if law != "elastic_concrete_ep_steel":
        if law == "mazars_tension_concrete_ep_steel":
            raise AdapterError(
                "mazars_tension_concrete_ep_steel is prepared but not implemented "
                "in this increment"
            )
        raise AdapterError(f"unsupported coupled law {law!r}")
    if tangent_mode != "analytical":
        raise AdapterError(
            "the coupled Blood solver emits the consistent analytical condensed tangent; "
            f"tangent_mode={tangent_mode!r} is not supported"
        )
    model = result.model
    if len(result.segments) == 0:
        raise AdapterError("coupled result has no steel segment")
    if len(result.steps) != len(result.loads):
        raise AdapterError("coupled result step count does not match loads")
    if any(step.step != idx for idx, step in enumerate(result.steps)):
        raise AdapterError("coupled result steps are not contiguous from 0")
    formulation = model.formulation
    fixed = {2 * n + a for n, a in model.fixed}
    driven = {2 * n + a for n, a in model.driven}
    driven_x_nodes = sorted({n for n, axis in model.driven if axis == 0})
    fixed_x_nodes = sorted({n for n, axis in model.fixed if axis == 0})
    fixed_y_nodes = sorted({n for n, axis in model.fixed if axis == 1})
    driven_y_nodes = sorted({n for n, axis in model.driven if axis == 1})
    steps_payload = []
    previous_elements = None
    previous_segments = None
    external_work_cum = 0.0
    for idx, step in enumerate(result.steps):
        if len(step.concrete_elements) != len(model.triangles):
            raise AdapterError(f"step {idx}: concrete element count mismatch")
        if any(el.element != e for e, el in enumerate(step.concrete_elements)):
            raise AdapterError(f"step {idx}: concrete element order is not contiguous")
        if len(step.steel_segments) != len(result.segments):
            raise AdapterError(f"step {idx}: steel segment count mismatch")
        if any(seg.segment != s for s, seg in enumerate(step.steel_segments)):
            raise AdapterError(f"step {idx}: steel segment order is not contiguous")
        if len(step.nodes) != len(model.nodes):
            raise AdapterError(f"step {idx}: node count mismatch")
        if any(node.node != n for n, node in enumerate(step.nodes)):
            raise AdapterError(f"step {idx}: node order is not contiguous")
        concrete = step.concrete_elements
        for field in ("exx", "eyy", "gxy", "damage", "kappa"):
            _require_uniform(
                (getattr(el, field) for el in concrete),
                f"concrete {field}", idx,
                rtol=_UNIFORM_STRAIN_RTOL, atol=_UNIFORM_STRAIN_ATOL,
            )
        for field in ("sxx", "syy", "sxy", "tangent", "secant"):
            _require_uniform(
                (getattr(el, field) for el in concrete),
                f"concrete {field}", idx,
                rtol=_UNIFORM_STRESS_RTOL, atol=_UNIFORM_STRESS_ATOL,
            )
        _require_uniform(
            (el.energy_density for el in concrete),
            "concrete energy_density", idx,
            rtol=_UNIFORM_ENERGY_RTOL, atol=_UNIFORM_ENERGY_ATOL,
        )
        steel = step.steel_segments
        regimes = {seg.steel_regime for seg in steel}
        if len(regimes) != 1:
            raise AdapterError(
                f"step {idx}: steel segment regimes are not uniform: {sorted(regimes)}"
            )
        for field in ("strain", "steel_plastic_strain", "steel_alpha"):
            _require_uniform(
                (getattr(seg, field) for seg in steel),
                f"steel {field}", idx,
                rtol=_UNIFORM_STRAIN_RTOL, atol=_UNIFORM_STRAIN_ATOL,
            )
        for field in (
            "steel_stress", "steel_yield", "steel_tangent", "axial_force",
        ):
            _require_uniform(
                (getattr(seg, field) for seg in steel),
                f"steel {field}", idx,
                rtol=_UNIFORM_STRESS_RTOL, atol=_UNIFORM_STRESS_ATOL,
            )
        for field in (
            "steel_dissipation", "steel_dissipation_step", "steel_energy",
        ):
            _require_uniform(
                (getattr(seg, field) for seg in steel),
                f"steel {field}", idx,
                rtol=_UNIFORM_ENERGY_RTOL, atol=_UNIFORM_ENERGY_ATOL,
            )
        concrete_scalar = concrete[0]
        steel_scalar = steel[0]
        concrete_energy = math.fsum(el.stored_energy for el in concrete)
        steel_energy = math.fsum(seg.segment_energy for seg in steel)
        steel_diss_step = math.fsum(seg.segment_dissipation_step for seg in steel)
        steel_diss_cum = math.fsum(
            model.rebar.As * result.segments[s].length * seg.steel_dissipation
            for s, seg in enumerate(steel)
        )
        if not _close(concrete_energy, step.energy_concrete,
                      max(abs(concrete_energy), 1e-300), 1e-9):
            raise AdapterError(f"step {idx}: concrete energy does not add up")
        if not _close(steel_energy, step.energy_steel,
                      max(abs(steel_energy), 1e-300), 1e-9):
            raise AdapterError(f"step {idx}: steel energy does not add up")
        if not _close(steel_diss_step, step.diss_steel_step,
                      max(abs(steel_diss_step), 1e-300), 1e-9):
            raise AdapterError(f"step {idx}: steel step dissipation does not add up")
        if not _close(steel_diss_cum, step.diss_steel_cum,
                      max(abs(steel_diss_cum), 1e-300), 1e-9):
            raise AdapterError(f"step {idx}: steel cumulative dissipation does not add up")
        total_energy = concrete_energy + steel_energy
        total_diss_step = steel_diss_step
        total_diss_cum = steel_diss_cum
        # Independent work integration with threshold cutting at steel yield.
        work_concrete = math.fsum(
            _concrete_work(
                None if previous_elements is None else previous_elements[e],
                concrete[e],
            )
            for e in range(len(concrete))
        )
        work_steel = 0.0
        for s, seg in enumerate(steel):
            prev_seg = None if previous_segments is None else previous_segments[s]
            if prev_seg is None:
                eps0 = 0.0
                eps_p0 = 0.0
                alpha0 = 0.0
            else:
                eps0 = prev_seg.strain
                eps_p0 = prev_seg.steel_plastic_strain
                alpha0 = prev_seg.steel_alpha
            density = steel_work_density(
                model.steel, eps0, seg.strain, eps_p0, alpha0,
            )
            work_steel += (
                model.rebar.As * result.segments[s].length * density
            )
        work_step = work_concrete + work_steel
        external_work_cum += work_step
        balance = external_work_cum - (total_energy + total_diss_cum)
        balance_scale = max(
            abs(external_work_cum), abs(total_energy + total_diss_cum), 1.0,
        )
        if abs(balance) > 1e-9 * balance_scale + 1e-12:
            raise AdapterError(
                f"step {idx}: work-energy balance failed: W={external_work_cum:.17g} "
                f"U+Phi={total_energy + total_diss_cum:.17g} err={balance:.3e}"
            )
        # Reactions and real free residual recomputed from nodal force lines.
        free_res_x = 0.0
        free_res_y = 0.0
        for node in step.nodes:
            rx = node.fx_total
            ry = node.fy_total
            ix, iy = 2 * node.node, 2 * node.node + 1
            if ix not in fixed and ix not in driven:
                free_res_x = max(free_res_x, abs(rx))
            if iy not in fixed and iy not in driven:
                free_res_y = max(free_res_y, abs(ry))
        free_res = max(free_res_x, free_res_y)
        if not _close(free_res, step.residual_max,
                      max(abs(free_res), 1e-300), 1e-8):
            raise AdapterError(f"step {idx}: reported residual differs from nodal residual")
        reaction_left = math.fsum(
            step.nodes[n].fx_total for n in fixed_x_nodes
        )
        reaction_right = math.fsum(
            step.nodes[n].fx_total for n in driven_x_nodes
        )
        reaction_y = math.fsum(
            step.nodes[n].fy_total for n in fixed_y_nodes + driven_y_nodes
        )
        concrete_force = math.fsum(
            step.nodes[n].fx_concrete for n in driven_x_nodes
        )
        steel_force = math.fsum(
            step.nodes[n].fx_steel for n in driven_x_nodes
        )
        if not _close(reaction_left, -reaction_right,
                      max(abs(reaction_left), abs(reaction_right), 1.0), 1e-8):
            raise AdapterError(f"step {idx}: left/right global reactions are not balanced")
        if not _close(reaction_right, concrete_force + steel_force,
                      max(abs(reaction_right), 1.0), 1e-8):
            raise AdapterError(f"step {idx}: global reaction is not concrete plus steel")
        if not _close(reaction_right, step.reaction_driven_x,
                      max(abs(reaction_right), 1.0), 1e-8):
            raise AdapterError(f"step {idx}: global reaction differs from Blood reaction")
        right_rows = [
            {
                "node": n,
                "y_m": model.nodes[n][1],
                "Rx_N": step.nodes[n].fx_total,
                "Rx_concrete_N": step.nodes[n].fx_concrete,
                "Rx_steel_N": step.nodes[n].fx_steel,
            }
            for n in driven_x_nodes
        ]
        nodes_payload = [
            {
                "node": node.node,
                "x_m": model.nodes[node.node][0],
                "y_m": model.nodes[node.node][1],
                "ux_m": node.ux,
                "uy_m": node.uy,
            }
            for node in step.nodes
        ]
        steps_payload.append({
            "schema_version": 1,
            "law": law,
            "formulation": formulation,
            "tangent_mode": tangent_mode,
            "converged": True,
            "step": idx,
            "u_bar_m": step.u_bar,
            "strain": concrete_scalar.exx,
            "reaction_left_N": reaction_left,
            "reaction_right_N": reaction_right,
            "reaction_y_N": reaction_y,
            "max_free_residual_N": free_res,
            "max_free_residual_x_N": free_res_x,
            "max_free_residual_y_N": free_res_y,
            "tangent_N_per_m": step.tangent_condensed,
            "nodes": nodes_payload,
            "right_nodal_reactions_N": right_rows,
            "concrete": {
                "regime": "elastic",
                "kappa": concrete_scalar.kappa,
                "damage": concrete_scalar.damage,
                "stress_Pa": concrete_scalar.sxx,
                "tangent_Pa": concrete_scalar.tangent,
                "secant_Pa": concrete_scalar.secant,
                "force_N": concrete_force,
                "stored_energy_J": concrete_energy,
                "dissipation_step_J": 0.0,
                "dissipation_cum_J": 0.0,
            },
            "steel": {
                "regime": steel_scalar.steel_regime,
                "stress_Pa": steel_scalar.steel_stress,
                "yield_Pa": steel_scalar.steel_yield,
                "plastic_strain": steel_scalar.steel_plastic_strain,
                "alpha": steel_scalar.steel_alpha,
                "tangent_Pa": steel_scalar.steel_tangent,
                "force_N": steel_force,
                "stored_energy_J": steel_energy,
                "dissipation_step_J": steel_diss_step,
                "dissipation_cum_J": steel_diss_cum,
            },
            "stored_energy_J": total_energy,
            "dissipation_step_J": total_diss_step,
            "dissipation_cum_J": total_diss_cum,
            "external_work_step_J": work_step,
            "external_work_cum_J": external_work_cum,
            "energy_balance_error_J": balance,
        })
        previous_elements = concrete
        previous_segments = steel
    return {
        "schema_version": 1,
        "law": law,
        "formulation": formulation,
        "tangent_mode": tangent_mode,
        "converged": True,
        "steps": steps_payload,
    }
