"""Adapter from coupled reinforced-tie Blood output to the tie2d comparator schema.

Standard library only.  It never reads reference.json and never copies oracle
values.  Before emitting the scalar concrete/steel state of a step it verifies
that the 24 concrete T3 elements and the 8 steel segments actually carry a
uniform mechanical state (element thickness may differ for local_net_volume);
a heterogeneous field is rejected instead of being averaged.  External work is
integrated independently from the endpoint stress/strain and steel states, with
explicit signed splitting at the concrete damage thresholds (K0/history) and
steel yield thresholds, and checked against the stored-energy plus dissipation
balance.  The Mazars work integral directly integrates sigma d eps and accepts
only the validated nu=0 uniaxial affine path, refusing non-uniaxial or
heterogeneous fields; the loading/hold boundary is 1e-12 relative to
max(kappa, K0), shared with Blood, pilot and tests.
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


def _mazars_decay(arg):
    if math.isnan(arg) or arg < 0.0:
        raise AdapterError("Mazars damage exponent is not finite")
    if not math.isfinite(arg) or arg > 1500.0:
        return 0.0
    return math.exp(-arg)


def _mazars_keep(concrete, kappa):
    K0, AT, BT = concrete.K0, concrete.AT, concrete.BT
    if not kappa > K0:
        return 1.0
    decay = _mazars_decay(BT * (kappa - K0))
    keep = (1.0 - AT) * (K0 / kappa) + AT * decay
    if not math.isfinite(keep):
        raise AdapterError("Mazars retained stiffness is not finite")
    return min(1.0, max(0.0, keep))


def _mazars_diss_exp_antiderivative(concrete, kappa):
    E, K0, AT, BT = concrete.Ec, concrete.K0, concrete.AT, concrete.BT
    if not math.isfinite(kappa) or not kappa >= K0:
        raise AdapterError("Mazars dissipation evaluation point is invalid")
    if AT == 0.0 or BT == 0.0:
        return 0.0
    decay = _mazars_decay(BT * (kappa - K0))
    if decay == 0.0:
        return 0.0
    inv_bt = 1.0 / BT
    poly = kappa * kappa + 2.0 * kappa * inv_bt + 2.0 * inv_bt * inv_bt
    value = -0.5 * E * AT * poly * decay
    if not math.isfinite(value):
        raise AdapterError("Mazars dissipation antiderivative is not finite")
    return value


_GAUSS_X5 = (
    -0.9061798459386640, -0.5384693101056831, 0.0,
    0.5384693101056831, 0.9061798459386640,
)
_GAUSS_W5 = (
    0.2369268850561891, 0.47862867049936647, 0.5688888888888889,
    0.47862867049936647, 0.2369268850561891,
)


def _mazars_diss_increment(concrete, previous_kappa, new_kappa):
    if not new_kappa > previous_kappa or not new_kappa > concrete.K0:
        return 0.0
    low = max(previous_kappa, concrete.K0)
    span = new_kappa - low
    if not math.isfinite(span) or not span > 0.0:
        return 0.0
    E, K0, AT, BT = concrete.Ec, concrete.K0, concrete.AT, concrete.BT
    linear = 0.5 * E * (1.0 - AT) * K0 * span
    if not math.isfinite(linear):
        raise AdapterError("Mazars linear dissipation increment is not finite")
    exp_part = 0.0
    if AT != 0.0 and BT != 0.0:
        delta_arg = BT * span
        if math.isfinite(delta_arg) and delta_arg <= 1.0:
            mid = 0.5 * (low + new_kappa)
            half = 0.5 * span
            total = 0.0
            for gx, gw in zip(_GAUSS_X5, _GAUSS_W5):
                node = mid + half * gx
                decay = _mazars_decay(BT * (node - K0))
                term = 0.5 * E * AT * BT * node * node * decay
                if not math.isfinite(term):
                    raise AdapterError("Mazars quadrature term is not finite")
                total += gw * term
            exp_part = half * total
        else:
            exp_part = (
                _mazars_diss_exp_antiderivative(concrete, new_kappa)
                - _mazars_diss_exp_antiderivative(concrete, low)
            )
        if not math.isfinite(exp_part):
            raise AdapterError("Mazars exponential dissipation increment is not finite")
    value = linear + exp_part
    if not math.isfinite(value) or value < 0.0:
        raise AdapterError("Mazars dissipation increment is not finite")
    return value


def _mazars_stress_active(concrete, eps):
    keep = _mazars_keep(concrete, eps)
    stress = keep * concrete.Ec * eps
    if not math.isfinite(stress):
        raise AdapterError("Mazars active stress is not finite")
    return stress


def _mazars_exp_moment_antiderivative(concrete, kappa):
    """Primitive of eps*exp(-BT*(eps-K0)) for direct stress integration."""
    E, K0, AT, BT = concrete.Ec, concrete.K0, concrete.AT, concrete.BT
    if AT == 0.0 or BT == 0.0:
        return 0.0
    decay = _mazars_decay(BT * (kappa - K0))
    if decay == 0.0:
        return 0.0
    inv_bt = 1.0 / BT
    value = -(kappa * inv_bt + inv_bt * inv_bt) * decay
    if not math.isfinite(value):
        raise AdapterError("Mazars stress moment antiderivative is not finite")
    return value


def _mazars_active_stress_work(concrete, low, high):
    """Direct integral of sigma(eps) d eps on the active damage branch."""
    if not high > low:
        return 0.0
    E, K0, AT, BT = concrete.Ec, concrete.K0, concrete.AT, concrete.BT
    span = high - low
    if AT == 0.0:
        value = E * K0 * span
    else:
        delta_arg = BT * span
        if BT == 0.0 or (math.isfinite(delta_arg) and delta_arg <= 1.0):
            mid = 0.5 * (low + high)
            half = 0.5 * span
            total = 0.0
            for gx, gw in zip(_GAUSS_X5, _GAUSS_W5):
                eps = mid + half * gx
                total += gw * _mazars_stress_active(concrete, eps)
            value = half * total
        else:
            linear = E * (1.0 - AT) * K0 * span
            moment = (
                _mazars_exp_moment_antiderivative(concrete, high)
                - _mazars_exp_moment_antiderivative(concrete, low)
            )
            value = linear + E * AT * moment
    if not math.isfinite(value) or value < 0.0:
        raise AdapterError("Mazars active stress work is not finite")
    return value


def mazars_uniaxial_step(concrete, eps0, eps1, kappa0):
    """Signed direct integral of sigma d eps with threshold cuts and history.

    Direct integration of the uniaxial Mazars stress along the monotone
    segment [eps0, eps1] is performed independently of stored energy and
    dissipation. The history kappa follows the declared loading convention:
    growth requires eps1 > kappa0 + 1e-12*max(kappa0, K0); otherwise the
    step is a hold/reload on the fixed damage secant.
    """
    E, K0 = concrete.Ec, concrete.K0
    if not all(math.isfinite(v) for v in (eps0, eps1, kappa0)):
        raise AdapterError("Mazars strain history is not finite")
    if kappa0 < 0.0:
        raise AdapterError("Mazars kappa history is negative")
    keep0 = _mazars_keep(concrete, kappa0)
    load_tol = pilot.MAZARS_LOADING_REL * max(kappa0, K0)
    loading = (
        eps1 > 0.0 and eps1 > kappa0 and (eps1 - kappa0) > load_tol
    )
    kappa1 = eps1 if loading else kappa0
    if eps1 == eps0:
        work = 0.0
    elif eps1 < eps0:
        work = 0.5 * keep0 * E * (eps1 * eps1 - eps0 * eps0)
    else:
        k_start = max(kappa0, K0)
        if not loading or eps1 <= k_start:
            work = 0.5 * keep0 * E * (eps1 * eps1 - eps0 * eps0)
        else:
            work = 0.0
            if eps0 < k_start:
                work = 0.5 * keep0 * E * (k_start * k_start - eps0 * eps0)
            active_low = max(eps0, k_start)
            work += _mazars_active_stress_work(concrete, active_low, eps1)
    if not math.isfinite(work):
        raise AdapterError("Mazars work density is not finite")
    diss_step = _mazars_diss_increment(concrete, kappa0, kappa1)
    diss_cum = _mazars_diss_increment(concrete, 0.0, kappa1)
    return work, kappa1, diss_step, diss_cum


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
    law: str | None = None,
    tangent_mode: str = "analytical",
):
    """Convert a CoupledResult into a comparator history payload."""
    if not isinstance(result, pilot.CoupledResult):
        raise AdapterError("result must be a pilot.CoupledResult instance")
    model = result.model
    is_mazars = isinstance(model.concrete, pilot.MazarsConcrete)
    expected_law = (
        "mazars_tension_concrete_ep_steel"
        if is_mazars else "elastic_concrete_ep_steel"
    )
    if law is None:
        law = expected_law
    if law != expected_law:
        raise AdapterError(
            f"law {law!r} does not match the model concrete law {expected_law!r}"
        )
    if law not in ("elastic_concrete_ep_steel",
                   "mazars_tension_concrete_ep_steel"):
        raise AdapterError(f"unsupported coupled law {law!r}")
    if is_mazars and model.concrete.nu != 0.0:
        raise AdapterError(
            "the Mazars adapter work integration supports nu = 0 uniaxial affine paths only"
        )
    if tangent_mode != "analytical":
        raise AdapterError(
            "the coupled Blood solver emits the consistent analytical condensed tangent; "
            f"tangent_mode={tangent_mode!r} is not supported"
        )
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
                rtol=_UNIFORM_STRESS_RTOL,
                # At the Mazars stress peak the tangent vanishes by cancellation.
                atol=(max(_UNIFORM_STRESS_ATOL, 16 * math.ulp(model.concrete.Ec))
                      if is_mazars and field == "tangent" else _UNIFORM_STRESS_ATOL),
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
        # Independent work integration with threshold cuts at concrete damage
        # onset/history and steel yield.
        if is_mazars:
            if (abs(concrete_scalar.eyy) > _UNIFORM_STRAIN_ATOL
                    or abs(concrete_scalar.gxy) > _UNIFORM_STRAIN_ATOL):
                raise AdapterError(
                    f"step {idx}: Mazars adapter supports uniaxial affine paths "
                    "(eyy = gxy = 0) only"
                )
            concrete_regime = "elastic"
            concrete_diss_step = 0.0
            concrete_diss_cum = 0.0
            work_concrete = 0.0
            for e in range(len(concrete)):
                cur = concrete[e]
                prev = None if previous_elements is None else previous_elements[e]
                eps0 = 0.0 if prev is None else prev.exx
                kappa0 = 0.0 if prev is None else prev.kappa
                density, kappa_expected, dd_step, dd_cum = mazars_uniaxial_step(
                    model.concrete, eps0, cur.exx, kappa0,
                )
                if not _close(cur.kappa, kappa_expected,
                              max(abs(kappa_expected), 1e-300), 1e-9):
                    raise AdapterError(
                        f"step {idx}: concrete element {e} kappa does not follow the "
                        "irreversible uniaxial Mazars history"
                    )
                keep = _mazars_keep(model.concrete, kappa_expected)
                if not _close(cur.damage, 1.0 - keep, 1.0, 1e-9):
                    raise AdapterError(
                        f"step {idx}: concrete element {e} damage does not match kappa"
                    )
                stress_expected = keep * model.concrete.Ec * cur.exx
                if not _close(cur.sxx, stress_expected,
                              max(abs(stress_expected),
                                  model.concrete.Ec * abs(cur.exx), 1e-300), 1e-9):
                    raise AdapterError(
                        f"step {idx}: concrete element {e} stress does not match "
                        "the uniaxial Mazars law"
                    )
                st = cur.volume * density
                work_concrete += st
                concrete_diss_step += cur.volume * dd_step
                concrete_diss_cum += cur.volume * dd_cum
                if kappa_expected <= model.concrete.K0:
                    regime_e = "elastic"
                elif kappa_expected > kappa0:
                    regime_e = "damage"
                else:
                    regime_e = "secant"
                if e == 0:
                    concrete_regime = regime_e
            step_abs = 1e-12 * max(abs(concrete_diss_cum),
                                   abs(step.diss_concrete_cum), 1e-300)
            if abs(concrete_diss_step - step.diss_concrete_step) > \
                    1e-9 * max(abs(concrete_diss_step),
                               abs(step.diss_concrete_step), 1e-300) + step_abs:
                raise AdapterError(
                    f"step {idx}: concrete step dissipation differs from Blood"
                )
            if not _close(concrete_diss_cum, step.diss_concrete_cum,
                          max(abs(concrete_diss_cum), 1e-300), 1e-9):
                raise AdapterError(
                    f"step {idx}: concrete cumulative dissipation differs from Blood"
                )
        else:
            concrete_regime = "elastic"
            concrete_diss_step = 0.0
            concrete_diss_cum = 0.0
            if not (_close(step.diss_concrete_step, 0.0, 1.0, 1e-12)
                    and _close(step.diss_concrete_cum, 0.0, 1.0, 1e-12)):
                raise AdapterError(
                    f"step {idx}: elastic concrete dissipation is not zero"
                )
            work_concrete = math.fsum(
                _concrete_work(
                    None if previous_elements is None else previous_elements[e],
                    concrete[e],
                )
                for e in range(len(concrete))
            )
        total_energy = concrete_energy + steel_energy
        total_diss_step = concrete_diss_step + steel_diss_step
        total_diss_cum = concrete_diss_cum + steel_diss_cum
        total_step_abs = 1e-12 * max(abs(total_diss_cum),
                                     abs(step.diss_total_cum), 1e-300)
        if abs(total_diss_step - step.diss_total_step) > \
                1e-9 * max(abs(total_diss_step),
                           abs(step.diss_total_step), 1e-300) + total_step_abs:
            raise AdapterError(f"step {idx}: total step dissipation does not add up")
        if not _close(total_diss_cum, step.diss_total_cum,
                      max(abs(total_diss_cum), 1e-300), 1e-9):
            raise AdapterError(f"step {idx}: total cumulative dissipation does not add up")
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
                      max(abs(free_res), abs(step.residual_max),
                          abs(step.reaction_driven_x), 1.0), 1e-9):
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
                "regime": concrete_regime,
                "kappa": concrete_scalar.kappa,
                "damage": concrete_scalar.damage,
                "stress_Pa": concrete_scalar.sxx,
                "tangent_Pa": concrete_scalar.tangent,
                "secant_Pa": concrete_scalar.secant,
                "force_N": concrete_force,
                "stored_energy_J": concrete_energy,
                "dissipation_step_J": concrete_diss_step,
                "dissipation_cum_J": concrete_diss_cum,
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
