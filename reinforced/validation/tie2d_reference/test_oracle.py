#!/usr/bin/env python3
"""Lightweight unit tests for the 2D reinforced-concrete tie Decimal oracle.

Independently verifies the mechanical predictions of reference.json (parameters,
per-material stresses/tangents/secants/forces/energies/dissipations and
increments, global reactions/signs/tangents/secant/work/dissipation, and both
local and uniform nodal reaction distributions), using composite Simpson path
quadrature with threshold splitting, pinned values, full 2D T3 B^T D B
non-trivial equilibrium checks, and regeneration-resistant mutation tests.
Uses Python standard library only. Runs in <1 s.
"""

from __future__ import annotations

import ast
import copy
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ORACLE_PATH = HERE / "oracle.py"
REFERENCE_PATH = HERE / "reference.json"

sys.path.insert(0, str(HERE))
import oracle  # noqa: E402

# Independent SI constants (not imported from oracle.py)
_L = 0.80
_H = 0.15
_T = 0.10
_NX = 4
_NY = 3
_HY = _H / _NY  # 0.05
_YB = 0.075
_AS = 3.0e-4
_AC = _H * _T - _AS  # 0.0147
_VC = _AC * _L
_VS = _AS * _L
_EC = 30.0e9
_ES = 210.0e9
_FY = 500.0e6
_HS = 2.0e9
_K0 = 1.0e-4
_AT = 0.8
_BT = 10000.0


def _assert_close(got: float, exp: float, rel: float, abs_tol: float, label: str) -> None:
    if abs(got - exp) > max(rel * max(abs(exp), 1.0), abs_tol):
        raise AssertionError(f"{label}: got {got!r}, expected {exp!r}")


def _indep_keep(kappa: float) -> float:
    if kappa <= _K0:
        return 1.0
    return (1.0 - _AT) * (_K0 / kappa) + _AT * math.exp(-_BT * (kappa - _K0))


def _indep_d_prime(kappa: float) -> float:
    if kappa <= _K0:
        return 0.0
    return (1.0 - _AT) * (_K0 / (kappa * kappa)) + _AT * _BT * math.exp(-_BT * (kappa - _K0))


def _indep_steel(eps: float, ep: float, al: float) -> tuple[float, float, float, float, float, str]:
    s_tr = _ES * (eps - ep)
    y_prev = _FY + _HS * al
    f_tr = abs(s_tr) - y_prev
    if f_tr <= 0.0:
        return s_tr, y_prev, ep, al, _ES, "elastic"
    dg = f_tr / (_ES + _HS)
    sgn = 1.0 if s_tr > 0.0 else -1.0
    ep_new = ep + sgn * dg
    al_new = al + dg
    y_new = _FY + _HS * al_new
    return sgn * y_new, y_new, ep_new, al_new, (_ES * _HS) / (_ES + _HS), "plastic"


def _indep_quadrature_history(
    strains: list[float], mazars: bool, subintervals: int = 2000
) -> list[dict[str, object]]:
    """Independent step-by-step evaluation + composite Simpson quadrature per material.

    Splits every monotone step [e0, e1] at constitutive thresholds (K0 and
    current steel yield strain) and integrates concrete and steel work separately
    so per-material dissipation = W_mat - Delta(U_mat) is checked independently.
    """
    k_cur = 0.0
    ep_cur = 0.0
    al_cur = 0.0
    e_prev = 0.0
    u_c_prev = 0.0
    u_s_prev = 0.0
    w_tot_cum = 0.0
    diss_c_cum = 0.0
    diss_s_cum = 0.0
    out: list[dict[str, object]] = []

    for e_target in strains:
        cuts = [e_prev, e_target]
        lo, hi = min(e_prev, e_target), max(e_prev, e_target)
        if mazars and e_target > e_prev:
            c_thresh = max(k_cur, _K0)
            if lo < c_thresh < hi:
                cuts.append(c_thresh)
        y_cur = _FY + _HS * al_cur
        for e_y in (ep_cur + y_cur / _ES, ep_cur - y_cur / _ES):
            if lo < e_y < hi:
                cuts.append(e_y)
        cuts = sorted(set(cuts), reverse=(e_target < e_prev))

        k_start = k_cur
        w_c_step = 0.0
        w_s_step = 0.0
        for a, b in zip(cuts, cuts[1:]):
            n = subintervals if subintervals % 2 == 0 else subintervals + 1
            h = (b - a) / n

            def c_force_at(eps_val: float) -> float:
                k_loc = max(k_cur, eps_val, 0.0) if mazars else 0.0
                w_loc = _indep_keep(k_loc) if mazars else 1.0
                return _AC * w_loc * _EC * eps_val

            def s_force_at(eps_val: float) -> float:
                s_loc, _, _, _, _, _ = _indep_steel(eps_val, ep_cur, al_cur)
                return _AS * s_loc

            acc_c = c_force_at(a) + c_force_at(b)
            acc_s = s_force_at(a) + s_force_at(b)
            for j in range(1, n):
                wt = 4.0 if j % 2 == 1 else 2.0
                xj = a + j * h
                acc_c += wt * c_force_at(xj)
                acc_s += wt * s_force_at(xj)
            w_c_step += (h / 3.0) * acc_c * _L
            w_s_step += (h / 3.0) * acc_s * _L

            if mazars:
                k_cur = max(k_cur, b, 0.0)
            _, _, ep_cur, al_cur, _, _ = _indep_steel(b, ep_cur, al_cur)

        # Concrete end-of-step quantities
        w_keep = _indep_keep(k_cur) if mazars else 1.0
        damage = 1.0 - w_keep
        sec_c = w_keep * _EC
        sig_c = sec_c * e_target
        if not mazars:
            reg_c = "elastic"
            tan_c = _EC
        elif e_target > k_start and e_target > _K0:
            reg_c = "damage"
            # Cancellation-free derivative of sigma_c = (1-AT)*Ec*K0 + AT*Ec*eps*exp(-BT*(eps-K0))
            tan_c = _AT * _EC * (1.0 - _BT * e_target) * math.exp(-_BT * (e_target - _K0))
        elif k_cur <= _K0:
            reg_c = "elastic"
            tan_c = _EC
        else:
            reg_c = "secant"
            tan_c = sec_c
        psi_c = 0.5 * sec_c * e_target * e_target
        u_c = _VC * psi_c
        force_c = _AC * sig_c
        diss_c_step = w_c_step - (u_c - u_c_prev)
        diss_c_cum += diss_c_step

        # Steel end-of-step quantities
        sig_s, y_s, _, _, tan_s, reg_s = _indep_steel(e_target, ep_cur, al_cur)
        # Re-evaluate regime from step start (if al increased during step, regime is plastic)
        # Check via steel update from pre-step state:
        psi_s = (sig_s * sig_s) / (2.0 * _ES) + 0.5 * _HS * al_cur * al_cur
        u_s = _VS * psi_s
        force_s = _AS * sig_s
        diss_s_step = w_s_step - (u_s - u_s_prev)
        diss_s_cum += diss_s_step

        w_step = w_c_step + w_s_step
        w_tot_cum += w_step
        r_right = force_c + force_s
        r_left = -r_right
        k_t = (_AC * tan_c + _AS * (tan_s if diss_s_step <= 1e-12 else (_ES * _HS) / (_ES + _HS))) / _L
        k_s = (_AC * sec_c + _AS * _ES) / _L

        out.append(
            {
                "u_bar_m": e_target * _L,
                "strain": e_target,
                "concrete": {
                    "regime": reg_c,
                    "kappa": k_cur if mazars else 0.0,
                    "damage": damage,
                    "stress_Pa": sig_c,
                    "tangent_Pa": tan_c,
                    "secant_Pa": sec_c,
                    "force_N": force_c,
                    "energy_density_J_m3": psi_c,
                    "stored_energy_J": u_c,
                    "dissipation_step_J": diss_c_step,
                    "dissipation_cum_J": diss_c_cum,
                },
                "steel": {
                    "regime": "plastic" if diss_s_step > 1e-12 else "elastic",
                    "stress_Pa": sig_s,
                    "yield_Pa": y_s,
                    "plastic_strain": ep_cur,
                    "alpha": al_cur,
                    "tangent_Pa": (_ES * _HS) / (_ES + _HS) if diss_s_step > 1e-12 else _ES,
                    "force_N": force_s,
                    "energy_density_J_m3": psi_s,
                    "stored_energy_J": u_s,
                    "dissipation_step_J": diss_s_step,
                    "dissipation_cum_J": diss_s_cum,
                },
                "global": {
                    "reaction_right_N": r_right,
                    "reaction_left_N": r_left,
                    "reaction_y_N": 0.0,
                    "tangent_N_per_m": k_t,
                    "secant_N_per_m": k_s,
                    "stored_energy_J": u_c + u_s,
                    "dissipation_step_J": diss_c_step + diss_s_step,
                    "dissipation_cum_J": diss_c_cum + diss_s_cum,
                    "external_work_step_exact_J": w_step,
                    "external_work_cum_exact_J": w_tot_cum,
                    "energy_balance_error_J": 0.0,
                },
            }
        )
        u_c_prev = u_c
        u_s_prev = u_s
        e_prev = e_target

    return out


# Independently verified pinned values (float64) to guard against silent regeneration regressions
_PINNED_ELASTIC = {
    1: {"reaction_right_N": 504000.0, "tangent_N_per_m": 630000000.0, "secant_N_per_m": 630000000.0, "stored_energy_J": 201.6, "dissipation_cum_J": 0.0},
    3: {"reaction_right_N": 1473367.924528302, "tangent_N_per_m": 551992924.5283018, "secant_N_per_m": 630000000.0, "stored_energy_J": 1731.2490566037735, "dissipation_cum_J": 73.58490566037736},
    4: {"reaction_right_N": 1914962.2641509434, "tangent_N_per_m": 551992924.5283018, "secant_N_per_m": 630000000.0, "stored_energy_J": 2967.71320754717, "dissipation_cum_J": 192.45283018867926},
    6: {"reaction_right_N": -101037.7358490566, "tangent_N_per_m": 630000000.0, "secant_N_per_m": 630000000.0, "stored_energy_J": 65.43396226415094, "dissipation_cum_J": 192.45283018867926},
    7: {"reaction_right_N": 1410962.2641509434, "tangent_N_per_m": 630000000.0, "secant_N_per_m": 630000000.0, "stored_energy_J": 1637.343396226415, "dissipation_cum_J": 192.45283018867926},
}

_PINNED_MAZARS = {
    2: {"damage": 0.7414958718812561, "reaction_right_N": 44250.08012509151, "tangent_N_per_m": -68850600.93818633, "secant_N_per_m": 221250400.62545756, "stored_energy_J": 4.425008012509151, "dissipation_cum_J": 3.4130230134805997},
    4: {"damage": 0.9933333333331298, "reaction_right_N": 159187.9245285711, "tangent_N_per_m": 742924.5250487928, "secant_N_per_m": 82425000.00011218, "stored_energy_J": 154.23305660409665, "dissipation_cum_J": 90.87210566003203},
    5: {"damage": 0.995, "reaction_right_N": 159782.2641509434, "tangent_N_per_m": 742924.5283016888, "secant_N_per_m": 81506250.00000001, "stored_energy_J": 159.42520754716982, "dissipation_cum_J": 213.26803018867924},
    6: {"damage": 0.995, "reaction_right_N": -35832.7358490566, "tangent_N_per_m": 81506250.00000001, "secant_N_per_m": 81506250.00000001, "stored_energy_J": 10.685773584905663, "dissipation_cum_J": 213.26803018867924},
    7: {"damage": 0.995, "reaction_right_N": -101037.7358490566, "tangent_N_per_m": 81506250.00000001, "secant_N_per_m": 81506250.00000001, "stored_energy_J": 65.43396226415094, "dissipation_cum_J": 213.26803018867924},
}


def verify_reference_independently(data: dict[str, object]) -> None:
    """Independently verify the mechanical predictions of reference.json.

    Checks for constitutive, sign, increment, material-parameter, or nodal
    distribution bug even if reference.json was regenerated from a buggy oracle.
    """
    # 1. Verify published geometry and material parameters
    geom = data["geometry"]
    _assert_close(geom["L_m"], _L, 1e-15, 1e-15, "geometry.L_m")
    _assert_close(geom["H_m"], _H, 1e-15, 1e-15, "geometry.H_m")
    _assert_close(geom["t_m"], _T, 1e-15, 1e-15, "geometry.t_m")
    _assert_close(geom["As_m2"], _AS, 1e-15, 1e-15, "geometry.As_m2")
    _assert_close(geom["Ac_net_m2"], _AC, 1e-15, 1e-15, "geometry.Ac_net_m2")
    _assert_close(geom["t_concrete_center_strip_local_net_m"], _T - _AS / _HY, 1e-15, 1e-15, "geometry.t_mid")
    _assert_close(geom["t_concrete_uniform_smeared_net_m"], _T - _AS / _H, 1e-15, 1e-15, "geometry.t_unif")

    for key, expected in {
        "nx": 4, "ny": 3, "hx_m": _L / 4, "hy_m": _H / 3,
        "node_count": 20, "element_count": 24, "free_dof_count": 40 - 8 - 1,
        "y_bar_m": _H / 2, "bar_segment_count": 8, "bar_segment_length_m": _L / 8,
        "A_gross_m2": _H * _T, "reinforcement_ratio": _AS / (_H * _T),
        "V_gross_m3": _L * _H * _T, "Vc_net_m3": _L * _AC, "Vs_m3": _L * _AS,
        "t_concrete_outer_strips_m": _T,
    }.items():
        _assert_close(geom[key], expected, 1e-15, 1e-15, f"geometry.{key}")

    for key, expected in {
        "displacement_rel": 1e-12, "displacement_abs_m": 1e-15,
        "reaction_rel": 1e-12, "reaction_abs_N": 1e-9,
        "tangent_analytical_rel": 1e-11, "tangent_fd_f64_rel": 1e-8,
        "energy_and_dissipation_rel": 1e-12, "energy_and_dissipation_abs_J": 1e-12,
        "free_nodal_residual_rel_to_reaction": 1e-12,
    }.items():
        if data["tolerances"][key] != expected:
            raise AssertionError(f"tolerances.{key}")

    mats = data["materials"]
    _assert_close(mats["concrete_elastic"]["Ec_Pa"], _EC, 1e-15, 1e-15, "materials.concrete_elastic.Ec_Pa")
    _assert_close(mats["concrete_elastic"]["nu"], 0.0, 1e-15, 1e-15, "materials.concrete_elastic.nu")
    _assert_close(mats["concrete_mazars"]["Ec_Pa"], _EC, 1e-15, 1e-15, "materials.concrete_mazars.Ec_Pa")
    _assert_close(mats["concrete_mazars"]["nu"], 0.0, 1e-15, 1e-15, "materials.concrete_mazars.nu")
    _assert_close(mats["concrete_mazars"]["K0"], _K0, 1e-15, 1e-15, "materials.concrete_mazars.K0")
    _assert_close(mats["concrete_mazars"]["AT"], _AT, 1e-15, 1e-15, "materials.concrete_mazars.AT")
    _assert_close(mats["concrete_mazars"]["BT"], _BT, 1e-15, 1e-15, "materials.concrete_mazars.BT")
    _assert_close(mats["steel"]["Es_Pa"], _ES, 1e-15, 1e-15, "materials.steel.Es_Pa")
    _assert_close(mats["steel"]["fy_Pa"], _FY, 1e-15, 1e-15, "materials.steel.fy_Pa")
    _assert_close(mats["steel"]["H_Pa"], _HS, 1e-15, 1e-15, "materials.steel.H_Pa")

    # 2. Verify every single field of every step in both histories
    for hist_name, mazars, pinned in (
        ("elastic_concrete_ep_steel", False, _PINNED_ELASTIC),
        ("mazars_tension_concrete_ep_steel", True, _PINNED_MAZARS),
    ):
        steps = data["histories"][hist_name]["steps"]
        strains = ([0., 5e-5, 2.5e-4, .001, .003, .004, .001, 0.] if mazars else
                   [0., .001, .002, .003, .004, .002, 0., .003])
        if [s["step"] for s in steps] != list(range(len(strains))):
            raise AssertionError(f"{hist_name}: unexpected step count or order")
        indep = _indep_quadrature_history(strains, mazars=mazars)
        if mazars:
            _assert_close(data["histories"][hist_name]["min_global_tangent_N_per_m"],
                          min(r["global"]["tangent_N_per_m"] for r in indep),
                          1e-11, 1e-11, "minimum tangent")
        for s, ref in zip(steps, indep):
            idx = s["step"]
            prefix = f"{hist_name}[{idx}]"
            _assert_close(s["u_bar_m"], ref["u_bar_m"], 1e-13, 1e-15, f"{prefix}.u_bar_m")
            _assert_close(s["strain"], ref["strain"], 1e-13, 1e-15, f"{prefix}.strain")

            # Concrete fields
            c_got, c_ref = s["concrete"], ref["concrete"]
            if c_got["regime"] != c_ref["regime"]:
                raise AssertionError(f"{prefix}.concrete.regime: {c_got['regime']} vs {c_ref['regime']}")
            for key, tol in (
                ("kappa", 1e-12),
                ("damage", 1e-12),
                ("stress_Pa", 1e-11),
                ("tangent_Pa", 1e-11),
                ("secant_Pa", 1e-11),
                ("force_N", 1e-11),
                ("energy_density_J_m3", 1e-11),
                ("stored_energy_J", 1e-11),
                ("dissipation_step_J", 1e-9),
                ("dissipation_cum_J", 1e-9),
            ):
                _assert_close(c_got[key], c_ref[key], tol, 1e-11, f"{prefix}.concrete.{key}")

            # Steel fields
            st_got, st_ref = s["steel"], ref["steel"]
            if st_got["regime"] != st_ref["regime"]:
                raise AssertionError(f"{prefix}.steel.regime: {st_got['regime']} vs {st_ref['regime']}")
            for key, tol in (
                ("stress_Pa", 1e-11),
                ("yield_Pa", 1e-11),
                ("plastic_strain", 1e-12),
                ("alpha", 1e-12),
                ("tangent_Pa", 1e-11),
                ("force_N", 1e-11),
                ("energy_density_J_m3", 1e-11),
                ("stored_energy_J", 1e-11),
                ("dissipation_step_J", 1e-9),
                ("dissipation_cum_J", 1e-9),
            ):
                _assert_close(st_got[key], st_ref[key], tol, 1e-11, f"{prefix}.steel.{key}")

            # Global fields (including exact signs of reaction_left_N and increments)
            g_got, g_ref = s["global"], ref["global"]
            for key, tol in (
                ("reaction_right_N", 1e-11),
                ("reaction_left_N", 1e-11),
                ("reaction_y_N", 1e-12),
                ("tangent_N_per_m", 1e-11),
                ("secant_N_per_m", 1e-12),
                ("stored_energy_J", 1e-11),
                ("dissipation_step_J", 1e-9),
                ("dissipation_cum_J", 1e-9),
                ("external_work_step_exact_J", 1e-9),
                ("external_work_cum_exact_J", 1e-9),
                ("energy_balance_error_J", 1e-12),
            ):
                _assert_close(g_got[key], g_ref[key], tol, 1e-11, f"{prefix}.global.{key}")

            # Pinned spot checks
            if idx in pinned:
                for key, exp_val in pinned[idx].items():
                    got_val = c_got[key] if key == "damage" else g_got[key]
                    _assert_close(got_val, exp_val, 1e-11, 1e-12, f"{prefix}.pinned.{key}")

    # 3. Verify local vs uniform right-end nodal reaction distributions at elastic step 3
    audit = data["discrete_equilibrium_audit_at_elastic_step_3"]
    sig_c_3 = _EC * 0.003  # 90 MPa
    sig_s_3, _, _, _, _, _ = _indep_steel(0.003, 0.0, 0.0)
    _assert_close(audit["strain"], .003, 1e-15, 1e-15, "audit.strain")
    _assert_close(audit["sigma_c_Pa"], sig_c_3, 1e-12, 1e-9, "audit.sigma_c")
    _assert_close(audit["sigma_s_Pa"], sig_s_3, 1e-12, 1e-9, "audit.sigma_s")
    half_ns = 0.5 * _AS * sig_s_3
    t_mid = _T - _AS / _HY  # 0.094
    t_unif = _T - _AS / _H  # 0.098

    # Formulation 1 (local): outer strips thickness t=0.10, center strip t_mid=0.094
    exp_local_c = [
        0.5 * _HY * _T * sig_c_3,                  # y = 0.00 -> 225000 N
        0.5 * _HY * (_T + t_mid) * sig_c_3,        # y = 0.05 -> 436500 N
        0.5 * _HY * (t_mid + _T) * sig_c_3,        # y = 0.10 -> 436500 N
        0.5 * _HY * _T * sig_c_3,                  # y = 0.15 -> 225000 N
    ]
    # Formulation 2 (uniform): all strips thickness t_unif=0.098
    exp_unif_c = [
        0.5 * _HY * t_unif * sig_c_3,              # y = 0.00 -> 220500 N
        _HY * t_unif * sig_c_3,                    # y = 0.05 -> 441000 N
        _HY * t_unif * sig_c_3,                    # y = 0.10 -> 441000 N
        0.5 * _HY * t_unif * sig_c_3,              # y = 0.15 -> 220500 N
    ]
    exp_steel = [0.0, half_ns, half_ns, 0.0]

    for form_key, exp_c_list in (
        ("formulation_1_local_net_volume", exp_local_c),
        ("formulation_2_uniform_smeared_net", exp_unif_c),
    ):
        rows = audit[form_key]["right_nodal_reactions_N"]
        if len(rows) != 4:
            raise AssertionError(f"{form_key}: expected 4 right boundary nodes, got {len(rows)}")
        for j, (row, exp_c, exp_s) in enumerate(zip(rows, exp_c_list, exp_steel)):
            if row["node"] != 4 + 5 * j:
                raise AssertionError(f"{form_key}[{j}].node")
            _assert_close(row["y_m"], j * _HY, 1e-15, 1e-15, f"{form_key}[{j}].y_m")
            _assert_close(row["Rx_concrete_N"], exp_c, 1e-12, 1e-9, f"{form_key}[{j}].Rx_concrete_N")
            _assert_close(row["Rx_steel_N"], exp_s, 1e-12, 1e-9, f"{form_key}[{j}].Rx_steel_N")
            _assert_close(row["Rx_N"], exp_c + exp_s, 1e-12, 1e-9, f"{form_key}[{j}].Rx_N")


def _indep_t3_internal_forces_full_2d(
    nodes: list[tuple[float, float]],
    elements: list[tuple[int, int, int]],
    bar_lengths: dict[int, float],
    u: list[float],
    formulation: str,
) -> list[float]:
    """Independent full 2D plane-stress (nu=0) T3 + axial rebar internal forces.

    Computes f_e = V_{c,e} * B_e^T * (D_c * B_e * u_e) + As * L_e * (Es * eps_xx) * b_e
    without assuming zero y-components.
    """
    f_int = [0.0] * (2 * len(nodes))
    d_diag = (_EC, _EC, 0.5 * _EC)  # plane stress with nu = 0: [Ec, Ec, G=Ec/2]
    t_unif = _T - _AS / _H

    for e_idx, (n1, n2, n3) in enumerate(elements):
        x1, y1 = nodes[n1]
        x2, y2 = nodes[n2]
        x3, y3 = nodes[n3]
        two_a = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = 0.5 * two_a
        gx = ((y2 - y3) / two_a, (y3 - y1) / two_a, (y1 - y2) / two_a)
        gy = ((x3 - x2) / two_a, (x1 - x3) / two_a, (x2 - x1) / two_a)
        dofs = (2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1, 2 * n3, 2 * n3 + 1)
        ue = [u[q] for q in dofs]

        exx = gx[0] * ue[0] + gx[1] * ue[2] + gx[2] * ue[4]
        eyy = gy[0] * ue[1] + gy[1] * ue[3] + gy[2] * ue[5]
        gxy = gy[0] * ue[0] + gx[0] * ue[1] + gy[1] * ue[2] + gx[1] * ue[3] + gy[2] * ue[4] + gx[2] * ue[5]

        sxx = d_diag[0] * exx
        syy = d_diag[1] * eyy
        sxy = d_diag[2] * gxy

        l_bar = bar_lengths.get(e_idx, 0.0)
        t_eff = (_T - _AS * l_bar / area) if formulation == "local" else t_unif
        vol_c = area * t_eff

        for local_i, nid in enumerate((n1, n2, n3)):
            f_int[2 * nid] += vol_c * (gx[local_i] * sxx + gy[local_i] * sxy)
            f_int[2 * nid + 1] += vol_c * (gy[local_i] * syy + gx[local_i] * sxy)
            if l_bar > 0.0:
                f_int[2 * nid] += _AS * l_bar * (_ES * exx) * gx[local_i]

    return f_int


class TestTie2DReferenceOracle(unittest.TestCase):
    def test_no_forbidden_imports_in_oracle(self) -> None:
        tree = ast.parse(ORACLE_PATH.read_text(encoding="utf-8"))
        forbidden = {
            "pilot",
            "reinforced",
            "catory",
            "plane",
            "solid",
            "plastic",
            "damage",
            "numpy",
            "scipy",
        }
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(imported.isdisjoint(forbidden), f"Forbidden imports: {imported & forbidden}")

    def test_cli_check_passes_and_rejects_mutation(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-I", str(ORACLE_PATH), "--check", str(REFERENCE_PATH)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            mutated = Path(tmp) / "mutated.json"
            data = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
            data["histories"]["elastic_concrete_ep_steel"]["steps"][3]["global"]["reaction_right_N"] += 1.0
            mutated.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            bad = subprocess.run(
                [sys.executable, "-I", str(ORACLE_PATH), "--check", str(mutated)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad.returncode, 0)

    def test_independent_full_field_verification_and_secant_definition(self) -> None:
        data = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
        verify_reference_independently(data)

        # Explicitly verify secant_N_per_m != R / u_bar after steel plasticization
        s4 = data["histories"]["elastic_concrete_ep_steel"]["steps"][4]
        chord = s4["global"]["reaction_right_N"] / s4["u_bar_m"]
        self.assertGreater(abs(s4["global"]["secant_N_per_m"] - chord), 1.0e7)

    def test_regeneration_resistant_mutation_detection(self) -> None:
        """Even if a buggy oracle regenerated reference.json, independent
        verification must catch every field mutation."""
        base = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))

        # Mutation A: Mazars concrete dissipation doubled (with work adjusted tautologically)
        mut_mazars = copy.deepcopy(base)
        for s in mut_mazars["histories"]["mazars_tension_concrete_ep_steel"]["steps"]:
            dc = s["concrete"]["dissipation_cum_J"]
            if dc > 0:
                s["concrete"]["dissipation_cum_J"] = 2.0 * dc
                s["global"]["dissipation_cum_J"] += dc
                s["global"]["external_work_cum_exact_J"] += dc
        with self.assertRaises(AssertionError):
            verify_reference_independently(mut_mazars)

        # Mutation B: Steel dissipation increment doubled (with work adjusted tautologically)
        mut_steel = copy.deepcopy(base)
        for s in mut_steel["histories"]["elastic_concrete_ep_steel"]["steps"]:
            ds = s["steel"]["dissipation_cum_J"]
            if ds > 0:
                s["steel"]["dissipation_cum_J"] = 2.0 * ds
                s["global"]["dissipation_cum_J"] += ds
                s["global"]["external_work_cum_exact_J"] += ds
        with self.assertRaises(AssertionError):
            verify_reference_independently(mut_steel)

        # Mutation C: Steel contribution in secant_N_per_m doubled
        mut_secant = copy.deepcopy(base)
        extra_steel_stiff = (_AS * _ES) / _L
        for s in mut_secant["histories"]["mazars_tension_concrete_ep_steel"]["steps"]:
            s["global"]["secant_N_per_m"] += extra_steel_stiff
        with self.assertRaises(AssertionError):
            verify_reference_independently(mut_secant)

        # Mutation D: Local nodal concrete reaction replaced by uniform smeared distribution
        mut_nodal = copy.deepcopy(base)
        mut_nodal["discrete_equilibrium_audit_at_elastic_step_3"]["formulation_1_local_net_volume"][
            "right_nodal_reactions_N"
        ] = copy.deepcopy(
            mut_nodal["discrete_equilibrium_audit_at_elastic_step_3"]["formulation_2_uniform_smeared_net"][
                "right_nodal_reactions_N"
            ]
        )
        with self.assertRaises(AssertionError):
            verify_reference_independently(mut_nodal)

        # Mutation E: Sign flip on u_bar_m or reaction_left_N
        mut_sign = copy.deepcopy(base)
        mut_sign["histories"]["elastic_concrete_ep_steel"]["steps"][1]["global"]["reaction_left_N"] *= -1.0
        with self.assertRaises(AssertionError):
            verify_reference_independently(mut_sign)

    def test_independent_full_2d_nontrivial_equilibrium(self) -> None:
        """Independently compute full 2D B^T D B nodal forces (no zero-y shortcut)
        on both the affine patch field and a non-trivial perturbed field."""
        g = oracle.PARAMS["geometry"]
        nodes_d, elements = oracle.build_structured_mesh(g["L_m"], g["H_m"], g["nx"], g["ny"])
        segs = oracle.clip_horizontal_bar_to_mesh(nodes_d, elements, g["y_bar_m"])
        nodes = [(float(x), float(y)) for x, y in nodes_d]
        bar_lengths = {int(s["element"]): float(s["length"]) for s in segs}

        eps = 1.0e-3
        u_affine = [0.0] * (2 * len(nodes))
        for i, (x, _) in enumerate(nodes):
            u_affine[2 * i] = eps * x

        free_x = [i for i, (x, _) in enumerate(nodes) if 0.0 < x < _L]
        for form in ("local", "uniform"):
            f_aff = _indep_t3_internal_forces_full_2d(nodes, elements, bar_lengths, u_affine, form)
            self.assertLess(max(abs(f_aff[2 * i]) for i in free_x), 1e-9)
            self.assertLess(max(abs(f_aff[2 * i + 1]) for i in range(len(nodes))), 1e-9)

            u_pert = list(u_affine)
            u_pert[2 * 7] += 1.5e-4
            u_pert[2 * 7 + 1] -= 2.0e-4
            u_pert[2 * 12] -= 1.0e-4
            u_pert[2 * 12 + 1] += 1.2e-4
            f_pert = _indep_t3_internal_forces_full_2d(nodes, elements, bar_lengths, u_pert, form)
            self.assertGreater(max(abs(f_pert[2 * i]) for i in free_x), 1.0e3)
            self.assertGreater(max(abs(f_pert[2 * i + 1]) for i in range(len(nodes))), 1.0e3)
            sum_fx = sum(f_pert[2 * i] for i in range(len(nodes)))
            sum_fy = sum(f_pert[2 * i + 1] for i in range(len(nodes)))
            sum_m = sum(
                nodes[i][0] * f_pert[2 * i + 1] - nodes[i][1] * f_pert[2 * i]
                for i in range(len(nodes))
            )
            self.assertLess(abs(sum_fx), 1e-7)
            self.assertLess(abs(sum_fy), 1e-7)
            self.assertLess(abs(sum_m), 1e-7)

    def test_mesh_topology_bar_clipping_and_volume_conservation(self) -> None:
        g = oracle.PARAMS["geometry"]
        nodes, elements = oracle.build_structured_mesh(g["L_m"], g["H_m"], g["nx"], g["ny"])
        self.assertEqual(len(nodes), 20)
        self.assertEqual(len(elements), 24)

        total_area = sum((oracle.triangle_area(nodes, tri) for tri in elements), Decimal(0))
        self.assertEqual(total_area, g["L_m"] * g["H_m"])
        for tri in elements:
            self.assertEqual(oracle.triangle_area(nodes, tri), Decimal("0.005"))

        segments = oracle.clip_horizontal_bar_to_mesh(nodes, elements, g["y_bar_m"])
        self.assertEqual(len(segments), 8)
        self.assertEqual(sum((s["length"] for s in segments), Decimal(0)), g["L_m"])
        for seg in segments:
            self.assertEqual(seg["length"], Decimal("0.10"))
            for lam in seg["lambda_p"] + seg["lambda_q"]:
                self.assertGreaterEqual(lam, Decimal(0))
                self.assertLessEqual(lam, Decimal(1))

        with self.assertRaises(ValueError):
            oracle.clip_horizontal_bar_to_mesh(nodes, elements, Decimal("0.05"))

    def test_discrete_equilibrium_and_moments_for_both_formulations_all_steps(self) -> None:
        g = oracle.PARAMS["geometry"]
        nodes, elements = oracle.build_structured_mesh(g["L_m"], g["H_m"], g["nx"], g["ny"])
        segments = oracle.clip_horizontal_bar_to_mesh(nodes, elements, g["y_bar_m"])
        v_gross = g["L_m"] * g["H_m"] * g["t_m"]

        for mazars, strains in (
            (None, oracle.ELASTIC_CONCRETE_STRAINS),
            (oracle.PARAMS["concrete_mazars"], oracle.MAZARS_CONCRETE_STRAINS),
        ):
            steps = oracle.run_history(strains, mazars=mazars)
            for step in steps:
                sigma_c = step["concrete"]["stress_Pa"]
                sigma_s = step["steel"]["stress_Pa"]
                expected_r = step["global"]["reaction_right_N"]
                for formulation in ("local_net_volume", "uniform_smeared_net"):
                    eq = oracle.evaluate_discrete_nodal_forces(
                        nodes, elements, segments, g["t_m"], g["As_m2"],
                        sigma_c, sigma_s, formulation, g["H_m"]
                    )
                    self.assertEqual(
                        eq["total_concrete_volume_m3"] + eq["total_steel_volume_m3"],
                        v_gross,
                    )
                    self.assertLess(eq["max_free_residual_x_N"], Decimal("1e-40"))
                    self.assertLess(eq["max_free_residual_y_N"], Decimal("1e-40"))
                    self.assertLess(abs(eq["reaction_right_N"] - expected_r), Decimal("1e-40"))
                    self.assertLess(abs(eq["reaction_left_N"] + expected_r), Decimal("1e-40"))
                    self.assertLess(abs(eq["moment_right_about_mid_Nm"]), Decimal("1e-40"))
                    self.assertLess(abs(eq["moment_left_about_mid_Nm"]), Decimal("1e-40"))

    def test_local_reduction_limits_audit(self) -> None:
        data = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
        audit = data["discrete_equilibrium_audit_at_elastic_step_3"]["local_reduction_limits_audit"]

        self.assertEqual(audit["distorted_interior_node_uniaxial_telescoping"]["max_free_residual_x_N"], 0.0)
        self.assertGreater(
            len(audit["distorted_interior_node_uniaxial_telescoping"]["unique_concrete_thicknesses_m"]),
            2,
        )

        ts = audit["transverse_and_shear_non_cancellation"]
        self.assertAlmostEqual(ts["interior_max_residual_y_under_sigma_yy_local_net_N"], 1200.0, places=12)
        self.assertEqual(ts["interior_max_residual_y_under_sigma_yy_uniform_smeared_N"], 0.0)
        self.assertAlmostEqual(ts["interior_max_residual_x_under_sigma_xy_local_net_N"], 1200.0, places=12)
        self.assertEqual(ts["interior_max_residual_x_under_sigma_xy_uniform_smeared_N"], 0.0)

        self.assertAlmostEqual(audit["mesh_refinement_positivity_limit"]["hy_critical_m"], 0.003, places=15)
        self.assertLess(
            audit["mesh_refinement_positivity_limit"]["example_center_strip_thickness_m"],
            0.0,
        )

    def test_exact_rational_spot_checks_elastic_concrete_case(self) -> None:
        steps = oracle.run_history(oracle.ELASTIC_CONCRETE_STRAINS, mazars=None)
        with localcontext() as ctx:
            ctx.prec = oracle.PREC
            self.assertEqual(steps[1]["global"]["reaction_right_N"], Decimal("504000"))
            self.assertEqual(steps[1]["global"]["tangent_N_per_m"], Decimal("630000000"))
            self.assertEqual(steps[1]["global"]["dissipation_cum_J"], Decimal("0"))
            self.assertEqual(steps[1]["global"]["stored_energy_J"], Decimal("201.6"))

            dgamma_3 = Decimal(13) / Decimal(21200)
            sigma_s_3 = Decimal("500000000") + Decimal("2000000000") * dgamma_3
            r_3 = Decimal("0.0147") * Decimal("90000000") + Decimal("0.0003") * sigma_s_3
            kt_3 = (
                Decimal("0.0147") * Decimal("30000000000")
                + Decimal("0.0003") * (Decimal("210000000000") * Decimal("2000000000") / Decimal("212000000000"))
            ) / Decimal("0.80")
            self.assertEqual(steps[3]["steel"]["regime"], "plastic")
            self.assertLess(abs(steps[3]["global"]["reaction_right_N"] - r_3), Decimal("1e-40"))
            self.assertLess(abs(steps[3]["global"]["tangent_N_per_m"] - kt_3), Decimal("1e-35"))

            alpha_4 = Decimal(17) / Decimal(10600)
            sigma_s_6 = -Decimal("210000000000") * alpha_4
            self.assertEqual(steps[6]["steel"]["regime"], "elastic")
            self.assertEqual(steps[6]["concrete"]["stress_Pa"], Decimal(0))
            self.assertEqual(steps[6]["steel"]["alpha"], steps[4]["steel"]["alpha"])
            self.assertEqual(steps[6]["global"]["dissipation_step_J"], Decimal(0))
            self.assertLess(
                abs(steps[6]["global"]["reaction_right_N"] - Decimal("0.0003") * sigma_s_6),
                Decimal("1e-40"),
            )

            self.assertEqual(steps[7]["steel"]["regime"], "elastic")
            self.assertEqual(steps[7]["steel"]["alpha"], steps[4]["steel"]["alpha"])
            self.assertEqual(steps[7]["global"]["dissipation_step_J"], Decimal(0))
            self.assertEqual(steps[7]["global"]["tangent_N_per_m"], Decimal("630000000"))

    def test_consistent_tangent_against_central_finite_difference(self) -> None:
        h_eps = Decimal("1e-12")
        L_m = oracle.PARAMS["geometry"]["L_m"]
        du = h_eps * L_m

        for mazars, strains, check_indices in (
            (None, oracle.ELASTIC_CONCRETE_STRAINS, (1, 3, 5, 7)),
            (oracle.PARAMS["concrete_mazars"], oracle.MAZARS_CONCRETE_STRAINS, (1, 2, 4, 6)),
        ):
            base_steps = oracle.run_history(strains, mazars=mazars)
            for idx in check_indices:
                eps_0 = strains[idx]
                plus = oracle.run_history(strains[:idx] + [eps_0 + h_eps], mazars=mazars)[-1]
                minus = oracle.run_history(strains[:idx] + [eps_0 - h_eps], mazars=mazars)[-1]
                fd_tangent = (
                    plus["global"]["reaction_right_N"] - minus["global"]["reaction_right_N"]
                ) / (Decimal(2) * du)
                exact_tangent = base_steps[idx]["global"]["tangent_N_per_m"]
                scale = max(abs(exact_tangent), Decimal(1))
                rel_err = abs(fd_tangent - exact_tangent) / scale
                self.assertLess(rel_err, Decimal("1e-15"), f"idx={idx}, fd={fd_tangent}, exact={exact_tangent}")

    def test_mazars_unloading_freezes_damage_and_dissipation(self) -> None:
        steps = oracle.run_history(
            oracle.MAZARS_CONCRETE_STRAINS, mazars=oracle.PARAMS["concrete_mazars"]
        )
        self.assertEqual(steps[2]["concrete"]["regime"], "damage")
        self.assertLess(steps[2]["global"]["tangent_N_per_m"], Decimal(0))
        self.assertGreater(steps[2]["global"]["secant_N_per_m"], Decimal(0))

        for idx in (6, 7):
            self.assertEqual(steps[idx]["concrete"]["regime"], "secant")
            self.assertEqual(steps[idx]["concrete"]["damage"], steps[5]["concrete"]["damage"])
            self.assertEqual(steps[idx]["concrete"]["kappa"], steps[5]["concrete"]["kappa"])
            self.assertEqual(steps[idx]["steel"]["alpha"], steps[5]["steel"]["alpha"])
            self.assertEqual(steps[idx]["global"]["dissipation_step_J"], Decimal(0))


if __name__ == "__main__":
    unittest.main()
