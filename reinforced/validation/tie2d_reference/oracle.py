#!/usr/bin/env python3
"""Independent analytical Decimal oracle for a 2D T3 reinforced-concrete tie.

Computes exact patch-test reference values (reactions, consistent and secant
tangents, stored energies, dissipation, exact external work, and discrete T3
nodal equilibrium checks) for a rectangular 2D plane-stress concrete tie
reinforced by a straight perfectly bonded axial steel bar crossing multiple
T3 triangles.

Zero imports from any Catory solver, pilot, or third-party package: uses only
the Python standard library (`decimal`, `json`, `hashlib`, `argparse`, `pathlib`).
"""

from __future__ import annotations

import argparse
import decimal
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path
import sys

PREC = 50
SCHEMA_VERSION = 1

# Exact SI parameters (all terminating decimals)
PARAMS = {
    "geometry": {
        "L_m": Decimal("0.80"),
        "H_m": Decimal("0.15"),
        "t_m": Decimal("0.10"),
        "nx": 4,
        "ny": 3,
        "y_bar_m": Decimal("0.075"),
        "As_m2": Decimal("0.0003"),
    },
    "concrete_elastic": {
        "Ec_Pa": Decimal("30000000000"),
        "nu": Decimal("0"),
    },
    "concrete_mazars": {
        "Ec_Pa": Decimal("30000000000"),
        "nu": Decimal("0"),
        "K0": Decimal("0.0001"),
        "AT": Decimal("0.8"),
        "BT": Decimal("10000"),
    },
    "steel": {
        "Es_Pa": Decimal("210000000000"),
        "fy_Pa": Decimal("500000000"),
        "H_Pa": Decimal("2000000000"),
    },
}

# Prescribed axial strain histories (exact terminating decimals)
ELASTIC_CONCRETE_STRAINS = [
    Decimal("0"),
    Decimal("0.001"),
    Decimal("0.002"),
    Decimal("0.003"),
    Decimal("0.004"),
    Decimal("0.002"),
    Decimal("0"),
    Decimal("0.003"),
]

MAZARS_CONCRETE_STRAINS = [
    Decimal("0"),
    Decimal("0.00005"),
    Decimal("0.00025"),
    Decimal("0.001"),
    Decimal("0.003"),
    Decimal("0.004"),
    Decimal("0.001"),
    Decimal("0"),
]

TRANSVERSE_TEST_SIGMA_YY_PA = Decimal("1000000")  # 1 MPa audit stress for non-uniaxial check


def _f(val: Decimal) -> float:
    return float(val)


def build_structured_mesh(
    L_m: Decimal, H_m: Decimal, nx: int, ny: int
) -> tuple[list[tuple[Decimal, Decimal]], list[tuple[int, int, int]]]:
    """Build a structured nx x ny rectangular T3 mesh (CCW triangles, NE diagonals).

    Node indexing: row-major (iy * (nx + 1) + ix), 0-based.
    Each cell (ix, iy) is split by the SW->NE diagonal into:
      lower: (n00, n10, n11)
      upper: (n00, n11, n01)
    """
    with localcontext() as ctx:
        ctx.prec = PREC
        hx = L_m / Decimal(nx)
        hy = H_m / Decimal(ny)
        nodes: list[tuple[Decimal, Decimal]] = []
        for iy in range(ny + 1):
            y = hy * Decimal(iy)
            for ix in range(nx + 1):
                x = hx * Decimal(ix)
                nodes.append((x, y))

        elements: list[tuple[int, int, int]] = []
        stride = nx + 1
        for iy in range(ny):
            for ix in range(nx):
                n00 = iy * stride + ix
                n10 = n00 + 1
                n01 = (iy + 1) * stride + ix
                n11 = n01 + 1
                elements.append((n00, n10, n11))
                elements.append((n00, n11, n01))
        return nodes, elements


def triangle_area(
    nodes: list[tuple[Decimal, Decimal]], tri: tuple[int, int, int]
) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC
        x1, y1 = nodes[tri[0]]
        x2, y2 = nodes[tri[1]]
        x3, y3 = nodes[tri[2]]
        return ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)) / Decimal(2)


def barycentric(
    nodes: list[tuple[Decimal, Decimal]],
    tri: tuple[int, int, int],
    px: Decimal,
    py: Decimal,
) -> tuple[Decimal, Decimal, Decimal]:
    with localcontext() as ctx:
        ctx.prec = PREC
        x1, y1 = nodes[tri[0]]
        x2, y2 = nodes[tri[1]]
        x3, y3 = nodes[tri[2]]
        two_a = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        l1 = ((x2 - px) * (y3 - py) - (x3 - px) * (y2 - py)) / two_a
        l2 = ((x3 - px) * (y1 - py) - (x1 - px) * (y3 - py)) / two_a
        l3 = Decimal(1) - l1 - l2
        return (l1, l2, l3)


def clip_horizontal_bar_to_mesh(
    nodes: list[tuple[Decimal, Decimal]],
    elements: list[tuple[int, int, int]],
    y_bar: Decimal,
) -> list[dict[str, object]]:
    """Intersect a horizontal line y = y_bar with every triangle in the mesh.

    Returns ordered segments inside triangles where the bar has positive length.
    Raises ValueError if y_bar lies directly on a horizontal mesh edge.
    """
    with localcontext() as ctx:
        ctx.prec = PREC
        ys = {y for _, y in nodes}
        if y_bar in ys:
            raise ValueError(f"y_bar={y_bar} coincides with a horizontal mesh line")

        segments: list[dict[str, object]] = []
        for elem_idx, tri in enumerate(elements):
            pts = [nodes[i] for i in tri]
            xs: list[Decimal] = []
            for a_idx in range(3):
                x_a, y_a = pts[a_idx]
                x_b, y_b = pts[(a_idx + 1) % 3]
                if (y_a < y_bar < y_b) or (y_b < y_bar < y_a):
                    t_param = (y_bar - y_a) / (y_b - y_a)
                    xs.append(x_a + t_param * (x_b - x_a))
                elif y_a == y_bar and y_b != y_bar:
                    xs.append(x_a)
            if len(xs) < 2:
                continue
            x_min = min(xs)
            x_max = max(xs)
            length = x_max - x_min
            if length <= 0:
                continue
            l_p = barycentric(nodes, tri, x_min, y_bar)
            l_q = barycentric(nodes, tri, x_max, y_bar)
            segments.append(
                {
                    "element": elem_idx,
                    "tri": tri,
                    "x_start": x_min,
                    "x_end": x_max,
                    "y": y_bar,
                    "length": length,
                    "lambda_p": l_p,
                    "lambda_q": l_q,
                }
            )
        segments.sort(key=lambda s: s["x_start"])
        return segments


def evaluate_discrete_nodal_forces(
    nodes: list[tuple[Decimal, Decimal]],
    elements: list[tuple[int, int, int]],
    segments: list[dict[str, object]],
    t_m: Decimal,
    As_m2: Decimal,
    sigma_c_Pa: Decimal,
    sigma_s_Pa: Decimal,
    formulation: str,
    H_m: Decimal,
) -> dict[str, object]:
    """Evaluate exact discrete T3 + embedded-rebar internal nodal forces.

    Under the affine patch field u_x = eps * x, u_y = 0 with nu = 0:
      - Concrete stress is uniform: (sigma_c_Pa, 0, 0)
      - Steel axial force is uniform: N_s = As_m2 * sigma_s_Pa along +e_x

    Formulations:
      - 'local_net_volume': V_{c,e} = A_e * t - As * L_e, so t_{c,e} = V_{c,e} / A_e
      - 'uniform_smeared_net': t_{c,e} = t - As / H for all elements
    """
    with localcontext() as ctx:
        ctx.prec = PREC
        n_nodes = len(nodes)
        fx_c = [Decimal(0)] * n_nodes
        fy_c = [Decimal(0)] * n_nodes
        fx_s = [Decimal(0)] * n_nodes
        fy_s = [Decimal(0)] * n_nodes

        bar_len_by_elem: dict[int, Decimal] = {}
        for seg in segments:
            e_idx = int(seg["element"])
            bar_len_by_elem[e_idx] = bar_len_by_elem.get(e_idx, Decimal(0)) + seg["length"]

        t_net_uniform = t_m - As_m2 / H_m
        concrete_volumes: list[Decimal] = []
        thicknesses: list[Decimal] = []

        for e_idx, tri in enumerate(elements):
            area = triangle_area(nodes, tri)
            if area <= 0:
                raise ValueError(f"Non-positive triangle area at element {e_idx}")
            l_bar = bar_len_by_elem.get(e_idx, Decimal(0))
            if formulation == "local_net_volume":
                v_c = area * t_m - As_m2 * l_bar
                if v_c <= 0:
                    raise ValueError(f"Non-positive net concrete volume at element {e_idx}: {v_c}")
                t_eff = v_c / area
            elif formulation == "uniform_smeared_net":
                t_eff = t_net_uniform
                v_c = area * t_eff
            else:
                raise ValueError(f"Unknown formulation: {formulation}")
            concrete_volumes.append(v_c)
            thicknesses.append(t_eff)

            # Exact T3 concrete internal nodal forces for sigma = (sigma_c, 0, 0):
            # f_{c,ix} = V_{c,e} * ((y_j - y_k) / (2 A_e)) * sigma_c = (t_eff / 2) * (y_j - y_k) * sigma_c
            # f_{c,iy} = 0
            for local_i in range(3):
                ni = tri[local_i]
                nj = tri[(local_i + 1) % 3]
                nk = tri[(local_i + 2) % 3]
                yj = nodes[nj][1]
                yk = nodes[nk][1]
                fx_c[ni] += (t_eff * (yj - yk) * sigma_c_Pa) / Decimal(2)

        n_s = As_m2 * sigma_s_Pa
        for seg in segments:
            tri = seg["tri"]
            l_p = seg["lambda_p"]
            l_q = seg["lambda_q"]
            for local_i in range(3):
                ni = tri[local_i]
                # f_{s,ix} = N_s * (lambda_i(Q) - lambda_i(P))
                fx_s[ni] += n_s * (l_q[local_i] - l_p[local_i])

        fx_tot = [fx_c[i] + fx_s[i] for i in range(n_nodes)]
        fy_tot = [fy_c[i] + fy_s[i] for i in range(n_nodes)]

        x_min = min(x for x, _ in nodes)
        x_max = max(x for x, _ in nodes)

        left_nodes = [i for i, (x, _) in enumerate(nodes) if x == x_min]
        right_nodes = [i for i, (x, _) in enumerate(nodes) if x == x_max]
        free_x_nodes = [i for i, (x, _) in enumerate(nodes) if x != x_min and x != x_max]
        # Only node 0 at (0, 0) is fixed in y to remove rigid y-translation
        free_y_nodes = [i for i in range(n_nodes) if i != 0]

        max_free_rx = max((abs(fx_tot[i]) for i in free_x_nodes), default=Decimal(0))
        max_free_ry = max((abs(fy_tot[i]) for i in free_y_nodes), default=Decimal(0))
        max_free_steel_rx = max((abs(fx_s[i]) for i in free_x_nodes), default=Decimal(0))
        max_free_concrete_rx = max((abs(fx_c[i]) for i in free_x_nodes), default=Decimal(0))

        sum_left_x = sum((fx_tot[i] for i in left_nodes), Decimal(0))
        sum_right_x = sum((fx_tot[i] for i in right_nodes), Decimal(0))
        y_mid = H_m / Decimal(2)
        moment_right = sum(((nodes[i][1] - y_mid) * fx_tot[i] for i in right_nodes), Decimal(0))
        moment_left = sum(((nodes[i][1] - y_mid) * fx_tot[i] for i in left_nodes), Decimal(0))

        return {
            "formulation": formulation,
            "total_concrete_volume_m3": sum(concrete_volumes, Decimal(0)),
            "total_steel_volume_m3": sum((As_m2 * s["length"] for s in segments), Decimal(0)),
            "unique_concrete_thicknesses_m": sorted({float(t_val) for t_val in thicknesses}),
            "max_free_residual_x_N": max_free_rx,
            "max_free_residual_y_N": max_free_ry,
            "max_free_concrete_residual_x_N": max_free_concrete_rx,
            "max_free_steel_residual_x_N": max_free_steel_rx,
            "reaction_left_N": sum_left_x,
            "reaction_right_N": sum_right_x,
            "moment_right_about_mid_Nm": moment_right,
            "moment_left_about_mid_Nm": moment_left,
            "right_nodal_reactions_N": [
                {"node": i, "y_m": nodes[i][1], "Rx_N": fx_tot[i], "Rx_concrete_N": fx_c[i], "Rx_steel_N": fx_s[i]}
                for i in sorted(right_nodes, key=lambda idx: nodes[idx][1])
            ],
        }


def _mazars_keep(kappa: Decimal, K0: Decimal, AT: Decimal, BT: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC
        if kappa <= K0:
            return Decimal(1)
        return (Decimal(1) - AT) * (K0 / kappa) + AT * (-(BT * (kappa - K0))).exp()


def _mazars_d_prime(kappa: Decimal, K0: Decimal, AT: Decimal, BT: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC
        if kappa <= K0:
            return Decimal(0)
        return (Decimal(1) - AT) * (K0 / (kappa * kappa)) + AT * BT * (-(BT * (kappa - K0))).exp()


def _mazars_dissipation_antiderivative(
    kappa: Decimal, Ec: Decimal, K0: Decimal, AT: Decimal, BT: Decimal
) -> Decimal:
    """Exact antiderivative of 0.5 * Ec * kappa^2 * D'(kappa) for kappa >= K0."""
    with localcontext() as ctx:
        ctx.prec = PREC
        term1 = (Decimal(1) - AT) * K0 * kappa
        if BT == 0:
            term2 = Decimal(0)
        else:
            inv_bt = Decimal(1) / BT
            poly = kappa * kappa + Decimal(2) * kappa * inv_bt + Decimal(2) * inv_bt * inv_bt
            term2 = -AT * poly * (-(BT * (kappa - K0))).exp()
        return (Ec / Decimal(2)) * (term1 + term2)


def _mazars_dissipation_density_increment(
    kappa_prev: Decimal,
    kappa_new: Decimal,
    Ec: Decimal,
    K0: Decimal,
    AT: Decimal,
    BT: Decimal,
) -> Decimal:
    """Exact continuous damage dissipation density integral_{kappa_prev}^{kappa_new} 0.5 Ec k^2 D'(k) dk."""
    with localcontext() as ctx:
        ctx.prec = PREC
        if kappa_new <= kappa_prev or kappa_new <= K0:
            return Decimal(0)
        low = max(kappa_prev, K0)
        return _mazars_dissipation_antiderivative(
            kappa_new, Ec, K0, AT, BT
        ) - _mazars_dissipation_antiderivative(low, Ec, K0, AT, BT)


def _steel_step(
    eps_prev: Decimal,
    eps: Decimal,
    eps_p_prev: Decimal,
    alpha_prev: Decimal,
    Es: Decimal,
    fy: Decimal,
    H: Decimal,
) -> dict[str, object]:
    """Exact 1D elastoplastic steel update with linear isotropic hardening."""
    with localcontext() as ctx:
        ctx.prec = PREC
        yield_prev = fy + H * alpha_prev
        sigma_tr = Es * (eps - eps_p_prev)
        f_tr = abs(sigma_tr) - yield_prev

        if f_tr <= 0:
            eps_p = eps_p_prev
            alpha = alpha_prev
            dgamma = Decimal(0)
            sigma = sigma_tr
            yield_cur = yield_prev
            tangent = Es
            regime = "elastic"
            # Exact stress integral over linear elastic segment [eps_prev, eps]:
            sigma_prev = Es * (eps_prev - eps_p_prev)
            work_density_step = (sigma_prev + sigma) * (eps - eps_prev) / Decimal(2)
        else:
            sgn = Decimal(1) if sigma_tr > 0 else Decimal(-1)
            dgamma = f_tr / (Es + H)
            eps_p = eps_p_prev + sgn * dgamma
            alpha = alpha_prev + dgamma
            yield_cur = fy + H * alpha
            sigma = sgn * yield_cur
            tangent = (Es * H) / (Es + H)
            regime = "plastic"
            # Exact piecewise-linear work integral from eps_prev to eps:
            # First reach yield boundary at eps_y = eps_p_prev + sgn * (yield_prev / Es),
            # then plastic segment from eps_y to eps with slope Es*H/(Es+H).
            sigma_prev = Es * (eps_prev - eps_p_prev)
            eps_y = eps_p_prev + sgn * (yield_prev / Es)
            sigma_y = sgn * yield_prev
            w_el = (sigma_prev + sigma_y) * (eps_y - eps_prev) / Decimal(2)
            w_pl = (sigma_y + sigma) * (eps - eps_y) / Decimal(2)
            work_density_step = w_el + w_pl

        psi = (sigma * sigma) / (Decimal(2) * Es) + (H * alpha * alpha) / Decimal(2)
        diss_step = fy * dgamma
        diss_cum = fy * alpha
        return {
            "stress_Pa": sigma,
            "yield_Pa": yield_cur,
            "plastic_strain": eps_p,
            "alpha": alpha,
            "dgamma": dgamma,
            "tangent_Pa": tangent,
            "regime": regime,
            "energy_density_J_m3": psi,
            "dissipation_density_step_J_m3": diss_step,
            "dissipation_density_cum_J_m3": diss_cum,
            "work_density_step_J_m3": work_density_step,
        }


def _concrete_step(
    eps_prev: Decimal,
    eps: Decimal,
    kappa_prev: Decimal,
    Ec: Decimal,
    mazars: dict[str, Decimal] | None,
) -> dict[str, object]:
    """Exact uniaxial concrete update (elastic or Mazars tension branch, nu=0)."""
    with localcontext() as ctx:
        ctx.prec = PREC
        if mazars is None:
            sigma = Ec * eps
            sigma_prev = Ec * eps_prev
            psi = (Ec * eps * eps) / Decimal(2)
            work_step = (sigma_prev + sigma) * (eps - eps_prev) / Decimal(2)
            return {
                "kappa": Decimal(0),
                "damage": Decimal(0),
                "stress_Pa": sigma,
                "tangent_Pa": Ec,
                "secant_Pa": Ec,
                "regime": "elastic",
                "energy_density_J_m3": psi,
                "dissipation_density_step_J_m3": Decimal(0),
                "dissipation_density_cum_J_m3": Decimal(0),
                "work_density_step_J_m3": work_step,
            }

        K0 = mazars["K0"]
        AT = mazars["AT"]
        BT = mazars["BT"]
        kappa_new = max(kappa_prev, eps, Decimal(0))
        keep_prev = _mazars_keep(kappa_prev, K0, AT, BT)
        keep_new = _mazars_keep(kappa_new, K0, AT, BT)
        damage = Decimal(1) - keep_new
        secant = keep_new * Ec
        sigma = secant * eps

        if eps > kappa_prev and eps > K0:
            regime = "damage"
            d_prime = _mazars_d_prime(kappa_new, K0, AT, BT)
            tangent = secant - Ec * eps * d_prime
        elif kappa_new <= K0:
            regime = "elastic"
            tangent = Ec
        else:
            regime = "secant"
            tangent = secant

        psi_prev = (keep_prev * Ec * eps_prev * eps_prev) / Decimal(2)
        psi_new = (keep_new * Ec * eps * eps) / Decimal(2)
        diss_step = _mazars_dissipation_density_increment(kappa_prev, kappa_new, Ec, K0, AT, BT)
        diss_cum = _mazars_dissipation_density_increment(Decimal(0), kappa_new, Ec, K0, AT, BT)
        # Exact continuous work along monotone segment [eps_prev, eps]:
        # dW = d(psi) + d(Phi) identically on both fixed-D and damage-growing branches.
        work_step = (psi_new - psi_prev) + diss_step

        return {
            "kappa": kappa_new,
            "damage": damage,
            "stress_Pa": sigma,
            "tangent_Pa": tangent,
            "secant_Pa": secant,
            "regime": regime,
            "energy_density_J_m3": psi_new,
            "dissipation_density_step_J_m3": diss_step,
            "dissipation_density_cum_J_m3": diss_cum,
            "work_density_step_J_m3": work_step,
        }


def run_history(
    strains: list[Decimal],
    mazars: dict[str, Decimal] | None,
) -> list[dict[str, object]]:
    """Run an exact Decimal strain history and return detailed step records."""
    with localcontext() as ctx:
        ctx.prec = PREC
        g = PARAMS["geometry"]
        L_m = g["L_m"]
        H_m = g["H_m"]
        t_m = g["t_m"]
        As_m2 = g["As_m2"]
        Ac_net_m2 = H_m * t_m - As_m2
        Vc_net_m3 = Ac_net_m2 * L_m
        Vs_m3 = As_m2 * L_m

        Ec = PARAMS["concrete_mazars"]["Ec_Pa"] if mazars else PARAMS["concrete_elastic"]["Ec_Pa"]
        Es = PARAMS["steel"]["Es_Pa"]
        fy = PARAMS["steel"]["fy_Pa"]
        H = PARAMS["steel"]["H_Pa"]

        eps_prev = Decimal(0)
        kappa_prev = Decimal(0)
        eps_p_prev = Decimal(0)
        alpha_prev = Decimal(0)
        ext_work_cum = Decimal(0)

        steps: list[dict[str, object]] = []
        for idx, eps in enumerate(strains):
            c = _concrete_step(eps_prev, eps, kappa_prev, Ec, mazars)
            s = _steel_step(eps_prev, eps, eps_p_prev, alpha_prev, Es, fy, H)

            u_bar = eps * L_m
            force_c = Ac_net_m2 * c["stress_Pa"]
            force_s = As_m2 * s["stress_Pa"]
            reaction_right = force_c + force_s
            reaction_left = -reaction_right

            tangent_global = (Ac_net_m2 * c["tangent_Pa"] + As_m2 * s["tangent_Pa"]) / L_m
            secant_global = (Ac_net_m2 * c["secant_Pa"] + As_m2 * Es) / L_m

            u_c = Vc_net_m3 * c["energy_density_J_m3"]
            u_s = Vs_m3 * s["energy_density_J_m3"]
            u_tot = u_c + u_s

            diss_c_step = Vc_net_m3 * c["dissipation_density_step_J_m3"]
            diss_c_cum = Vc_net_m3 * c["dissipation_density_cum_J_m3"]
            diss_s_step = Vs_m3 * s["dissipation_density_step_J_m3"]
            diss_s_cum = Vs_m3 * s["dissipation_density_cum_J_m3"]
            diss_step = diss_c_step + diss_s_step
            diss_cum = diss_c_cum + diss_s_cum

            w_step = Vc_net_m3 * c["work_density_step_J_m3"] + Vs_m3 * s["work_density_step_J_m3"]
            ext_work_cum += w_step
            energy_balance_error = ext_work_cum - (u_tot + diss_cum)

            steps.append(
                {
                    "step": idx,
                    "u_bar_m": u_bar,
                    "strain": eps,
                    "concrete": {
                        "regime": c["regime"],
                        "kappa": c["kappa"],
                        "damage": c["damage"],
                        "stress_Pa": c["stress_Pa"],
                        "tangent_Pa": c["tangent_Pa"],
                        "secant_Pa": c["secant_Pa"],
                        "force_N": force_c,
                        "energy_density_J_m3": c["energy_density_J_m3"],
                        "stored_energy_J": u_c,
                        "dissipation_step_J": diss_c_step,
                        "dissipation_cum_J": diss_c_cum,
                    },
                    "steel": {
                        "regime": s["regime"],
                        "stress_Pa": s["stress_Pa"],
                        "yield_Pa": s["yield_Pa"],
                        "plastic_strain": s["plastic_strain"],
                        "alpha": s["alpha"],
                        "tangent_Pa": s["tangent_Pa"],
                        "force_N": force_s,
                        "energy_density_J_m3": s["energy_density_J_m3"],
                        "stored_energy_J": u_s,
                        "dissipation_step_J": diss_s_step,
                        "dissipation_cum_J": diss_s_cum,
                    },
                    "global": {
                        "reaction_right_N": reaction_right,
                        "reaction_left_N": reaction_left,
                        "reaction_y_N": Decimal(0),
                        "tangent_N_per_m": tangent_global,
                        "secant_N_per_m": secant_global,
                        "stored_energy_J": u_tot,
                        "dissipation_step_J": diss_step,
                        "dissipation_cum_J": diss_cum,
                        "external_work_step_exact_J": w_step,
                        "external_work_cum_exact_J": ext_work_cum,
                        "energy_balance_error_J": energy_balance_error,
                    },
                }
            )

            eps_prev = eps
            kappa_prev = c["kappa"]
            eps_p_prev = s["plastic_strain"]
            alpha_prev = s["alpha"]

        return steps


def _to_json_value(obj: object) -> object:
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _to_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_value(v) for v in obj]
    return obj


def generate_reference_data() -> dict[str, object]:
    """Generate the complete deterministic reference dictionary."""
    with localcontext() as ctx:
        ctx.prec = PREC
        g = PARAMS["geometry"]
        L_m = g["L_m"]
        H_m = g["H_m"]
        t_m = g["t_m"]
        nx = g["nx"]
        ny = g["ny"]
        y_bar = g["y_bar_m"]
        As_m2 = g["As_m2"]

        hx = L_m / Decimal(nx)
        hy = H_m / Decimal(ny)
        A_gross = H_m * t_m
        Ac_net = A_gross - As_m2
        V_gross = A_gross * L_m
        Vc_net = Ac_net * L_m
        Vs = As_m2 * L_m
        t_c_mid = t_m - As_m2 / hy
        t_c_net_uniform = t_m - As_m2 / H_m

        nodes, elements = build_structured_mesh(L_m, H_m, nx, ny)
        segments = clip_horizontal_bar_to_mesh(nodes, elements, y_bar)

        elastic_steps = run_history(ELASTIC_CONCRETE_STRAINS, mazars=None)
        mazars_steps = run_history(MAZARS_CONCRETE_STRAINS, mazars=PARAMS["concrete_mazars"])

        # Discrete patch-equilibrium audit at representative elastic-plastic step (step 3 of elastic case)
        audit_step = elastic_steps[3]
        sigma_c_ref = audit_step["concrete"]["stress_Pa"]
        sigma_s_ref = audit_step["steel"]["stress_Pa"]

        eq_local = evaluate_discrete_nodal_forces(
            nodes, elements, segments, t_m, As_m2, sigma_c_ref, sigma_s_ref, "local_net_volume", H_m
        )
        eq_uniform = evaluate_discrete_nodal_forces(
            nodes, elements, segments, t_m, As_m2, sigma_c_ref, sigma_s_ref, "uniform_smeared_net", H_m
        )

        # Local-reduction limits audit:
        # (a) Distorted mesh under pure uniaxial stress: exact telescoping identity still holds.
        nodes_dist = list(nodes)
        nodes_dist[7] = (Decimal("0.40"), Decimal("0.055"))
        segs_dist = clip_horizontal_bar_to_mesh(nodes_dist, elements, y_bar)
        eq_dist_uniaxial = evaluate_discrete_nodal_forces(
            nodes_dist, elements, segs_dist, t_m, As_m2, sigma_c_ref, sigma_s_ref, "local_net_volume", H_m
        )

        # (b) Uniform transverse stress sigma_yy = 1 MPa and shear stress sigma_xy = 1 MPa
        # on the reference mesh: non-uniform local thickness breaks interior equilibrium
        # whenever sigma_yy != 0 or sigma_xy != 0.
        def _max_interior_res_for_stress(
            thickness_by_elem: list[Decimal], sxx: Decimal, syy: Decimal, sxy: Decimal
        ) -> tuple[Decimal, Decimal]:
            fx = [Decimal(0)] * len(nodes)
            fy = [Decimal(0)] * len(nodes)
            for e_idx, tri in enumerate(elements):
                t_eff = thickness_by_elem[e_idx]
                for local_i in range(3):
                    ni = tri[local_i]
                    nj = tri[(local_i + 1) % 3]
                    nk = tri[(local_i + 2) % 3]
                    xj, yj = nodes[nj]
                    xk, yk = nodes[nk]
                    # B_i^T * [sxx, syy, sxy]^T * V_e = (t_eff / 2) * [(yj-yk)*sxx + (xk-xj)*sxy, (xk-xj)*syy + (yj-yk)*sxy]
                    fx[ni] += (t_eff * ((yj - yk) * sxx + (xk - xj) * sxy)) / Decimal(2)
                    fy[ni] += (t_eff * ((xk - xj) * syy + (yj - yk) * sxy)) / Decimal(2)
            interior = [
                i for i, (x, y) in enumerate(nodes)
                if Decimal(0) < x < L_m and Decimal(0) < y < H_m
            ]
            return (
                max((abs(fx[i]) for i in interior), default=Decimal(0)),
                max((abs(fy[i]) for i in interior), default=Decimal(0)),
            )

        bar_len_map = {int(s["element"]): s["length"] for s in segments}
        t_local_list = [
            (triangle_area(nodes, tri) * t_m - As_m2 * bar_len_map.get(e_idx, Decimal(0)))
            / triangle_area(nodes, tri)
            for e_idx, tri in enumerate(elements)
        ]
        t_uniform_list = [t_c_net_uniform] * len(elements)
        _, transverse_res_local = _max_interior_res_for_stress(
            t_local_list, Decimal(0), TRANSVERSE_TEST_SIGMA_YY_PA, Decimal(0)
        )
        _, transverse_res_uniform = _max_interior_res_for_stress(
            t_uniform_list, Decimal(0), TRANSVERSE_TEST_SIGMA_YY_PA, Decimal(0)
        )
        shear_res_local_x, _ = _max_interior_res_for_stress(
            t_local_list, Decimal(0), Decimal(0), TRANSVERSE_TEST_SIGMA_YY_PA
        )
        shear_res_uniform_x, _ = _max_interior_res_for_stress(
            t_uniform_list, Decimal(0), Decimal(0), TRANSVERSE_TEST_SIGMA_YY_PA
        )

        # (c) Positivity threshold under mesh refinement: hy_min = As / t
        hy_critical_m = As_m2 / t_m
        ny_negative_example = int((H_m / hy_critical_m)) + 1
        if ny_negative_example % 2 == 0:
            ny_negative_example += 1
        hy_neg = H_m / Decimal(ny_negative_example)
        t_mid_neg = t_m - As_m2 / hy_neg

        script_bytes = Path(__file__).read_bytes()
        script_sha256 = hashlib.sha256(script_bytes).hexdigest()

        return {
            "schema_version": SCHEMA_VERSION,
            "oracle": {
                "name": "tie2d_reference_decimal_oracle",
                "decimal_precision": PREC,
                "generator_sha256": script_sha256,
                "status": "analytical_patch_reference_only_no_fe_run_no_experimental_validation",
            },
            "units": {
                "length": "m",
                "area": "m^2",
                "volume": "m^3",
                "stress_and_modulus": "Pa",
                "force": "N",
                "tangent": "N/m",
                "energy_and_dissipation": "J",
                "energy_density": "J/m^3",
                "strain_and_damage": "dimensionless",
            },
            "definitions": {
                "tangent_N_per_m": (
                    "Consistent algorithmic tangent dR_x(L)/du_bar = "
                    "(Ac_net * d(sigma_c)/d(eps) + As * d(sigma_s)/d(eps)) / L."
                ),
                "secant_N_per_m": (
                    "Secant-concrete + elastic-steel operator stiffness "
                    "K_S = (Ac_net * (1 - D) * Ec + As * Es) / L. "
                    "After steel plasticization (eps_p != 0), K_S differs from the "
                    "chord ratio R_x(L) / u_bar (which is undefined at u_bar = 0)."
                ),
                "y_components_zero_by_hypothesis": (
                    "Under nu = 0, affine u_x = eps*x, u_y = 0, and axial bar e = (1, 0), "
                    "sigma_yy = sigma_xy = 0 and f_{s,y} = 0 identically; nodal y-forces vanish."
                ),
            },
            "geometry": _to_json_value(
                {
                    "L_m": L_m,
                    "H_m": H_m,
                    "t_m": t_m,
                    "nx": nx,
                    "ny": ny,
                    "hx_m": hx,
                    "hy_m": hy,
                    "node_count": len(nodes),
                    "element_count": len(elements),
                    "free_dof_count": 2 * len(nodes) - 2 * (ny + 1) - 1,
                    "y_bar_m": y_bar,
                    "bar_segment_count": len(segments),
                    "bar_segment_length_m": hx / Decimal(2),
                    "As_m2": As_m2,
                    "A_gross_m2": A_gross,
                    "Ac_net_m2": Ac_net,
                    "reinforcement_ratio": As_m2 / A_gross,
                    "V_gross_m3": V_gross,
                    "Vc_net_m3": Vc_net,
                    "Vs_m3": Vs,
                    "t_concrete_outer_strips_m": t_m,
                    "t_concrete_center_strip_local_net_m": t_c_mid,
                    "t_concrete_uniform_smeared_net_m": t_c_net_uniform,
                }
            ),
            "boundary_conditions": {
                "left_x_0": "u_x = 0 for all nodes on x = 0",
                "right_x_L": "u_x = u_bar = eps * L for all nodes on x = L",
                "rigid_y_pin": "u_y = 0 at node 0 = (0, 0) only",
                "top_and_bottom_edges": "traction-free (y = 0 and y = H)",
                "exact_patch_field": "u_x(x, y) = eps * x, u_y(x, y) = 0",
            },
            "materials": _to_json_value(
                {
                    "concrete_elastic": PARAMS["concrete_elastic"],
                    "concrete_mazars": PARAMS["concrete_mazars"],
                    "steel": PARAMS["steel"],
                }
            ),
            "discrete_equilibrium_audit_at_elastic_step_3": _to_json_value(
                {
                    "strain": audit_step["strain"],
                    "sigma_c_Pa": sigma_c_ref,
                    "sigma_s_Pa": sigma_s_ref,
                    "formulation_1_local_net_volume": eq_local,
                    "formulation_2_uniform_smeared_net": eq_uniform,
                    "local_reduction_limits_audit": {
                        "distorted_interior_node_uniaxial_telescoping": {
                            "shifted_node": 7,
                            "shifted_coords_m": [Decimal("0.40"), Decimal("0.055")],
                            "unique_concrete_thicknesses_m": eq_dist_uniaxial["unique_concrete_thicknesses_m"],
                            "max_free_residual_x_N": eq_dist_uniaxial["max_free_residual_x_N"],
                            "note": (
                                "Under pure uniaxial sigma=(sigma_c,0,0), L_e * dN_i/dx = lambda_i(Q)-lambda_i(P) "
                                "telescopes identically across interior edges even on a distorted mesh."
                            ),
                        },
                        "transverse_and_shear_non_cancellation": {
                            "test_stress_Pa": TRANSVERSE_TEST_SIGMA_YY_PA,
                            "interior_max_residual_y_under_sigma_yy_local_net_N": transverse_res_local,
                            "interior_max_residual_y_under_sigma_yy_uniform_smeared_N": transverse_res_uniform,
                            "interior_max_residual_x_under_sigma_xy_local_net_N": shear_res_local_x,
                            "interior_max_residual_x_under_sigma_xy_uniform_smeared_N": shear_res_uniform_x,
                            "note": (
                                "Non-uniform local concrete thickness breaks interior equilibrium as soon as "
                                "sigma_yy != 0 or sigma_xy != 0 (e.g., nu > 0 with transverse constraint or 2D bending/shear)."
                            ),
                        },
                        "mesh_refinement_positivity_limit": {
                            "hy_critical_m": hy_critical_m,
                            "example_ny_violating_positivity": ny_negative_example,
                            "example_hy_m": hy_neg,
                            "example_center_strip_thickness_m": t_mid_neg,
                            "note": (
                                "Local subtraction V_{c,e} = A_e*t - As*L_e becomes non-positive whenever "
                                "hy <= As/t (or A_e <= As*L_e/t on general meshes)."
                            ),
                        },
                    },
                }
            ),
            "tolerances": {
                "displacement_rel": 1e-12,
                "displacement_abs_m": 1e-15,
                "reaction_rel": 1e-12,
                "reaction_abs_N": 1e-9,
                "tangent_analytical_rel": 1e-11,
                "tangent_fd_f64_rel": 1e-8,
                "energy_and_dissipation_rel": 1e-12,
                "energy_and_dissipation_abs_J": 1e-12,
                "free_nodal_residual_rel_to_reaction": 1e-12,
                "newton_step_or_polish_note": (
                    "Because cond(K_ff) is ~5.6e3 to 1.2e4 on this 4x3 mesh, stopping Newton "
                    "at |r_free|_inf <= 1e-12 * max(|R_x(L)|, 1 N) alone is insufficient to "
                    "guarantee the 1e-12 displacement tolerance at steps 4-7 (errors up to "
                    "3.6e-14 m observed). Require a tighter step criterion (||du_free||_inf "
                    "<= 1e-14 * max(u_bar, 1 m)) or 1-2 polishing iterations without relaxing "
                    "the reference tolerances."
                ),
            },
            "histories": {
                "elastic_concrete_ep_steel": {
                    "description": (
                        "Primary exact rational patch reference: linear elastic plane-stress "
                        "concrete (nu=0) + elastoplastic axial steel with linear isotropic "
                        "hardening. Covers elastic loading, steel yielding/hardening, partial "
                        "unloading, full unloading to u_bar=0 (residual state), and elastic reloading."
                    ),
                    "steps": _to_json_value(elastic_steps),
                },
                "mazars_tension_concrete_ep_steel": {
                    "description": (
                        "Justified optional companion reference: local Mazars tension-damage "
                        "concrete (nu=0, K0=1e-4, AT=0.8, BT=10000) + elastoplastic axial steel. "
                        "Under displacement control, the homogeneous affine field remains an exact "
                        "discrete equilibrium branch, but at step 2 (eps=2.5e-4) concrete softening "
                        "makes both K_T < 0 and K_ff indefinite (3 negative eigenvalues observed) "
                        "and makes the unrelaxed local secant fixed point unstable (spectral radius "
                        "~1.33, bifurcating to R ~ 41128 N instead of 44250 N despite a converged "
                        "residual): require checking the affine displacement field and recommend a "
                        "pivoted direct tangent solver with tangent or affine predictor. No claim "
                        "of unique or mesh-independent localization is made."
                    ),
                    "min_global_tangent_N_per_m": _f(
                        min(s["global"]["tangent_N_per_m"] for s in mazars_steps)
                    ),
                    "steps": _to_json_value(mazars_steps),
                },
            },
        }


def serialize_reference(data: dict[str, object]) -> str:
    return json.dumps(data, indent=2, sort_keys=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify the 2D reinforced-concrete tie analytical reference JSON."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", type=Path, help="Write deterministic reference JSON to PATH.")
    group.add_argument("--check", type=Path, help="Verify PATH matches regenerated JSON byte-for-byte.")
    args = parser.parse_args(argv)

    payload = serialize_reference(generate_reference_data())

    if args.write is not None:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(payload, encoding="utf-8")
        return 0

    assert args.check is not None
    if not args.check.is_file():
        print(f"tie2d_reference: missing file {args.check}", file=sys.stderr)
        return 2
    existing = args.check.read_text(encoding="utf-8")
    if existing != payload:
        print(f"tie2d_reference: {args.check} does not match regenerated oracle output", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
