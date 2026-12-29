"""End-to-end tests for the coupled T3 concrete + embedded rebar tie."""
import dataclasses
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("REINFORCED_BINARY", ROOT / "build" / "reinforced"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation" / "tie2d_compare"))
import pilot  # noqa: E402
import tie2d_adapter  # noqa: E402
import comparator as cmp_mod  # noqa: E402

EC = 30e9
NU = 0.0
ES = 210e9
FY = 500e6
H = 2e9
AS = 3e-4
THICKNESS = 0.1
LOADS = (0.0, 0.0008, 0.0016, 0.0024, 0.0032, 0.0016, 0.0, 0.0024)


def close(got, want, scale=1.0, tol=1e-8):
    return abs(got - want) <= tol * max(abs(got), abs(want), abs(scale), 1e-300)


def structured_mesh(nx, ny, width, height):
    nodes = [(width * i / nx, height * j / ny)
             for j in range(ny + 1) for i in range(nx + 1)]
    triangles = []
    for j in range(ny):
        for i in range(nx):
            n0 = j * (nx + 1) + i
            n1 = n0 + 1
            n2 = n0 + (nx + 1)
            n3 = n2 + 1
            triangles.extend(((n0, n1, n3), (n0, n3, n2)))
    return nodes, triangles


def main_model(formulation):
    nodes, triangles = structured_mesh(4, 3, 0.8, 0.15)
    rebar = pilot.Rebar(AS, 0.0, 0.075, 0.8, 0.075)
    fixed = ((0, 0), (5, 0), (10, 0), (15, 0), (0, 1))
    driven = ((4, 0), (9, 0), (14, 0), (19, 0))
    return pilot.CoupledTieModel(
        pilot.ElasticConcrete(EC, NU),
        pilot.Steel(ES, FY, H),
        THICKNESS,
        formulation,
        nodes,
        triangles,
        rebar,
        fixed,
        driven,
    )


MAZARS_K0 = 1e-4
MAZARS_AT = 0.8
MAZARS_BT = 10000.0
MAZARS_LOADS = (0.0, 4e-5, 2e-4, 8e-4, 2.4e-3, 3.2e-3, 8e-4, 0.0)


def mazars_model(formulation):
    nodes, triangles = structured_mesh(4, 3, 0.8, 0.15)
    rebar = pilot.Rebar(AS, 0.0, 0.075, 0.8, 0.075)
    fixed = ((0, 0), (5, 0), (10, 0), (15, 0), (0, 1))
    driven = ((4, 0), (9, 0), (14, 0), (19, 0))
    return pilot.CoupledTieModel(
        pilot.MazarsConcrete(EC, NU, MAZARS_K0, MAZARS_AT, MAZARS_BT),
        pilot.Steel(ES, FY, H),
        THICKNESS,
        formulation,
        nodes,
        triangles,
        rebar,
        fixed,
        driven,
    )


def non_affine_mazars_model():
    nodes, triangles = structured_mesh(2, 2, 1.0, 1.0)
    rebar = pilot.Rebar(AS, 0.0, 0.75, 1.0, 0.75)
    fixed = ((0, 0), (0, 1), (6, 0))
    driven = ((8, 0),)
    return pilot.CoupledTieModel(
        pilot.MazarsConcrete(EC, NU, MAZARS_K0, MAZARS_AT, MAZARS_BT),
        pilot.Steel(ES, 10e6, H),
        THICKNESS,
        "uniform_smeared_net",
        nodes,
        triangles,
        rebar,
        fixed,
        driven,
    )


def non_affine_model(nu=0.0):
    nodes, triangles = structured_mesh(2, 2, 1.0, 1.0)
    rebar = pilot.Rebar(AS, 0.0, 0.25, 1.0, 0.25)
    # Fix x at two y levels (blocks the in-plane rotation) and y at node 0.
    # Problem is driven only at the top-right node, so the solution is not affine.
    fixed = ((0, 0), (0, 1), (6, 0))
    driven = ((8, 0),)
    return pilot.CoupledTieModel(
        pilot.ElasticConcrete(EC, nu),
        pilot.Steel(ES, FY, H),
        THICKNESS,
        "uniform_smeared_net",
        nodes,
        triangles,
        rebar,
        fixed,
        driven,
    )


def run_raw_text(text, timeout=30):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text, encoding="utf-8")
        return subprocess.run(
            [str(BINARY), str(path)], capture_output=True, text=True,
            timeout=timeout,
        )


def py_triangle(nodes, conn):
    x0, y0 = nodes[conn[0]]
    x1, y1 = nodes[conn[1]]
    x2, y2 = nodes[conn[2]]
    det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    area = abs(det) * 0.5
    gx = ((y1 - y2) / det, (y2 - y0) / det, (y0 - y1) / det)
    gy = ((x2 - x1) / det, (x0 - x2) / det, (x1 - x0) / det)
    return gx, gy, area


def py_bar_strain(nodes, conn, seg, u):
    gx, gy, _ = py_triangle(nodes, conn)
    ex = (seg.qx - seg.px)
    ey = (seg.qy - seg.py)
    length = math.hypot(ex, ey)
    ex /= length
    ey /= length
    b = []
    for i in range(3):
        c = gx[i] * ex + gy[i] * ey
        b.extend((c * ex, c * ey))
    local = []
    for node in seg.nodes:
        local.extend((u[2 * node], u[2 * node + 1]))
    return math.fsum(b[i] * local[i] for i in range(6)), b, length


def py_steel_step(steel, state, strain):
    eps_p, alpha, diss = state
    trial = steel.Es * (strain - eps_p)
    yield_old = steel.fy + steel.H * alpha
    roundoff = 4.0 * 2.0 ** -52 * max(
        steel.Es * (abs(strain) + abs(eps_p)), yield_old,
    )
    excess = abs(trial) - yield_old
    if excess <= roundoff:
        stress = trial
        if excess > 0.0:
            stress = math.copysign(yield_old, trial)
        return {
            "state": state, "stress": stress, "yield": yield_old,
            "eps_p": eps_p, "alpha": alpha, "dissipation": diss, "ddiss": 0.0,
            "tangent": steel.Es, "regime": "elastic",
            "energy": 0.5 * stress * stress / steel.Es + 0.5 * steel.H * alpha * alpha,
        }
    sign = 1.0 if trial > 0.0 else -1.0
    dgamma = excess / (steel.Es + steel.H)
    alpha_new = alpha + dgamma
    eps_p_new = eps_p + sign * dgamma
    yield_new = steel.fy + steel.H * alpha_new
    stress = sign * yield_new
    tangent = (steel.Es * steel.H / (steel.Es + steel.H)
               if steel.H > 0.0 else 0.0)
    ddiss = steel.fy * dgamma
    return {
        "state": (eps_p_new, alpha_new, diss + ddiss),
        "stress": stress, "yield": yield_new, "eps_p": eps_p_new,
        "alpha": alpha_new, "dissipation": diss + ddiss, "ddiss": ddiss,
        "tangent": tangent, "regime": "plastic",
        "energy": 0.5 * stress * stress / steel.Es + 0.5 * steel.H * alpha_new * alpha_new,
    }


def py_dense_solve(a, b, n):
    mat = [list(a[i * n:(i + 1) * n]) for i in range(n)]
    rhs = list(b)
    for row in range(n):
        scale = max(abs(v) for v in mat[row])
        mat[row] = [v / scale for v in mat[row]]
        rhs[row] /= scale
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if not abs(mat[pivot][col]) > 1e-15:
            raise RuntimeError("singular Python reference system")
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
            rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
        diag = mat[col][col]
        for row in range(col + 1, n):
            factor = mat[row][col] / diag
            mat[row][col] = 0.0
            if factor:
                for k in range(col + 1, n):
                    mat[row][k] -= factor * mat[col][k]
                rhs[row] -= factor * rhs[col]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        value = (rhs[i] - math.fsum(mat[i][j] * x[j]
                                    for j in range(i + 1, n))) / mat[i][i]
        x[i] = value
    return x


def py_assemble(model, u, states, thicknesses, segments):
    dof = 2 * len(model.nodes)
    force = [0.0] * dof
    tangent = [0.0] * (dof * dof)
    is_elastic = model.concrete
    E, nu = is_elastic.Ec, is_elastic.nu
    d11 = E / (1.0 - nu * nu)
    d12 = nu * d11
    d33 = 0.5 * E / (1.0 + nu)
    for e, conn in enumerate(model.triangles):
        gx, gy, area = py_triangle(model.nodes, conn)
        vol = area * thicknesses[e]
        n0, n1, n2 = conn
        exx = gx[0] * u[2 * n0] + gx[1] * u[2 * n1] + gx[2] * u[2 * n2]
        eyy = gy[0] * u[2 * n0 + 1] + gy[1] * u[2 * n1 + 1] + gy[2] * u[2 * n2 + 1]
        gxy = (gy[0] * u[2 * n0] + gx[0] * u[2 * n0 + 1]
               + gy[1] * u[2 * n1] + gx[1] * u[2 * n1 + 1]
               + gy[2] * u[2 * n2] + gx[2] * u[2 * n2 + 1])
        sxx = d11 * exx + d12 * eyy
        syy = d12 * exx + d11 * eyy
        sxy = d33 * gxy
        for i in range(3):
            ni = conn[i]
            force[2 * ni] += vol * (gx[i] * sxx + gy[i] * sxy)
            force[2 * ni + 1] += vol * (gy[i] * syy + gx[i] * sxy)
            for j in range(3):
                nj = conn[j]
                kxx = vol * (d11 * gx[i] * gx[j] + d33 * gy[i] * gy[j])
                kxy = vol * (d12 * gx[i] * gy[j] + d33 * gy[i] * gx[j])
                kyx = vol * (d12 * gy[i] * gx[j] + d33 * gx[i] * gy[j])
                kyy = vol * (d11 * gy[i] * gy[j] + d33 * gx[i] * gx[j])
                tangent[(2 * ni) * dof + 2 * nj] += kxx
                tangent[(2 * ni) * dof + 2 * nj + 1] += kxy
                tangent[(2 * ni + 1) * dof + 2 * nj] += kyx
                tangent[(2 * ni + 1) * dof + 2 * nj + 1] += kyy
    trial_states = []
    segment_vals = []
    for s, seg in enumerate(segments):
        strain, b, length = py_bar_strain(model.nodes, seg.nodes, seg, u)
        ref = py_steel_step(model.steel, states[s], strain)
        trial_states.append(ref["state"])
        segment_vals.append((strain, ref))
        axial = model.rebar.As * ref["stress"]
        stiffness = model.rebar.As * ref["tangent"] * length
        for i in range(6):
            ni = seg.nodes[i // 2]
            row = 2 * ni + i % 2
            force[row] += axial * length * b[i]
            for j in range(6):
                nj = seg.nodes[j // 2]
                col = 2 * nj + j % 2
                tangent[row * dof + col] += stiffness * b[i] * b[j]
    return force, tangent, trial_states, segment_vals


def py_solve(model, loads):
    node_list, tri_list, segments, _ = pilot._mesh_segments_for(
        model.steel, model.nodes, model.triangles, model.rebar,
    )
    areas, thicknesses = pilot._coupled_element_thicknesses(model, segments)
    dof = 2 * len(node_list)
    fixed = {2 * n + a for n, a in model.fixed}
    driven = {2 * n + a for n, a in model.driven}
    free = [i for i in range(dof) if i not in fixed and i not in driven]
    states = [(0.0, 0.0, 0.0) for _ in segments]
    previous_u = [0.0] * dof
    out = []
    for target in loads:
        u = list(previous_u)
        for i in fixed:
            u[i] = 0.0
        for i in driven:
            u[i] = target
        last_step = 1e300
        converged = False
        for _ in range(100):
            force, tangent, _, _ = py_assemble(
                model, u, states, thicknesses, segments,
            )
            rfree = [force[i] for i in free]
            res = max(abs(v) for v in rfree)
            scale = max([abs(force[i]) for i in fixed | driven] + [1.0])
            n = len(free)
            a = [tangent[r * dof + c] for r in free for c in free]
            du = py_dense_solve(a, [-v for v in rfree], n)
            step = max(abs(v) for v in du)
            for k, i in enumerate(free):
                u[i] += du[k]
            last_step = step
            if res <= 1e-12 * scale and step <= 1e-14 * max(abs(target), 1.0):
                converged = True
                break
        if not converged:
            raise AssertionError("independent Python Newton did not converge")
        force, tangent, trial_states, segment_vals = py_assemble(
            model, u, states, thicknesses, segments,
        )
        new_states = list(trial_states)
        # Accept final segment states with the same law.
        for s, seg in enumerate(segments):
            strain, b, length = py_bar_strain(model.nodes, seg.nodes, seg, u)
            new_states[s] = py_steel_step(model.steel, states[s], strain)["state"]
        n = len(free)
        rhs = [
            math.fsum(tangent[r * dof + c] for c in driven)
            for r in free
        ]
        a = [tangent[r * dof + c] for r in free for c in free]
        x = py_dense_solve(a, rhs, n)
        direct = math.fsum(tangent[r * dof + c] for r in driven for c in driven)
        condensed = direct - math.fsum(rhs[k] * x[k] for k in range(n))
        out.append({
            "u": u, "force": force, "tangent": tangent,
            "states": new_states, "segment_vals": segment_vals,
            "condensed": condensed,
        })
        states = new_states
        previous_u = u
    return out


def py_mazars_plane(concrete, previous_kappa, exx, eyy, gxy):
    """Independent plane-stress Mazars tension trial (equations, not solver)."""
    E, nu = concrete.Ec, concrete.nu
    K0, AT, BT = concrete.K0, concrete.AT, concrete.BT
    a, b, gam = exx, eyy, gxy
    peak = max(abs(a), abs(b), abs(gam))
    if peak == 0.0:
        e1 = e2 = 0.0
        v1 = (1.0, 0.0)
        v2 = (0.0, 1.0)
    else:
        sa, sb, sg = a / peak, b / peak, gam / peak
        c_off = 0.5 * sg
        d_off = 0.5 * (sa - sb)
        mid = 0.5 * (sa + sb)
        rad = math.hypot(d_off, c_off)
        e1 = (mid + rad) * peak
        e2 = (mid - rad) * peak
        if rad == 0.0:
            v1 = (1.0, 0.0)
            v2 = (0.0, 1.0)
        else:
            theta = 0.5 * math.atan2(c_off, d_off)
            ct, st = math.cos(theta), math.sin(theta)
            v1 = (ct, st)
            v2 = (-st, ct)
    ezz_factor = -nu / (1.0 - nu)
    e3 = ezz_factor * (exx + eyy)
    p1, p2, p3 = max(e1, 0.0), max(e2, 0.0), max(e3, 0.0)
    top = max(p1, p2, p3)
    eps_eq = 0.0 if top == 0.0 else top * math.sqrt(
        (p1 / top) ** 2 + (p2 / top) ** 2 + (p3 / top) ** 2
    )
    load_tol = 1e-12 * max(previous_kappa, K0)
    loading = (
        eps_eq > previous_kappa and (eps_eq - previous_kappa) > load_tol
    )
    kappa = eps_eq if loading else previous_kappa
    if kappa > K0:
        arg = BT * (kappa - K0)
        decay = 0.0 if arg > 1500.0 else math.exp(-arg)
        keep = (1.0 - AT) * (K0 / kappa) + AT * decay
    else:
        decay = 1.0
        keep = 1.0
    d11 = E / (1.0 - nu * nu)
    d12 = nu * d11
    d33 = 0.5 * E / (1.0 + nu)
    eff = (
        d11 * exx + d12 * eyy,
        d12 * exx + d11 * eyy,
        d33 * gxy,
    )
    stress = tuple(keep * z for z in eff)
    if eps_eq > 0.0:
        gx = (p1 * v1[0] ** 2 + p2 * v2[0] ** 2 + p3 * ezz_factor) / eps_eq
        gy = (p1 * v1[1] ** 2 + p2 * v2[1] ** 2 + p3 * ezz_factor) / eps_eq
        gg = (p1 * v1[0] * v1[1] + p2 * v2[0] * v2[1]) / eps_eq
    else:
        gx = gy = gg = 0.0
    active = loading and kappa > K0
    if active:
        keep_lin = (1.0 - AT) * K0 / kappa
        arg = BT * (kappa - K0)
        keep_exp = AT * (0.0 if arg > 1500.0 else math.exp(-arg))
    else:
        keep_lin = keep_exp = 0.0
    dmat = (d11, d12, 0.0, d12, d11, 0.0, 0.0, 0.0, d33)
    gvec = (gx, gy, gg)
    tangent = []
    for i in range(3):
        for j in range(3):
            dij = dmat[3 * i + j]
            if active:
                value = (
                    (keep_lin / kappa) * (kappa * dij - eff[i] * gvec[j])
                    + keep_exp * (dij - BT * eff[i] * gvec[j])
                )
            else:
                value = keep * dij
            tangent.append(value)
    return {
        "stress": stress,
        "tangent": tuple(tangent),
        "kappa": kappa,
        "damage": 1.0 - keep,
    }


def py_mazars_assemble(model, u, concrete_states, steel_states,
                       thicknesses, segments):
    dof = 2 * len(model.nodes)
    force = [0.0] * dof
    tangent = [0.0] * (dof * dof)
    new_concrete = []
    for e, conn in enumerate(model.triangles):
        gx, gy, area = py_triangle(model.nodes, conn)
        vol = area * thicknesses[e]
        n0, n1, n2 = conn
        exx = gx[0] * u[2 * n0] + gx[1] * u[2 * n1] + gx[2] * u[2 * n2]
        eyy = gy[0] * u[2 * n0 + 1] + gy[1] * u[2 * n1 + 1] + gy[2] * u[2 * n2 + 1]
        gxy = (gy[0] * u[2 * n0] + gx[0] * u[2 * n0 + 1]
               + gy[1] * u[2 * n1] + gx[1] * u[2 * n1 + 1]
               + gy[2] * u[2 * n2] + gx[2] * u[2 * n2 + 1])
        res = py_mazars_plane(
            model.concrete, concrete_states[e], exx, eyy, gxy,
        )
        new_concrete.append(res["kappa"])
        sxx, syy, sxy = res["stress"]
        cmat = res["tangent"]
        for i in range(3):
            ni = conn[i]
            fxi = vol * (gx[i] * sxx + gy[i] * sxy)
            fyi = vol * (gy[i] * syy + gx[i] * sxy)
            force[2 * ni] += fxi
            force[2 * ni + 1] += fyi
            for j in range(3):
                nj = conn[j]
                gxi, gyi = gx[i], gy[i]
                gxj, gyj = gx[j], gy[j]
                kxx = vol * (
                    gxi * gxj * cmat[0] + gxi * gyj * cmat[2]
                    + gyi * gxj * cmat[6] + gyi * gyj * cmat[8]
                )
                kxy = vol * (
                    gxi * gyj * cmat[1] + gxi * gxj * cmat[2]
                    + gyi * gyj * cmat[7] + gyi * gxj * cmat[8]
                )
                kyx = vol * (
                    gyi * gxj * cmat[3] + gyi * gyj * cmat[5]
                    + gxi * gxj * cmat[6] + gxi * gyj * cmat[8]
                )
                kyy = vol * (
                    gyi * gyj * cmat[4] + gyi * gxj * cmat[5]
                    + gxi * gyj * cmat[7] + gxi * gxj * cmat[8]
                )
                tangent[(2 * ni) * dof + 2 * nj] += kxx
                tangent[(2 * ni) * dof + 2 * nj + 1] += kxy
                tangent[(2 * ni + 1) * dof + 2 * nj] += kyx
                tangent[(2 * ni + 1) * dof + 2 * nj + 1] += kyy
    new_steel = []
    segment_vals = []
    for s, seg in enumerate(segments):
        strain, b, length = py_bar_strain(model.nodes, seg.nodes, seg, u)
        ref = py_steel_step(model.steel, steel_states[s], strain)
        new_steel.append(ref["state"])
        segment_vals.append((strain, ref))
        axial = model.rebar.As * ref["stress"]
        stiffness = model.rebar.As * ref["tangent"] * length
        for i in range(6):
            ni = seg.nodes[i // 2]
            row = 2 * ni + i % 2
            force[row] += axial * length * b[i]
            for j in range(6):
                nj = seg.nodes[j // 2]
                col = 2 * nj + j % 2
                tangent[row * dof + col] += stiffness * b[i] * b[j]
    return force, tangent, new_concrete, new_steel, segment_vals


def py_mazars_solve(model, loads):
    node_list, tri_list, segments, _ = pilot._mesh_segments_for(
        model.steel, model.nodes, model.triangles, model.rebar,
    )
    areas, thicknesses = pilot._coupled_element_thicknesses(model, segments)
    dof = 2 * len(node_list)
    fixed = {2 * n + a for n, a in model.fixed}
    driven = {2 * n + a for n, a in model.driven}
    free = [i for i in range(dof) if i not in fixed and i not in driven]
    nfree = len(free)
    concrete_states = [0.0] * len(model.triangles)
    steel_states = [(0.0, 0.0, 0.0) for _ in segments]
    previous_u = [0.0] * dof
    previous_load = 0.0
    out = []
    for target in loads:
        force0, tangent0, _, _, _ = py_mazars_assemble(
            model, previous_u, concrete_states, steel_states, thicknesses, segments,
        )
        delta = target - previous_load
        rhs_pred = [
            -math.fsum(tangent0[row * dof + col] * delta
                       for col in driven)
            for row in free
        ]
        a_pred = [
            tangent0[row * dof + col] for row in free for col in free
        ]
        du_pred = py_dense_solve(a_pred, rhs_pred, nfree)
        u = list(previous_u)
        for k, idx in enumerate(free):
            u[idx] += du_pred[k]
        for idx in fixed:
            u[idx] = 0.0
        for idx in driven:
            u[idx] = target
        last_step = 1e300
        polish = 0
        iterations = 0
        converged = False
        for _ in range(50):
            force, tangent, _, _, _ = py_mazars_assemble(
                model, u, concrete_states, steel_states, thicknesses, segments,
            )
            rfree = [force[i] for i in free]
            res = max(abs(v) for v in rfree)
            scale = max([abs(force[i]) for i in fixed | driven] + [1.0])
            step_tol = 1e-14 * max(abs(target), 1.0)
            if res <= 1e-12 * scale:
                if last_step <= step_tol:
                    if polish >= 2:
                        converged = True
                        break
                    polish += 1
            else:
                polish = 0
            a_free = [
                tangent[row * dof + col] for row in free for col in free
            ]
            du = py_dense_solve(a_free, [-v for v in rfree], nfree)
            step_norm = max(abs(v) for v in du)
            for k, idx in enumerate(free):
                u[idx] += du[k]
            last_step = step_norm
            iterations += 1
        if not converged:
            raise AssertionError(f"independent Mazars Newton failed at load {target}")
        force, tangent, new_concrete, new_steel, segment_vals = py_mazars_assemble(
            model, u, concrete_states, steel_states, thicknesses, segments,
        )
        rhs = [
            math.fsum(tangent[row * dof + col] for col in driven)
            for row in free
        ]
        lhs = [
            math.fsum(tangent[r * dof + col] for r in driven)
            for col in free
        ]
        a_free = [tangent[row * dof + col] for row in free for col in free]
        x = py_dense_solve(a_free, rhs, nfree)
        direct = math.fsum(tangent[r * dof + c] for r in driven for c in driven)
        condensed = direct - math.fsum(lhs[k] * x[k] for k in range(nfree))
        out.append({
            "u": u, "force": force, "new_concrete": new_concrete,
            "new_steel": new_steel, "segments": segment_vals,
            "condensed": condensed, "iterations": iterations,
        })
        concrete_states = new_concrete
        steel_states = new_steel
        previous_u = u
        previous_load = target
    return out


_GX5 = (
    -0.9061798459386640, -0.5384693101056831, 0.0,
    0.5384693101056831, 0.9061798459386640,
)
_GW5 = (
    0.2369268850561891, 0.47862867049936647, 0.5688888888888889,
    0.47862867049936647, 0.2369268850561891,
)


def composite_gauss5(func, low, high, panels):
    total = 0.0
    width = (high - low) / panels
    for p in range(panels):
        a = low + p * width
        b = a + width
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        total += half * math.fsum(
            gw * func(mid + half * gx) for gx, gw in zip(_GX5, _GW5)
        )
    return total


def mazars_diss_density_quad(concrete, low, high):
    E, K0, AT, BT = concrete.Ec, concrete.K0, concrete.AT, concrete.BT
    if high <= low or high <= K0:
        return 0.0
    low = max(low, K0)
    if BT == 0.0:
        return 0.5 * E * (1.0 - AT) * K0 * (high - low)

    def density(k):
        arg = BT * (k - K0)
        decay = 0.0 if arg > 1500.0 else math.exp(-arg)
        return 0.5 * E * (k * k) * (
            (1.0 - AT) * K0 / (k * k) + AT * BT * decay
        )

    panels = max(1, min(4000, int(math.ceil(BT * (high - low) * 40.0)) + 1))
    return composite_gauss5(density, low, high, panels)


class CoupledTieTests(unittest.TestCase):
    def assert_history_pass(self, report):
        failures = report.failures
        self.assertFalse(
            failures,
            "\n".join(f.message for f in failures[:12]),
        )
        self.assertTrue(report.passed)

    def test_elastic_concrete_ep_steel_both_formulations_against_reference(self):
        reference = cmp_mod.load_reference()
        for formulation in ("local_net_volume", "uniform_smeared_net"):
            model = main_model(formulation)
            result = pilot.solve_coupled_tie(
                model, LOADS, binary=BINARY,
            )
            self.assertEqual(len(result.steps), 8)
            self.assertEqual(len(result.segments), 8)
            self.assertEqual(len(result.steps[0].concrete_elements), 24)
            self.assertEqual(result.steps[0].free_dofs, 31)
            self.assertAlmostEqual(result.steps[0].volume_concrete, 0.01176, delta=1e-14)
            self.assertAlmostEqual(result.steps[0].volume_steel, 0.00024, delta=1e-15)
            payload = tie2d_adapter.build_history_payload(result)
            report = cmp_mod.compare_history(
                payload,
                reference=reference,
                require_right_nodal_reactions_all_steps=True,
            )
            self.assert_history_pass(report)
            # Both formulations differ only in the right-edge nodal split.
            self.assertEqual(payload["formulation"], formulation)
            for idx, step in enumerate(payload["steps"]):
                self.assertLessEqual(step["max_free_residual_N"],
                                     1e-12 * max(abs(step["reaction_right_N"]), 1.0))
                self.assertEqual(len(step["right_nodal_reactions_N"]), 4)
                self.assertTrue(all(seg.steel_regime ==
                                    result.steps[idx].steel_segments[0].steel_regime
                                    for seg in result.steps[idx].steel_segments))
            # Local thickness varies by band; uniform thickness is single-valued.
            if formulation == "local_net_volume":
                thick = {round(el.thickness, 12)
                         for el in result.steps[0].concrete_elements}
                self.assertEqual(thick, {0.1, 0.094})
            else:
                thick = {round(el.thickness, 12)
                         for el in result.steps[0].concrete_elements}
                self.assertEqual(thick, {0.098})
        # The two formulations produce different nodal reaction splits at step 3.
        local = tie2d_adapter.build_history_payload(
            pilot.solve_coupled_tie(main_model("local_net_volume"), LOADS, binary=BINARY)
        )
        uniform = tie2d_adapter.build_history_payload(
            pilot.solve_coupled_tie(main_model("uniform_smeared_net"), LOADS, binary=BINARY)
        )
        self.assertNotEqual(
            local["steps"][3]["right_nodal_reactions_N"][0]["Rx_N"],
            uniform["steps"][3]["right_nodal_reactions_N"][0]["Rx_N"],
        )

    def test_work_integration_splits_the_steel_yield_threshold(self):
        model = main_model("local_net_volume")
        result = pilot.solve_coupled_tie(model, LOADS, binary=BINARY)
        payload = tie2d_adapter.build_history_payload(result)
        reference = cmp_mod.load_reference()["histories"]["elastic_concrete_ep_steel"]["steps"]
        # Naive trapezoid of the global reaction over step 3 is wrong because
        # steel yields inside the step; the threshold-cut integral matches.
        prev = payload["steps"][2]
        cur = payload["steps"][3]
        naive = 0.5 * (prev["reaction_right_N"] + cur["reaction_right_N"]) * (
            cur["u_bar_m"] - prev["u_bar_m"]
        )
        exact = reference[3]["global"]["external_work_step_exact_J"]
        self.assertGreater(abs(naive - exact), 1.0)
        self.assertTrue(close(cur["external_work_step_J"], exact, abs(exact), 1e-11))
        self.assertTrue(close(cur["external_work_cum_J"],
                              reference[3]["global"]["external_work_cum_exact_J"],
                              abs(reference[3]["global"]["external_work_cum_exact_J"]),
                              1e-11))
        # Direct threshold-cut helper: elastic to yield plus plastic to target.
        steel = pilot.Steel(ES, FY, H)
        eps_y = FY / ES
        eps_end = 0.003
        # Elastic part up to eps=0.002 must be included for the actual step.
        work_003 = tie2d_adapter.steel_work_density(steel, 0.0, eps_end, 0.0, 0.0)
        slope = ES * H / (ES + H)
        sigma_end = FY + slope * (eps_end - eps_y)
        expected_zero = 0.5 * ES * eps_y * eps_y + 0.5 * (
            FY + sigma_end
        ) * (eps_end - eps_y)
        self.assertTrue(close(work_003, expected_zero, abs(expected_zero), 1e-12))
        work_step = tie2d_adapter.steel_work_density(steel, 0.002, 0.003, 0.0, 0.0)
        expected_step = (0.5 * (ES * 0.002 + FY) * (eps_y - 0.002)
                         + 0.5 * (FY + sigma_end) * (0.003 - eps_y))
        self.assertTrue(close(work_step, expected_step, abs(expected_step), 1e-12))

    def test_adapter_rejects_nonuniform_element_and_segment_states(self):
        model = main_model("local_net_volume")
        result = pilot.solve_coupled_tie(model, LOADS[:-6], binary=BINARY)
        payload = tie2d_adapter.build_history_payload(result)
        self.assertEqual(len(payload["steps"]), 2)
        step = result.steps[1]
        bad_elements = list(step.concrete_elements)
        bad_elements[0] = dataclasses.replace(
            bad_elements[0], sxx=bad_elements[0].sxx * 1.001,
        )
        bad_step = dataclasses.replace(step, concrete_elements=tuple(bad_elements))
        bad_result = dataclasses.replace(
            result, steps=(result.steps[0], bad_step),
        )
        with self.assertRaises(tie2d_adapter.AdapterError) as ctx:
            tie2d_adapter.build_history_payload(bad_result)
        self.assertIn("not uniform", str(ctx.exception))
        bad_segments = list(step.steel_segments)
        bad_segments[0] = dataclasses.replace(
            bad_segments[0], steel_stress=bad_segments[0].steel_stress * 1.001,
        )
        bad_step = dataclasses.replace(step, steel_segments=tuple(bad_segments))
        bad_result = dataclasses.replace(
            result, steps=(result.steps[0], bad_step),
        )
        with self.assertRaises(tie2d_adapter.AdapterError) as ctx:
            tie2d_adapter.build_history_payload(bad_result)
        self.assertIn("steel steel_stress is not uniform", str(ctx.exception))
        with self.assertRaises(tie2d_adapter.AdapterError) as ctx:
            tie2d_adapter.build_history_payload(
                result, law="mazars_tension_concrete_ep_steel",
            )
        self.assertIn("does not match", str(ctx.exception))

    def test_blood_rejects_duplicate_and_overlapping_elements(self):
        model = main_model("local_net_volume")
        loads = (0.0, 0.0008)
        good = pilot.format_coupled_model(model, loads)
        self.assertEqual(run_raw_text(good).returncode, 0)
        lines = good.splitlines()
        def assert_bad(text, needle):
            bad = run_raw_text(text)
            self.assertEqual(bad.returncode, 2, (bad.stdout, bad.stderr))
            self.assertEqual(bad.stdout, "")
            self.assertTrue(bad.stderr.startswith("reinforced:"), bad.stderr)
            self.assertIn(needle, bad.stderr)
        excessive = "".join(f"element {i} 0 1 6\n" for i in range(24, 41))
        assert_bad(good + excessive, "too many triangles")
        # Repeated node triplet without a bar, any permutation or orientation.
        for extra in ("element 24 0 1 6\n", "element 24 6 0 1\n",
                      "element 24 1 6 0\n", "element 24 0 6 1\n"):
            assert_bad(good + extra, "duplicate triangle")
        # Replacing an element by another existing triplet (renumbering case).
        elem0 = next(line for line in lines if line.startswith("element 0 "))
        assert_bad(good.replace(elem0, "element 0 1 2 7"), "duplicate triangle")
        # Superimposed/overlapping triangle using existing nodes.
        assert_bad(good + "element 24 0 4 19\n", "nonconforming")
        assert_bad(good + "element 24 0 1 5\n", "nonconforming")
        # Node lying on/inside a non-adjacent triangle (hanging node).
        hanging = good.replace("nodes 20", "nodes 21", 1).replace(
            "element 0 ", "node 20 0.06 0.01\nelement 0 ", 1)
        assert_bad(hanging, "nonconforming")
        # Duplicate node coordinates.
        node1 = next(line for line in lines if line.startswith("node 1 "))
        fields = node1.split()
        fields[2] = "0"
        fields[3] = "0"
        assert_bad(good.replace(node1, " ".join(fields)),
                   "duplicate node coordinates")
        # A conforming triangle sharing edge 4-9 must remain accepted.
        conforming = good.replace("nodes 20", "nodes 21", 1).replace(
            "element 0 ", "node 20 0.9 0.025\nelement 0 ", 1
        ) + "element 24 4 9 20\n"
        ok = run_raw_text(conforming)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(ok.stderr, "")
        self.assertTrue(any(line.startswith("global ")
                            for line in ok.stdout.splitlines()))

    def test_pilot_rejects_duplicate_and_overlapping_triangles(self):
        model = main_model("local_net_volume")
        t0 = model.triangles[0]
        for extra in (t0, (t0[0], t0[2], t0[1]), (t0[1], t0[2], t0[0]),
                      (0, 4, 19), (0, 1, 5)):
            with self.assertRaises(ValueError):
                dataclasses.replace(model, triangles=model.triangles + (extra,))
        nodes = list(model.nodes)
        nodes[1] = nodes[0]
        with self.assertRaises(ValueError):
            dataclasses.replace(model, nodes=tuple(nodes))
        # Adding a conforming triangle sharing edge 4-9 stays valid in pilot.
        good_nodes = tuple(list(model.nodes) + [(0.9, 0.025)])
        good_tris = model.triangles + ((4, 9, 20),)
        enlarged = dataclasses.replace(
            model, nodes=good_nodes, triangles=good_tris,
        )
        proc = run_raw_text(pilot.format_coupled_model(enlarged, (0.0, 0.0008)))
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_pilot_parser_rejects_tampered_coupled_output(self):
        model = main_model("local_net_volume")
        loads = (0.0, 0.0008)
        node_list, tri_list, segments, _ = pilot._mesh_segments_for(
            model.steel, model.nodes, model.triangles, model.rebar,
        )
        text = pilot.format_coupled_model(model, loads)
        proc = run_raw_text(text)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        stdout = proc.stdout
        lines = stdout.splitlines()
        # Locate one line of each data family.
        idx = {}
        for i, line in enumerate(lines):
            for key in ("concrete", "steel", "node", "global"):
                if line.startswith(key + " ") and key not in idx:
                    idx[key] = i
        def mutate_line(line_no, field_idx, new_value):
            tampered = list(lines)
            fields = tampered[line_no].split()
            fields[field_idx] = new_value
            tampered[line_no] = " ".join(fields)
            return "\n".join(tampered) + "\n"
        for key, field_idx in (("concrete", 9), ("steel", 6),
                               ("node", 7), ("global", 10)):
            for transform in ("add", "scale"):
                line_no = idx[key]
                f = lines[line_no].split()
                try:
                    old = float(f[field_idx])
                except ValueError:
                    continue
                new = (str(old * 0.01 + 1.0) if transform == "add"
                       else str(old * 1.05 + 1e-12))
                tampered = mutate_line(line_no, field_idx, new)
                with self.assertRaises(pilot.PilotError):
                    pilot._parse_coupled_output(
                        tampered, model, loads, segments,
                    )
        # Removing or reordering data lines must fail.
        with self.assertRaises(pilot.PilotError):
            pilot._parse_coupled_output(
                "\n".join(line for i, line in enumerate(lines)
                          if i != idx["concrete"]) + "\n",
                model, loads, segments,
            )
        tampered = list(lines)
        tampered[idx["steel"]], tampered[idx["steel"] + 1] = (
            tampered[idx["steel"] + 1], tampered[idx["steel"]],
        )
        with self.assertRaises(pilot.PilotError):
            pilot._parse_coupled_output(
                "\n".join(tampered) + "\n", model, loads, segments,
            )
        # Pilot validation rejects invalid models before invoking Blood.
        for kwargs in (
            dict(formulation="bad"),
            dict(thickness=0.0),
            dict(fixed=((0, 0), (0, 0))),
            dict(fixed=((0, 0),), driven=((0, 0),)),
            dict(fixed=(), driven=()),
            dict(fixed=tuple((n, a) for n in range(20) for a in (0, 1))),
        ):
            base = dict(
                concrete=pilot.ElasticConcrete(EC, NU),
                steel=pilot.Steel(ES, FY, H), thickness=THICKNESS,
                formulation="local_net_volume",
                nodes=model.nodes, triangles=model.triangles, rebar=model.rebar,
                fixed=model.fixed, driven=model.driven,
            )
            base.update(kwargs)
            with self.assertRaises(ValueError):
                pilot.CoupledTieModel(**base)

    def test_blood_rejects_invalid_coupled_inputs(self):
        model = main_model("local_net_volume")
        loads = (0.0, 0.0008)
        good = pilot.format_coupled_model(model, loads)
        proc = run_raw_text(good)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = good.splitlines()
        def assert_bad(text, needle=None):
            bad = run_raw_text(text)
            self.assertEqual(bad.returncode, 2, (bad.stdout, bad.stderr))
            self.assertEqual(bad.stdout, "")
            self.assertTrue(bad.stderr.startswith("reinforced:"), bad.stderr)
            if needle:
                self.assertIn(needle, bad.stderr)
        assert_bad("\n".join(
            line for line in lines if not line.startswith("net_volume ")
        ) + "\n", "missing 'net_volume'")
        assert_bad(good.replace("net_volume local_net_volume",
                                "net_volume other"), "unknown net_volume")
        assert_bad(good.replace("thickness 0.10000000000000001",
                                "thickness -1"), "greater than zero")
        mazars_template = (
            "concrete_mazars 30000000000 0 0.0001 0.8 10000"
        )
        assert_bad(good.replace(
            "concrete_elastic 30000000000 0",
            "concrete_mazars 30000000000 0 0 0.8 10000",
        ), "K0")
        assert_bad(good.replace(
            "concrete_elastic 30000000000 0",
            "concrete_mazars 30000000000 0 0.0001 1.2 10000",
        ), "AT")
        assert_bad(good.replace(
            "concrete_elastic 30000000000 0",
            "concrete_mazars 30000000000 0 0.0001 0.8 -1",
        ), "BT")
        assert_bad(good.replace(
            "concrete_elastic 30000000000 0",
            "concrete_mazars 30000000000 0.5 0.0001 0.8 10000",
        ), "nu")
        assert_bad(good + mazars_template + "\n",
                   "given twice")
        # Non-positive local net thickness: oversized steel area.
        bar_line = next(line for line in lines if line.startswith("bar "))
        assert_bad(good.replace(bar_line, "bar 1000000 0 0.075 0.8 0.075"),
                   "local_net_volume")
        # Duplicate fix and fixed/driven overlap.
        fix_line = next(line for line in lines if line.startswith("fix "))
        assert_bad(good + fix_line + "\n", "fixed twice")
        assert_bad(good + "drive 0 x\n", "both fixed and driven")
        # Segment owner not declared: drop one element line.
        elem_line = next(line for line in lines if line.startswith("element 0 "))
        assert_bad("\n".join(line for line in lines if line != elem_line) + "\n",
                   "element")
        # Segment triangle coordinates disagree with node coordinates.
        node_line = next(line for line in lines if line.startswith("node 5 "))
        fields = node_line.split()
        fields[3] = str(float(fields[3]) + 0.001)
        assert_bad(good.replace(node_line, " ".join(fields)),
                   "disagree with node coordinates")
        # Broken displacement/load data.
        assert_bad("\n".join(line for line in lines
                             if not line.startswith("load ")) + "\n",
                   "no 'load' step")
        # Node index outside the declared node count.
        node19 = next(line for line in lines if line.startswith("node 19 "))
        fields = node19.split()
        fields[1] = "99"
        assert_bad(good.replace(node19, " ".join(fields)), "outside")

    def test_non_affine_coupled_solver_matches_independent_python_newton(self):
        model = non_affine_model()
        loads = (0.0, 0.005, 0.01, 0.02, 0.03, 0.01, 0.0, 0.025)
        result = pilot.solve_coupled_tie(model, loads, binary=BINARY)
        ref = py_solve(model, loads)
        self.assertEqual(len(result.steps), len(ref))
        plastic_seen = False
        for idx, (step, expected) in enumerate(zip(result.steps, ref)):
            with self.subTest(step=idx):
                u = [0.0] * (2 * len(model.nodes))
                for node in step.nodes:
                    u[2 * node.node] = node.ux
                    u[2 * node.node + 1] = node.uy
                for got, want in zip(u, expected["u"]):
                    self.assertTrue(close(got, want, max(abs(want), 1.0), 1e-10),
                                    (idx, got, want))
                self.assertTrue(close(step.tangent_condensed, expected["condensed"],
                                      abs(expected["condensed"]), 1e-9))
                self.assertLessEqual(step.residual_max,
                                     1e-12 * max(abs(step.reaction_driven_x), 1.0) + 1e-12)
                # A missing shear term can still converge slowly on this path.
                self.assertLessEqual(step.newton_iterations, 6)
                # Test-only f64 rounding floor tied to the global reaction for
                # this single non-affine comparison; production/oracle
                # tolerances are untouched.
                reaction_scale = max(abs(step.reaction_driven_x),
                                     abs(step.reaction_fixed_x))
                roundoff_floor = 1e-12 * reaction_scale
                for node in step.nodes:
                    for got, want in (
                        (node.fx_total, expected["force"][2 * node.node]),
                        (node.fy_total, expected["force"][2 * node.node + 1]),
                    ):
                        tol = max(1e-8 * max(abs(got), abs(want), 1.0),
                                  roundoff_floor)
                        self.assertLessEqual(abs(got - want), tol,
                                             (idx, got, want, tol))
                for seg, expected_state in zip(step.steel_segments, expected["states"]):
                    eps_p, alpha, diss = expected_state
                    self.assertTrue(close(seg.steel_plastic_strain, eps_p,
                                          max(abs(eps_p), 1e-12), 1e-8))
                    self.assertTrue(close(seg.steel_alpha, alpha,
                                          max(abs(alpha), 1e-12), 1e-8))
                    self.assertTrue(close(seg.steel_dissipation, diss,
                                          max(abs(diss), 1e-12), 1e-8))
                    if seg.steel_regime == "plastic":
                        plastic_seen = True
        self.assertTrue(plastic_seen, "non-affine path should exercise steel plasticity")
        # Verify the solution is genuinely non-affine.
        last = result.steps[-1]
        max_uy = max(abs(node.uy) for node in last.nodes)
        max_dev_x = max(abs(node.ux - last.u_bar * model.nodes[node.node][0])
                        for node in last.nodes)
        self.assertGreater(max_uy, 1e-6)
        self.assertGreater(max_dev_x, 1e-6)
        # Central finite difference of the total reaction checks the condensed
        # tangent on the non-affine linear-elastic branch.
        h = 1e-5
        plus = pilot.solve_coupled_tie(model, (h,), binary=BINARY).steps[0]
        minus = pilot.solve_coupled_tie(model, (-h,), binary=BINARY).steps[0]
        fd = (plus.reaction_driven_x - minus.reaction_driven_x) / (2.0 * h)
        self.assertTrue(close(plus.tangent_condensed, fd,
                              abs(fd), 1e-7))

    def test_step_subdivision_preserves_accepted_plastic_state(self):
        model = main_model("local_net_volume")
        base = pilot.solve_coupled_tie(
            model, (0.0, 0.0008, 0.0016, 0.0032), binary=BINARY,
        )
        split = pilot.solve_coupled_tie(
            model, (0.0, 0.0008, 0.0016, 0.0024, 0.0032), binary=BINARY,
        )
        a = base.steps[-1]
        b = split.steps[-1]
        self.assertTrue(close(a.energy_total, b.energy_total,
                              abs(a.energy_total), 1e-9))
        self.assertTrue(close(a.diss_total_cum, b.diss_total_cum,
                              abs(b.diss_total_cum), 1e-9))
        self.assertTrue(close(a.reaction_driven_x, b.reaction_driven_x,
                              abs(a.reaction_driven_x), 1e-9))
        for sa, sb in zip(a.steel_segments, b.steel_segments):
            self.assertEqual(sa.steel_regime, sb.steel_regime)
            self.assertTrue(close(sa.steel_alpha, sb.steel_alpha,
                                  max(abs(sa.steel_alpha), 1e-15), 1e-9))
        # Newton must actually trial several iterations on plastic steps.
        self.assertGreaterEqual(split.steps[3].newton_iterations, 2)
        self.assertGreaterEqual(a.newton_iterations, 2)
        self.assertGreater(base.steps[3].steel_segments[0].steel_alpha, 0.0)

    def test_mazars_concrete_ep_steel_both_formulations_against_reference(self):
        reference = cmp_mod.load_reference()
        payloads = {}
        for formulation in ("local_net_volume", "uniform_smeared_net"):
            model = mazars_model(formulation)
            result = pilot.solve_coupled_tie(
                model, MAZARS_LOADS, binary=BINARY,
            )
            self.assertEqual(len(result.steps), 8)
            self.assertEqual(result.steps[0].free_dofs, 31)
            payload = tie2d_adapter.build_history_payload(result)
            payloads[formulation] = payload
            report = cmp_mod.compare_history(
                payload,
                reference=reference,
                require_right_nodal_reactions_all_steps=True,
            )
            self.assert_history_pass(report)
            for idx, step in enumerate(payload["steps"]):
                self.assertLessEqual(
                    step["max_free_residual_N"],
                    1e-12 * max(abs(step["reaction_right_N"]), 1.0),
                )
                self.assertEqual(len(step["right_nodal_reactions_N"]), 4)
                self.assertLessEqual(abs(step["energy_balance_error_J"]), 1e-12)
            step2 = result.steps[2]
            # Step 2 is the indefinite-tangent saddle: the homogeneous branch
            # must stay affine at 44 250 N, not drift to the localized 41 128 N.
            self.assertLess(step2.tangent_condensed, -60e6)
            self.assertTrue(close(
                step2.tangent_condensed, -68850600.93818633,
                abs(-68850600.93818633), 1e-11,
            ))
            self.assertTrue(close(
                step2.reaction_driven_x, 44250.08012509151,
                abs(44250.08012509151), 1e-12,
            ))
            self.assertEqual(
                payload["law"], "mazars_tension_concrete_ep_steel",
            )
            self.assertGreater(
                max(el.damage for el in result.steps[2].concrete_elements),
                0.7,
            )
        self.assertNotEqual(
            payloads["local_net_volume"]["steps"][2]
            ["right_nodal_reactions_N"][0]["Rx_N"],
            payloads["uniform_smeared_net"]["steps"][2]
            ["right_nodal_reactions_N"][0]["Rx_N"],
        )

    def test_adapter_refuses_heterogeneous_mazars_aggregation(self):
        model = mazars_model("local_net_volume")
        result = pilot.solve_coupled_tie(
            model, MAZARS_LOADS[:3], binary=BINARY,
        )
        payload = tie2d_adapter.build_history_payload(result)
        self.assertEqual(payload["steps"][2]["concrete"]["regime"], "damage")
        for field, delta in (
            ("damage", 1e-4), ("kappa", 5e-6), ("sxx", 100.0),
            ("tangent", 1e4), ("secant", 1e5),
        ):
            elems = list(result.steps[2].concrete_elements)
            elems[0] = dataclasses.replace(
                elems[0], **{field: getattr(elems[0], field) + delta},
            )
            bad_step = dataclasses.replace(
                result.steps[2], concrete_elements=tuple(elems),
            )
            bad_result = dataclasses.replace(
                result, steps=(result.steps[0], result.steps[1], bad_step),
            )
            with self.assertRaises(tie2d_adapter.AdapterError) as ctx:
                tie2d_adapter.build_history_payload(bad_result)
            self.assertIn("not uniform", str(ctx.exception))
        with self.assertRaises(tie2d_adapter.AdapterError) as ctx:
            tie2d_adapter.build_history_payload(
                result, law="elastic_concrete_ep_steel",
            )
        self.assertIn("does not match", str(ctx.exception))
        short = pilot.solve_coupled_tie(
            model, MAZARS_LOADS[:2], binary=BINARY,
        )
        elems = [
            dataclasses.replace(el, eyy=1e-6)
            for el in short.steps[1].concrete_elements
        ]
        bad_step = dataclasses.replace(
            short.steps[1], concrete_elements=tuple(elems),
        )
        bad_result = dataclasses.replace(
            short, steps=(short.steps[0], bad_step),
        )
        with self.assertRaises(tie2d_adapter.AdapterError) as ctx:
            tie2d_adapter.build_history_payload(bad_result)
        self.assertIn("uniaxial", str(ctx.exception))

    def test_non_affine_mazars_matches_independent_newton_and_tangent_fd(self):
        model = non_affine_mazars_model()
        loads = (0.0, 0.0002, 0.0004, 0.0002, 0.0, 0.0003)
        result = pilot.solve_coupled_tie(model, loads, binary=BINARY)
        ref = py_mazars_solve(model, loads)
        self.assertEqual(len(result.steps), len(ref))
        damage_seen = False
        plastic_seen = False
        for idx, (step, expected) in enumerate(zip(result.steps, ref)):
            with self.subTest(step=idx):
                u = [0.0] * (2 * len(model.nodes))
                for node in step.nodes:
                    u[2 * node.node] = node.ux
                    u[2 * node.node + 1] = node.uy
                for got, want in zip(u, expected["u"]):
                    self.assertTrue(
                        close(got, want, max(abs(want), 1.0), 1e-10),
                        (idx, got, want),
                    )
                self.assertTrue(close(
                    step.tangent_condensed, expected["condensed"],
                    abs(expected["condensed"]), 1e-9,
                ))
                self.assertLessEqual(
                    step.residual_max,
                    1e-12 * max(abs(step.reaction_driven_x), 1.0) + 1e-12,
                )
                self.assertLessEqual(step.newton_iterations, 10)
                reaction_scale = max(
                    abs(step.reaction_driven_x), abs(step.reaction_fixed_x),
                )
                roundoff_floor = 1e-12 * reaction_scale
                for node in step.nodes:
                    for got, want in (
                        (node.fx_total, expected["force"][2 * node.node]),
                        (node.fy_total, expected["force"][2 * node.node + 1]),
                    ):
                        tol = max(
                            1e-8 * max(abs(got), abs(want), 1.0),
                            roundoff_floor,
                        )
                        self.assertLessEqual(
                            abs(got - want), tol, (idx, got, want, tol),
                        )
                for e, (el, kappa_ref) in enumerate(zip(
                    step.concrete_elements, expected["new_concrete"],
                )):
                    self.assertTrue(close(
                        el.kappa, kappa_ref, max(abs(kappa_ref), 1e-12), 1e-8,
                    ))
                    if el.kappa > MAZARS_K0 and el.damage > 0.0:
                        damage_seen = True
                for seg, (strain, seg_ref), state in zip(
                    step.steel_segments, expected["segments"],
                    expected["new_steel"],
                ):
                    eps_p, alpha, diss = state
                    self.assertEqual(seg.steel_regime, seg_ref["regime"])
                    self.assertTrue(close(
                        seg.steel_plastic_strain, eps_p,
                        max(abs(eps_p), 1e-12), 1e-8,
                    ))
                    self.assertTrue(close(
                        seg.steel_alpha, alpha,
                        max(abs(alpha), 1e-12), 1e-8,
                    ))
                    self.assertTrue(close(
                        seg.steel_dissipation, diss,
                        max(abs(diss), 1e-12), 1e-8,
                    ))
                    if seg.steel_regime == "plastic":
                        plastic_seen = True
        self.assertTrue(damage_seen, "non-affine path should damage concrete")
        self.assertTrue(plastic_seen, "non-affine path should plastify steel")
        last = result.steps[-1]
        max_uy = max(abs(node.uy) for node in last.nodes)
        max_dev_x = max(
            abs(node.ux - last.u_bar * model.nodes[node.node][0])
            for node in last.nodes
        )
        self.assertGreater(max_uy, 1e-6)
        self.assertGreater(max_dev_x, 1e-6)

        # Central finite-difference tangent on the loading/damage/plastic step.
        base = (0.0, 0.0002, 0.0004)
        loading_step = pilot.solve_coupled_tie(model, base, binary=BINARY).steps[-1]
        h = 1e-7
        plus = pilot.solve_coupled_tie(
            model, base[:-1] + (base[-1] + h,), binary=BINARY,
        ).steps[-1]
        minus = pilot.solve_coupled_tie(
            model, base[:-1] + (base[-1] - h,), binary=BINARY,
        ).steps[-1]
        fd = (plus.reaction_driven_x - minus.reaction_driven_x) / (2.0 * h)
        self.assertTrue(close(
            loading_step.tangent_condensed, fd, max(abs(fd), 1.0), 1e-5,
        ))
        self.assertGreater(
            max(el.damage for el in loading_step.concrete_elements), 0.5,
        )

        # Central finite difference on an unloading step with fixed damage
        # history and steel reverse/unloading response.
        base_unload = (0.0, 0.0002, 0.0004, 0.0002)
        unload_seq = pilot.solve_coupled_tie(model, base_unload, binary=BINARY)
        unload_step = unload_seq.steps[-1]
        self.assertGreater(unload_step.tangent_condensed, 0.0)
        self.assertTrue(close(
            max(el.kappa for el in unload_step.concrete_elements),
            max(el.kappa for el in unload_seq.steps[-2].concrete_elements),
            max(el.kappa for el in unload_seq.steps[-2].concrete_elements),
            1e-12,
        ))
        plus_u = pilot.solve_coupled_tie(
            model, base_unload[:-1] + (base_unload[-1] + h,), binary=BINARY,
        ).steps[-1]
        minus_u = pilot.solve_coupled_tie(
            model, base_unload[:-1] + (base_unload[-1] - h,), binary=BINARY,
        ).steps[-1]
        fd_u = ((plus_u.reaction_driven_x - minus_u.reaction_driven_x)
                / (2.0 * h))
        self.assertTrue(close(
            unload_step.tangent_condensed, fd_u, max(abs(fd_u), 1.0), 1e-6,
        ))

    def test_mazars_hold_reload_boundary_and_review_case(self):
        model = mazars_model("local_net_volume")
        a = 0.00018482733768708398
        loads = (0.0, a / 3.0, a, a, a)
        result = pilot.solve_coupled_tie(model, loads, binary=BINARY)
        self.assertEqual(len(result.steps), 5)
        step2, step3, step4 = result.steps[2], result.steps[3], result.steps[4]
        for held in (step3, step4):
            self.assertEqual(held.diss_concrete_step, 0.0)
            self.assertGreater(held.tangent_condensed, 0.0)
            self.assertTrue(close(
                held.reaction_driven_x, step2.reaction_driven_x,
                abs(step2.reaction_driven_x), 1e-12,
            ))
            tans = [el.tangent for el in held.concrete_elements]
            self.assertLessEqual(max(tans) - min(tans),
                                 1e-10 * max(abs(v) for v in tans))
            kappas = [el.kappa for el in held.concrete_elements]
            self.assertLessEqual(max(kappas) - min(kappas),
                                 1e-15 * max(max(kappas), 1e-300))
        payload = tie2d_adapter.build_history_payload(result)
        self.assertEqual(payload["steps"][3]["concrete"]["regime"], "secant")
        self.assertEqual(payload["steps"][4]["concrete"]["regime"], "secant")
        # Canonical hold and reload histories for both volume formulations.
        for formulation in ("local_net_volume", "uniform_smeared_net"):
            m = mazars_model(formulation)
            for history in (
                (0.0, 4e-5, 2e-4, 2e-4),
                (0.0, 2e-4, 2e-4, 2e-4),
                (0.0, 8e-4, 8e-4, 8e-4),
                (0.0, 8e-4, 0.0, 8e-4),
                (0.0, 8e-4, 2e-4, 8e-4),
                (0.0, 2e-4, -2e-4, 2e-4, 4e-4, -4e-4, 4e-4),
            ):
                r = pilot.solve_coupled_tie(m, history, binary=BINARY)
                tie2d_adapter.build_history_payload(r)
        # A tiny genuine growth above the relative boundary must stay positive
        # and parse with an absolute tolerance tied to the cumulative value.
        for bt in (10000.0, 1e-2):
            m = dataclasses.replace(
                mazars_model("local_net_volume"),
                concrete=pilot.MazarsConcrete(
                    EC, NU, MAZARS_K0, MAZARS_AT, bt,
                ),
            )
            inc = a * (1.0 + 1e-11)
            r = pilot.solve_coupled_tie(
                m, (0.0, a / 3.0, a, inc), binary=BINARY,
            )
            self.assertGreater(r.steps[-1].diss_concrete_step, 0.0)
            tie2d_adapter.build_history_payload(r)

    def test_mazars_small_bt_dissipation_and_direct_work(self):
        model = mazars_model("local_net_volume")
        volume = pilot.solve_coupled_tie(
            model, (0.0, 8e-4), binary=BINARY,
        ).steps[-1].volume_concrete
        for bt in (1e4, 1e3, 100.0, 1.0, 1e-2, 1e-4, 1e-8):
            with self.subTest(bt=bt):
                concrete = pilot.MazarsConcrete(
                    EC, NU, MAZARS_K0, 1.0, bt,
                )
                m = dataclasses.replace(model, concrete=concrete)
                r = pilot.solve_coupled_tie(m, (0.0, 8e-4), binary=BINARY)
                step = r.steps[-1]
                expected = mazars_diss_density_quad(
                    concrete, MAZARS_K0, 1e-3,
                ) * volume
                got = step.diss_concrete_cum
                self.assertGreaterEqual(got, 0.0)
                tol = max(1e-8 * abs(expected), 1e-18)
                self.assertLessEqual(abs(got - expected), tol,
                                     (bt, got, expected))
                tie2d_adapter.build_history_payload(r)
        # The adapter work density must be a direct stress integral, not
        # Delta U + Phi.
        concrete = pilot.MazarsConcrete(EC, 0.0, MAZARS_K0, 1.0, 1e-2)
        work, kappa, dd_step, dd_cum = tie2d_adapter.mazars_uniaxial_step(
            concrete, 0.0, 1e-3, 0.0,
        )
        self.assertAlmostEqual(kappa, 1e-3, places=15)
        expected_work = composite_gauss5(
            lambda eps: tie2d_adapter._mazars_keep(concrete, max(eps, 0.0))
            * concrete.Ec * eps,
            0.0, 1e-3, 200,
        )
        self.assertLessEqual(
            abs(work - expected_work), 1e-10 * abs(expected_work),
            (work, expected_work),
        )
        expected_diss = mazars_diss_density_quad(concrete, MAZARS_K0, 1e-3)
        self.assertLessEqual(
            abs(dd_cum - expected_diss), 1e-10 * abs(expected_diss),
            (dd_cum, expected_diss),
        )

    def test_falsified_dissipation_is_detected(self):
        model = mazars_model("local_net_volume")
        concrete = pilot.MazarsConcrete(EC, NU, MAZARS_K0, 1.0, 1e-2)
        m = dataclasses.replace(model, concrete=concrete)
        result = pilot.solve_coupled_tie(m, (0.0, 8e-4), binary=BINARY)
        payload = tie2d_adapter.build_history_payload(result)
        self.assertTrue(payload["steps"][1]["concrete"]["dissipation_cum_J"] > 0.0)
        step = result.steps[1]
        inflate = 1.25
        bad_step = dataclasses.replace(
            step,
            diss_concrete_step=step.diss_concrete_step * inflate,
            diss_concrete_cum=step.diss_concrete_cum * inflate,
            diss_total_step=step.diss_total_step + (inflate - 1.0) * step.diss_concrete_step,
            diss_total_cum=step.diss_total_cum + (inflate - 1.0) * step.diss_concrete_cum,
        )
        bad_result = dataclasses.replace(
            result, steps=(result.steps[0], bad_step),
        )
        with self.assertRaises(tie2d_adapter.AdapterError):
            tie2d_adapter.build_history_payload(bad_result)
        # Direct parser detection on a tampered global dissipation field.
        raw = subprocess.run(
            [str(BINARY), "/dev/stdin"],
            input=pilot.format_coupled_model(m, (0.0, 8e-4)),
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(raw.returncode, 0, raw.stderr)
        lines = raw.stdout.splitlines()
        gi = next(i for i, line in enumerate(lines)
                  if line.startswith("global "))
        fields = lines[gi].split()
        fields[13] = repr(float(fields[13]) * inflate + 1e-6)
        tampered = list(lines)
        tampered[gi] = " ".join(fields)
        segments = pilot._mesh_segments_for(
            m.steel, m.nodes, m.triangles, m.rebar,
        )[2]
        with self.assertRaises(pilot.PilotError):
            pilot._parse_coupled_output(
                "\n".join(tampered) + "\n", m, (0.0, 8e-4), segments,
            )

    def test_pilot_mazars_validation_and_proof_script(self):
        for kwargs in (
            dict(Ec=0.0), dict(nu=0.5), dict(nu=-1.0), dict(K0=0.0),
            dict(AT=-0.1), dict(AT=1.1), dict(BT=-1.0),
        ):
            base = dict(Ec=EC, nu=NU, K0=MAZARS_K0, AT=MAZARS_AT, BT=MAZARS_BT)
            base.update(kwargs)
            with self.assertRaises(ValueError):
                pilot.MazarsConcrete(**base)
        script = ROOT / "validation" / "tie2d_coupled" / "check.py"
        proc = subprocess.run(
            [sys.executable, "-I", str(script), "--binary", str(BINARY)],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        lines = [line for line in proc.stdout.splitlines()
                 if line.startswith("PASS ")]
        self.assertEqual(len(lines), 4)
        for law in ("elastic_concrete_ep_steel",
                    "mazars_tension_concrete_ep_steel"):
            for formulation in ("local_net_volume", "uniform_smeared_net"):
                self.assertTrue(any(
                    f"law={law}" in line and f"formulation={formulation}" in line
                    and "steps=8" in line and "failures=0" in line
                    for line in lines
                ), (law, formulation, proc.stdout))

    def test_reproducible_proof_command(self):
        script = ROOT / "validation" / "tie2d_coupled" / "check.py"
        proc = subprocess.run(
            [sys.executable, "-I", str(script), "--binary", str(BINARY)],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        lines = [line for line in proc.stdout.splitlines() if line.startswith("PASS ")]
        self.assertEqual(len(lines), 4)
        self.assertTrue(any("formulation=local_net_volume" in l and "steps=8" in l
                            and "failures=0" in l for l in lines))
        self.assertTrue(any("formulation=uniform_smeared_net" in l and "steps=8" in l
                            and "failures=0" in l for l in lines))

    def test_review_regressions_reg_and_branch_default_unchanged(self):
        base = non_affine_mazars_model()
        cases = (
            # reg.txt (first review regression) and the other refused reloads
            # from the review sample; all are single-step successes in f7c6bf77.
            ("reg1", pilot.MazarsConcrete(
                20e9, 0.2, 5e-5, 0.95, 12056.089466490726),
             pilot.Steel(210e9, 289710870.8962127, 0.0),
             (0.0, 0.00013848308530524568), [3, 10], 20298.094497700975),
            ("reg2", pilot.MazarsConcrete(
                20e9, 0.0, 1e-4, 1.0, 27335.53944029865),
             pilot.Steel(210e9, 397313894.5515868, 0.0),
             (0.0, 0.0005170253911608642), [3, 11], 24705.767779650254),
            ("reg3", pilot.MazarsConcrete(
                20e9, 0.0, 5e-5, 1.0, 2555.140943856974),
             pilot.Steel(100e9, 9004088.825923009, 10e9),
             (0.0, 0.0005375563683321893), [3, 11], 51623.479458900845),
            ("reg4", pilot.MazarsConcrete(
                30e9, 0.3, 5e-5, 0.5, 5338.766629896537),
             pilot.Steel(100e9, 117749511.0034086, 10e9),
             (0.0, 0.00031815113409127495), [3, 12], 41419.3887276456),
            # BRANCH examples from the review: old f7c6bf77 branch/results.
            ("branch1", pilot.MazarsConcrete(
                30e9, 0.3, 1e-4, 0.95, 33223.73913489862),
             pilot.Steel(210e9, 12709517.18531394, 10e9),
             (0.0, 9.95302290731284e-05), [3, 11], 12817.312286858518),
            ("branch2", pilot.MazarsConcrete(
                40e9, 0.2, 5e-5, 0.8, 13805.334181554543),
             pilot.Steel(100e9, 422498458.04344, 10e9),
             (0.0, 0.0003225082732187452), [3, 12], 36220.44590265134),
            ("branch3", pilot.MazarsConcrete(
                20e9, 0.0, 1e-4, 0.95, 49617.43009465291),
             pilot.Steel(100e9, 35763794.08223276, 2e9),
             (0.0, 0.00046474132162975236), [3, 15], 8609.17211325327),
            ("branch4", pilot.MazarsConcrete(
                30e9, 0.3, 1e-4, 0.95, 36760.52056820345),
             pilot.Steel(100e9, 290166707.55455613, 0.0),
             (0.0, 0.0006582090638198963), [3, 11], 15561.99144883853),
        )
        for label, concrete, steel, loads, expected_it, expected_r in cases:
            with self.subTest(case=label):
                model = dataclasses.replace(
                    base, concrete=concrete, steel=steel,
                )
                self.assertFalse(model.experimental_line_search)
                result = pilot.solve_coupled_tie(model, loads, binary=BINARY)
                self.assertEqual(
                    [s.newton_iterations for s in result.steps],
                    expected_it,
                )
                self.assertTrue(close(
                    result.steps[-1].reaction_driven_x, expected_r,
                    abs(expected_r), 1e-12,
                ))
                for step in result.steps:
                    scale = max(
                        abs(step.reaction_driven_x),
                        abs(step.reaction_fixed_x), 1.0,
                    )
                    self.assertLessEqual(
                        step.residual_max, 1e-12 * scale + 1e-12,
                    )
                raw = subprocess.run(
                    [str(BINARY), "/dev/stdin"],
                    input=pilot.format_coupled_model(model, loads),
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(raw.returncode, 0, raw.stderr)
                self.assertNotIn("# solver experimental_line_search", raw.stdout)

    def test_mazars_active_set_cycle_diagnostics_and_experimental_isolation(self):
        model = non_affine_mazars_model()
        a1 = 0.0002460898440272382

        def raw_failure(m, loads):
            return subprocess.run(
                [str(BINARY), "/dev/stdin"],
                input=pilot.format_coupled_model(m, loads),
                capture_output=True, text=True, timeout=30,
            )

        for name, a in (
            ("a1", a1),
            ("a2", 0.00029327551579961186),
            ("a3", 0.0004078107092158647),
        ):
            for label, loads, step in (
                ("reload", (0.0, a / 3.0, a, a / 2.0, a), 4),
                ("near+", (0.0, a / 3.0, a, a / 2.0, a * (1.0 + 1e-8)), 4),
                ("near-", (0.0, a / 3.0, a, a / 2.0, a * (1.0 - 1e-8)), 4),
                ("sub4", (
                    0.0, a / 3.0, a, a / 2.0,
                    5.0 * a / 8.0, 3.0 * a / 4.0, 7.0 * a / 8.0, a,
                ), 7),
            ):
                with self.subTest(case=name, history=label):
                    proc = raw_failure(model, loads)
                    self.assertEqual(proc.returncode, 1)
                    self.assertEqual(proc.stdout, "")
                    self.assertIn(f"step {step}:", proc.stderr)
                    self.assertIn(
                        "Newton did not converge in 50 iterations",
                        proc.stderr,
                    )
                    self.assertIn(
                        "persistent active-set cycle period 2", proc.stderr,
                    )
                    self.assertIn(
                        "distinct signatures and residual/step recurrence verified",
                        proc.stderr,
                    )

        # Crossing K0 from 0 to a1/2 is a true period-2 active-damage cycle;
        # the signature uses concrete_plane_trial.active_damage, not loading.
        k0_cross = raw_failure(model, (0.0, a1 / 2.0))
        self.assertEqual(k0_cross.returncode, 1)
        self.assertEqual(k0_cross.stdout, "")
        self.assertIn("step 1:", k0_cross.stderr)
        self.assertIn(
            "persistent active-set cycle period 2", k0_cross.stderr,
        )
        self.assertIn(
            "distinct signatures and residual/step recurrence verified",
            k0_cross.stderr,
        )

        # Explicit opt-in experimental line search: default stays f7c6bf77.
        case1 = dataclasses.replace(
            model,
            concrete=pilot.MazarsConcrete(40e9, 0.0, 5e-5, 0.5, 1e4),
            steel=pilot.Steel(100e9, 100e6, 10e9),
        )
        loads1 = (
            0.0, 0.0, 0.00014858174544635244, 0.00019212943037703886,
        )
        default_proc = raw_failure(case1, loads1)
        self.assertEqual(default_proc.returncode, 1)
        self.assertEqual(default_proc.stdout, "")
        self.assertIn("Newton did not converge in 50 iterations", default_proc.stderr)
        experimental = dataclasses.replace(
            case1, experimental_line_search=True,
        )
        result = pilot.solve_coupled_tie(
            experimental, loads1, binary=BINARY,
        )
        self.assertEqual(len(result.steps), len(loads1))
        step = result.steps[2]
        self.assertGreater(step.newton_iterations, 50)
        self.assertLessEqual(step.newton_iterations, 100)
        scale = max(
            abs(step.reaction_driven_x), abs(step.reaction_fixed_x), 1.0,
        )
        self.assertLessEqual(step.residual_max, 1e-12 * scale + 1e-12)
        prescribed = {
            (n, axis) for n, axis in tuple(case1.fixed) + tuple(case1.driven)
        }
        free_res = 0.0
        for node in step.nodes:
            if (node.node, 0) not in prescribed:
                free_res = max(free_res, abs(node.fx_total))
            if (node.node, 1) not in prescribed:
                free_res = max(free_res, abs(node.fy_total))
        self.assertLessEqual(free_res, 1e-10 * scale + 1e-9)
        self.assertGreater(step.energy_total, 0.0)
        self.assertGreaterEqual(step.diss_total_step, 0.0)
        self.assertGreaterEqual(step.diss_total_cum, 0.0)
        self.assertTrue(math.isfinite(step.tangent_condensed))
        raw = run_raw_text(pilot.format_coupled_model(experimental, loads1))
        self.assertEqual(raw.returncode, 0, raw.stderr)
        self.assertIn(
            "# solver experimental_line_search: explicit opt-in, "
            "may select another equilibrium branch\n",
            raw.stdout,
        )

        # The opt-in continuation is not attempted on a singular Newton failure.
        case2 = dataclasses.replace(
            model,
            concrete=pilot.MazarsConcrete(20e9, 0.2, 1e-4, 0.5, 50000.0),
            steel=pilot.Steel(100e9, 20e6, 10e9),
            experimental_line_search=True,
        )
        loads2 = (0.0, 0.0003353206934517339, 0.0, 0.0, 0.0)
        for m in (dataclasses.replace(case2, experimental_line_search=False),
                  case2):
            proc = raw_failure(m, loads2)
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(proc.stdout, "")
            self.assertIn("Newton tangent solve is singular", proc.stderr)
            self.assertNotIn("experimental line search", proc.stderr)

        # After an unsuccessful opt-in continuation the final error says so.
        opt_fail = dataclasses.replace(model, experimental_line_search=True)
        failed_opt = raw_failure(
            opt_fail, (0.0, a1 / 3.0, a1, a1 / 2.0, a1),
        )
        self.assertEqual(failed_opt.returncode, 1)
        self.assertEqual(failed_opt.stdout, "")
        self.assertIn(
            "persistent active-set cycle period 2", failed_opt.stderr,
        )
        self.assertIn(
            "experimental line-search continuation attempted and rejected",
            failed_opt.stderr,
        )

        # Input and Python option validation.
        text = pilot.format_coupled_model(model, (0.0, 1e-4))
        lines = text.splitlines()
        at = next(i for i, line in enumerate(lines)
                  if line.startswith("net_volume "))
        for bad_line, needle in (
            ("solver automatic", "unknown solver option"),
            ("solver", "expected: solver experimental_line_search"),
        ):
            bad = lines[:at + 1] + [bad_line] + lines[at + 1:]
            proc = run_raw_text("\n".join(bad) + "\n")
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertEqual(proc.stdout, "")
            self.assertIn(needle, proc.stderr)
        duplicate = lines[:at + 1] + [
            "solver experimental_line_search",
            "solver experimental_line_search",
        ] + lines[at + 1:]
        proc = run_raw_text("\n".join(duplicate) + "\n")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("solver option is given twice", proc.stderr)
        with self.assertRaises(ValueError):
            dataclasses.replace(model, experimental_line_search="yes")

    def test_mazars_history_hold_reversible_reload_and_reverse_plasticity(self):
        model = non_affine_mazars_model()
        for name, a in (
            ("a1", 0.0002460898440272382),
            ("a2", 0.00029327551579961186),
            ("a3", 0.0004078107092158647),
        ):
            with self.subTest(case=name, check="hold"):
                hold = pilot.solve_coupled_tie(
                    model, (0.0, a / 3.0, a, a, a), binary=BINARY,
                )
                first, held3, held4 = hold.steps[2:]
                self.assertEqual(held3.diss_total_step, 0.0)
                self.assertEqual(held4.diss_total_step, 0.0)
                for held in (held3, held4):
                    self.assertTrue(close(
                        held.reaction_driven_x, first.reaction_driven_x,
                        abs(first.reaction_driven_x), 1e-12,
                    ))
                    self.assertTrue(close(
                        held.energy_concrete, first.energy_concrete,
                        abs(first.energy_concrete), 1e-12,
                    ))
                    self.assertTrue(close(
                        held.energy_steel, first.energy_steel,
                        abs(first.energy_steel), 1e-12,
                    ))
                    for el1, el2 in zip(
                        first.concrete_elements, held.concrete_elements,
                    ):
                        self.assertTrue(close(
                            el2.kappa, el1.kappa,
                            max(abs(el1.kappa), 1e-300), 1e-12,
                        ))
                self.assertTrue(close(
                    held3.tangent_condensed, held4.tangent_condensed,
                    abs(held3.tangent_condensed), 1e-12,
                ))

            with self.subTest(case=name, check="reversible_reload"):
                compat = pilot.solve_coupled_tie(
                    model, (0.0, a / 3.0, a, 0.85 * a, a), binary=BINARY,
                )
                c2, c3, c4 = compat.steps[2:]
                for el2, el3 in zip(
                    c2.concrete_elements, c3.concrete_elements,
                ):
                    self.assertEqual(el2.kappa, el3.kappa)
                for s2, s3 in zip(c2.steel_segments, c3.steel_segments):
                    self.assertEqual(s2.steel_plastic_strain,
                                     s3.steel_plastic_strain)
                    self.assertEqual(s2.steel_alpha, s3.steel_alpha)
                    self.assertEqual(s2.steel_dissipation,
                                     s3.steel_dissipation)
                du = max(
                    max(abs(x.ux - y.ux), abs(x.uy - y.uy))
                    for x, y in zip(c4.nodes, c2.nodes)
                )
                self.assertLessEqual(du, 1e-15)
                self.assertTrue(close(
                    c4.reaction_driven_x, c2.reaction_driven_x,
                    abs(c2.reaction_driven_x), 1e-12,
                ))
                self.assertTrue(close(
                    c4.energy_concrete, c2.energy_concrete,
                    abs(c2.energy_concrete), 1e-12,
                ))
                self.assertTrue(close(
                    c4.energy_steel, c2.energy_steel,
                    abs(c2.energy_steel), 1e-12,
                ))
                self.assertEqual(c4.diss_total_step, 0.0)

            with self.subTest(case=name, check="reverse_plasticity"):
                prefix = pilot.solve_coupled_tie(
                    model, (0.0, a / 3.0, a, a / 2.0), binary=BINARY,
                )
                before, after = prefix.steps[2], prefix.steps[3]
                for el1, el2 in zip(
                    before.concrete_elements, after.concrete_elements,
                ):
                    self.assertEqual(el1.kappa, el2.kappa)
                reverse_seen = False
                for s1, s2 in zip(
                    before.steel_segments, after.steel_segments,
                ):
                    if (s2.steel_alpha > s1.steel_alpha
                            and s2.steel_plastic_strain
                            < s1.steel_plastic_strain):
                        reverse_seen = True
                    if s2.steel_alpha != s1.steel_alpha:
                        self.assertEqual(s2.steel_regime, "plastic")
                self.assertTrue(reverse_seen)

    def test_mazars_nearby_reload_targets_match_independent_newton(self):
        model = non_affine_mazars_model()
        a = 0.0002460898440272382
        for rel in (-0.02, 0.02):
            with self.subTest(rel=rel):
                loads = (0.0, a / 3.0, a, a / 2.0, a * (1.0 + rel))
                result = pilot.solve_coupled_tie(
                    model, loads, binary=BINARY,
                )
                ref = py_mazars_solve(model, loads)
                step = result.steps[-1]
                expected = ref[-1]
                u = [0.0] * (2 * len(model.nodes))
                for node in step.nodes:
                    u[2 * node.node] = node.ux
                    u[2 * node.node + 1] = node.uy
                for got, want in zip(u, expected["u"]):
                    self.assertTrue(
                        close(got, want, max(abs(want), 1.0), 1e-10),
                        (got, want),
                    )
                for el, kappa_ref in zip(
                    step.concrete_elements, expected["new_concrete"],
                ):
                    self.assertTrue(close(
                        el.kappa, kappa_ref, max(abs(kappa_ref), 1e-12),
                        1e-8,
                    ))
                self.assertTrue(close(
                    step.tangent_condensed, expected["condensed"],
                    abs(expected["condensed"]), 1e-9,
                ))

    def test_example_model_runs(self):
        for name in ("tie2d_elastic_local.txt", "tie2d_mazars_local.txt"):
            with self.subTest(example=name):
                text = (ROOT / "examples" / name).read_text()
                proc = run_raw_text(text)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(proc.stderr, "")
                globals_ = [line for line in proc.stdout.splitlines()
                            if line.startswith("global ")]
                self.assertEqual(len(globals_), 8)
                self.assertEqual(globals_[-1].split()[1], "7")
                self.assertEqual(float(globals_[0].split()[2]), 0.0)


if __name__ == "__main__":
    unittest.main()
