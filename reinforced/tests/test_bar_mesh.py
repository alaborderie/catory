"""Independent tests for the conforming T3 mesh rebar assembly increment.

The steel law, barycentric shape vectors, partitions, sparse sums, energies
and finite differences are recomputed here from their equations.  The Blood
binary is exercised through the Python pilot and directly for rejections.
"""
import json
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

import pilot  # noqa: E402

ES = 210e9
FY = 500e6
H = 2e9
AS = 0.0005


def close(got, want, scale=1.0, tol=1e-8):
    return abs(got - want) <= tol * max(abs(got), abs(want), abs(scale), 1e-300)


def steel_ref(eps, state, Es=ES, fy=FY, hardening=H):
    """Independent radial return with linear isotropic hardening."""
    eps_p, alpha, diss = state
    trial = Es * (eps - eps_p)
    yield_old = fy + hardening * alpha
    roundoff = 4.0 * 2.0 ** -52 * max(Es * (abs(eps) + abs(eps_p)), yield_old)
    excess = abs(trial) - yield_old
    if excess <= roundoff:
        stress = trial
        if excess > 0.0:
            stress = math.copysign(yield_old, trial)
        return {
            "stress": stress, "yield": yield_old, "eps_p": eps_p,
            "alpha": alpha, "dissipation": diss, "ddiss": 0.0,
            "tangent": Es, "regime": "elastic",
            "energy": 0.5 * stress * stress / Es + 0.5 * hardening * alpha * alpha,
        }
    sign = 1.0 if trial > 0.0 else -1.0
    dgamma = excess / (Es + hardening)
    alpha_new = alpha + dgamma
    eps_p_new = eps_p + sign * dgamma
    yield_new = fy + hardening * alpha_new
    stress = sign * yield_new
    ddiss = fy * dgamma
    tangent = Es * hardening / (Es + hardening) if hardening > 0.0 else 0.0
    energy = 0.5 * stress * stress / Es + 0.5 * hardening * alpha_new * alpha_new
    return {
        "stress": stress, "yield": yield_new, "eps_p": eps_p_new,
        "alpha": alpha_new, "dissipation": diss + ddiss, "ddiss": ddiss,
        "tangent": tangent, "regime": "plastic", "energy": energy,
    }


def b_ref(triangle, rebar):
    x1, y1, x2, y2, x3, y3 = (
        triangle.x1, triangle.y1, triangle.x2,
        triangle.y2, triangle.x3, triangle.y3,
    )
    det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    if det == 0.0:
        raise ValueError("degenerate reference triangle")

    def bary(px, py):
        rx, ry = px - x1, py - y1
        l2 = (rx * (y3 - y1) - (x3 - x1) * ry) / det
        l3 = ((x2 - x1) * ry - rx * (y2 - y1)) / det
        return 1.0 - l2 - l3, l2, l3

    dx, dy = rebar.qx - rebar.px, rebar.qy - rebar.py
    length = math.hypot(dx, dy)
    ex, ey = dx / length, dy / length
    d2 = (dx * (y3 - y1) - (x3 - x1) * dy) / det
    d3 = ((x2 - x1) * dy - dx * (y2 - y1)) / det
    d = [-(d2 + d3), d2, d3]
    b = []
    for c in d:
        b.extend((c / length * ex, c / length * ey))
    return tuple(b), length


def two_triangle_mesh():
    nodes = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)]
    triangles = [(0, 1, 2), (0, 2, 3)]
    return nodes, triangles


def structured_mesh(nx, ny, width=2.0, height=1.0, reverse=False):
    nodes = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            nodes.append((width * i / nx, height * j / ny))
    triangles = []
    for j in range(ny):
        for i in range(nx):
            n0 = j * (nx + 1) + i
            n1 = n0 + 1
            n2 = n0 + (nx + 1)
            n3 = n2 + 1
            t1 = (n0, n1, n3)
            t2 = (n0, n3, n2)
            if reverse:
                t1 = tuple(reversed(t1))
                t2 = tuple(reversed(t2))
            triangles.extend((t1, t2))
    return nodes, triangles


def fan_vertex_mesh():
    nodes = [
        (0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0), (1.0, 0.5),
    ]
    triangles = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
    return nodes, triangles


def affine_displacements(nodes, A):
    out = []
    for x, y in nodes:
        out.extend((A[0][0] * x + A[0][1] * y,
                    A[1][0] * x + A[1][1] * y))
    return tuple(out)


def affine_bar_strain(rebar, A):
    dx, dy = rebar.qx - rebar.px, rebar.qy - rebar.py
    length = math.hypot(dx, dy)
    ex, ey = dx / length, dy / length
    return ex * (A[0][0] * ex + A[0][1] * ey) + ey * (A[1][0] * ex + A[1][1] * ey)


def rank_one_affine(rebar, strain, direction=(1.0, 0.0)):
    dx, dy = rebar.qx - rebar.px, rebar.qy - rebar.py
    length = math.hypot(dx, dy)
    ex, ey = dx / length, dy / length
    ux, uy = direction
    t = strain / (ux * ex + uy * ey)
    # A = (t e) (u outer): u_A(X) = t (u . X) e gives bar strain eps.
    aex, aey = t * ex, t * ey
    return ((aex * ux, aex * uy), (aey * ux, aey * uy))


def sparse_dict(entries):
    return {(r, c): v for r, c, v in entries}


def force_dict(entries):
    return {r: v for r, v in entries}


def matvec_sparse(entries, vector, dof):
    out = [0.0] * dof
    for r, c, value in entries:
        out[r] += value * vector[c]
    return out


def run_raw_text(text, timeout=30):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text, encoding="utf-8")
        return subprocess.run(
            [str(BINARY), str(path)], capture_output=True, text=True,
            timeout=timeout,
        )


class MeshAssemblyTests(unittest.TestCase):
    def setUp(self):
        self.steel = pilot.Steel(ES, FY, H)
        self.nodes2, self.tris2 = two_triangle_mesh()
        self.rebar = pilot.Rebar(AS, 0.2, 0.15, 1.75, 0.85)

    def _mesh2(self):
        return self.nodes2, self.tris2, self.rebar

    def test_two_triangles_refined_mesh_and_permutations(self):
        nodes, triangles, rebar = self._mesh2()
        A = ((1.2e-3, 2.0e-4), (1.0e-4, -4.0e-4))
        u = affine_displacements(nodes, A)
        result = pilot.solve_bar_mesh(
            self.steel, nodes, triangles, rebar, [u], binary=BINARY,
        )
        self.assertEqual(len(result.segments), 2)
        self.assertEqual([s.nodes for s in result.segments],
                         [(0, 2, 3), (0, 1, 2)])
        analytic_strain = affine_bar_strain(rebar, A)
        length = math.hypot(rebar.qx - rebar.px, rebar.qy - rebar.py)
        ref = steel_ref(analytic_strain, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(result.length, length, delta=1e-12 * length)
        self.assertAlmostEqual(sum(s.length for s in result.segments), length,
                               delta=1e-12 * length)
        step = result.steps[0]
        self.assertTrue(close(step.length, length, length, 1e-12))
        self.assertTrue(close(step.energy, AS * length * ref["energy"],
                              abs(ref["energy"]) * AS * length, 1e-8))
        for seg_step in step.segments:
            self.assertTrue(close(seg_step.strain, analytic_strain,
                                  analytic_strain, 1e-10))
            self.assertEqual(seg_step.steel_regime, "elastic")
            self.assertTrue(close(seg_step.steel_stress, ref["stress"],
                                  ref["stress"], 1e-9))
            self.assertTrue(close(seg_step.segment_energy,
                                  AS * seg_step.length * ref["energy"],
                                  abs(ref["energy"]) * AS * seg_step.length, 1e-9))
        # Refined mesh gives the same bar response under the same affine field.
        for nx, ny in ((4, 2), (6, 3)):
            rnodes, rtris = structured_mesh(nx, ny)
            ru = affine_displacements(rnodes, A)
            refined = pilot.solve_bar_mesh(
                self.steel, rnodes, rtris, rebar, [ru], binary=BINARY,
            )
            self.assertGreater(len(refined.segments), 2)
            rstep = refined.steps[0]
            self.assertTrue(close(refined.length, length, length, 1e-12))
            self.assertTrue(close(step.energy, rstep.energy,
                                  abs(step.energy), 1e-9))
            for seg_step in rstep.segments:
                self.assertTrue(close(seg_step.strain, analytic_strain,
                                      analytic_strain, 1e-9))
                self.assertTrue(close(seg_step.steel_stress, ref["stress"],
                                      ref["stress"], 1e-8))
            # All segment lengths still sum to the single bar length.
            self.assertAlmostEqual(
                sum(s.length for s in refined.segments), length,
                delta=1e-11 * length,
            )
        # Node order permutations and reversed triangle orientation are inert.
        perm_nodes, perm_tris = two_triangle_mesh()
        perm_tris = [(1, 2, 0), (3, 2, 0)]  # cyclic then reversed orientation
        permuted = pilot.solve_bar_mesh(
            self.steel, perm_nodes, perm_tris, rebar, [u], binary=BINARY,
        )
        base_f = force_dict(result.steps[0].forces)
        perm_f = force_dict(permuted.steps[0].forces)
        self.assertEqual(set(base_f), set(perm_f))
        for key in base_f:
            self.assertTrue(close(perm_f[key], base_f[key],
                                  abs(base_f[key]), 1e-9))
        base_t = sparse_dict(result.steps[0].tangent)
        perm_t = sparse_dict(permuted.steps[0].tangent)
        self.assertEqual(set(base_t), set(perm_t))
        for key in base_t:
            self.assertTrue(close(perm_t[key], base_t[key],
                                  abs(base_t[key]), 1e-9))
        # Reversing the bar endpoints keeps the same bonded response.
        rev_rebar = pilot.Rebar(AS, rebar.qx, rebar.qy, rebar.px, rebar.py)
        reversed_bar = pilot.solve_bar_mesh(
            self.steel, nodes, triangles, rev_rebar, [u], binary=BINARY,
        )
        rev_f = force_dict(reversed_bar.steps[0].forces)
        self.assertEqual(set(rev_f), set(base_f))
        for key in base_f:
            self.assertTrue(close(rev_f[key], base_f[key],
                                  abs(base_f[key]), 1e-9))

    def test_vertex_crossing_and_shared_edge_unique_owner(self):
        nodes, triangles = two_triangle_mesh()
        # Bar along the shared diagonal: exactly one owner, no doubled length.
        diagonal = pilot.Rebar(AS, 0.3, 0.15, 1.7, 0.85)
        segs = pilot.partition_bar(nodes, triangles, diagonal)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].nodes, triangles[0])
        length = math.hypot(1.4, 0.7)
        self.assertTrue(close(segs[0].length, length, length, 1e-12))
        A = ((2.0e-4, 0.0), (0.0, 1.0e-4))
        u = affine_displacements(nodes, A)
        result = pilot.solve_bar_mesh(
            self.steel, nodes, triangles, diagonal, [u], binary=BINARY,
        )
        self.assertAlmostEqual(result.length, length, delta=1e-12 * length)
        strain = affine_bar_strain(diagonal, A)
        ref = steel_ref(strain, (0.0, 0.0, 0.0))
        self.assertTrue(close(result.steps[0].energy,
                              AS * length * ref["energy"],
                              abs(ref["energy"]) * AS * length, 1e-8))
        # A fan mesh: horizontal bar passes through a shared vertex.
        fnodes, ftris = fan_vertex_mesh()
        through_vertex = pilot.Rebar(AS, 0.2, 0.5, 1.8, 0.5)
        fsegs = pilot.partition_bar(fnodes, ftris, through_vertex)
        self.assertGreaterEqual(len(fsegs), 2)
        self.assertAlmostEqual(sum(s.length for s in fsegs), 1.6, delta=1e-12)
        owners = [ftris.index(s.nodes) for s in fsegs]
        self.assertEqual(len(owners), len(set(owners)))
        # Diagonal through the centre along shared edges: two owners, length once.
        diag = pilot.Rebar(AS, 0.0, 0.0, 2.0, 1.0)
        dsegs = pilot.partition_bar(fnodes, ftris, diag)
        self.assertEqual(len(dsegs), 2)
        self.assertAlmostEqual(sum(s.length for s in dsegs), math.sqrt(5.0),
                               delta=1e-12 * math.sqrt(5.0))
        self.assertEqual({ftris.index(s.nodes) for s in dsegs}, {0, 1})
        fu = affine_displacements(fnodes, A)
        fres = pilot.solve_bar_mesh(
            self.steel, fnodes, ftris, through_vertex, [fu], binary=BINARY,
        )
        self.assertAlmostEqual(fres.length, 1.6, delta=1e-12)

    def test_sparse_assembly_equilibrium_energy_and_plastic_histories(self):
        nodes, triangles, rebar = self._mesh2()
        u = (0.0, 0.0, 1.2e-3, 2.0e-4, -3.0e-4, 8.0e-4, 4.0e-4, -2.0e-4)
        result = pilot.solve_bar_mesh(
            self.steel, nodes, triangles, rebar, [u], binary=BINARY,
        )
        step = result.steps[0]
        dof = 2 * len(nodes)
        # Sparse COO format is sorted, unique, bounded and non-zero.
        self.assertTrue(all(step.forces[i][0] < step.forces[i + 1][0]
                            for i in range(len(step.forces) - 1)))
        self.assertTrue(all(step.tangent[i][:2] < step.tangent[i + 1][:2]
                            for i in range(len(step.tangent) - 1)))
        force = [0.0] * dof
        for row, value in step.forces:
            self.assertTrue(0 <= row < dof)
            self.assertNotEqual(value, 0.0)
            force[row] += value
        tangent = sparse_dict(step.tangent)
        for (r, c), value in tangent.items():
            self.assertTrue(0 <= r < dof and 0 <= c < dof)
            self.assertNotEqual(value, 0.0)
            self.assertTrue(close(tangent.get((c, r), 0.0), value,
                                  abs(value), 1e-10))
        # Global force and moment equilibrium.
        fx = sum(force[2 * i] for i in range(len(nodes)))
        fy = sum(force[2 * i + 1] for i in range(len(nodes)))
        moment = sum(nodes[i][0] * force[2 * i + 1]
                     - nodes[i][1] * force[2 * i] for i in range(len(nodes)))
        scale = max(abs(v) for v in force)
        self.assertLess(abs(fx), 1e-8 * scale)
        self.assertLess(abs(fy), 1e-8 * scale)
        self.assertLess(abs(moment), 1e-8 * scale)
        # Independent segment contributions reproduce the sparse assembly.
        force_ref = {}
        tan_ref = {}
        energy_ref = 0.0
        length_ref = 0.0
        state = (0.0, 0.0, 0.0)
        for seg, seg_step in zip(result.segments, step.segments):
            b, length = b_ref(seg.triangle, pilot.Rebar(
                AS, seg.px, seg.py, seg.qx, seg.qy))
            length_ref += length
            local = []
            for node in seg.nodes:
                local.extend(u[2 * node:2 * node + 2])
            eps = sum(b[i] * local[i] for i in range(6))
            ref = steel_ref(eps, state)
            state = (ref["eps_p"], ref["alpha"], ref["dissipation"])
            self.assertTrue(close(seg_step.strain, eps, eps, 1e-10))
            self.assertTrue(close(seg_step.steel_stress, ref["stress"],
                                  abs(ref["stress"]), 1e-8))
            self.assertTrue(close(seg_step.steel_tangent, ref["tangent"],
                                  abs(ref["tangent"]), 1e-8))
            self.assertTrue(close(seg_step.segment_energy,
                                  AS * length * ref["energy"],
                                  abs(ref["energy"]) * AS * length, 1e-8))
            energy_ref += AS * length * ref["energy"]
            axial = AS * ref["stress"]
            stiffness = AS * ref["tangent"] * length
            for i in range(6):
                row = 2 * seg.nodes[i // 2] + i % 2
                force_ref[row] = force_ref.get(row, 0.0) + axial * length * b[i]
                for j in range(6):
                    col = 2 * seg.nodes[j // 2] + j % 2
                    key = (row, col)
                    tan_ref[key] = tan_ref.get(key, 0.0) + stiffness * b[i] * b[j]
        self.assertTrue(close(result.length, length_ref, length_ref, 1e-10))
        self.assertTrue(close(step.energy, energy_ref, abs(energy_ref), 1e-8))
        for key in set(force_ref) | set(range(dof)):
            self.assertTrue(close(force_ref.get(key, 0.0), force[key], scale, 1e-8))
        tscale = max(abs(v) for v in tangent.values())
        for key in set(tan_ref) | set(tangent):
            self.assertTrue(close(tan_ref.get(key, 0.0),
                                  tangent.get(key, 0.0), tscale, 1e-8))
        # Elastic step from zero: f = K u and work 0.5 f.u = energy.
        ku = matvec_sparse(step.tangent, u, dof)
        for i in range(dof):
            self.assertTrue(close(ku[i], force[i], scale, 1e-8))
        work = 0.5 * sum(force[i] * u[i] for i in range(dof))
        self.assertTrue(close(work, step.energy, abs(step.energy), 1e-8))
        # Rigid translations and rotation leave the assembled tangent null.
        for rigid in ((1.0, 0.0) * len(nodes), (0.0, 1.0) * len(nodes),
                      tuple(v for x, y in nodes for v in (-y, x))):
            kv = matvec_sparse(step.tangent, rigid, dof)
            kv_scale = max(abs(v) for v in kval(step.tangent, rigid, dof))
            self.assertLess(max(abs(v) for v in kv),
                            1e-9 * max(kv_scale, 1e-12))

        # Non-affine history: one segment yields while the other stays elastic.
        history_u = (
            (0.0, 0.0, 0.05, 0.0, 1.0e-3, 5.0e-4, 3.0e-4, -1.0e-4),
            tuple(0.3 * v for v in (
                0.0, 0.0, 0.05, 0.0, 1.0e-3, 5.0e-4, 3.0e-4, -1.0e-4)),
            tuple(1.1 * v for v in (
                0.0, 0.0, 0.05, 0.0, 1.0e-3, 5.0e-4, 3.0e-4, -1.0e-4)),
        )
        hist = pilot.solve_bar_mesh(
            self.steel, nodes, triangles, rebar, history_u, binary=BINARY,
        )
        regimes = [[s.steel_regime for s in step.segments]
                   for step in hist.steps]
        self.assertIn("plastic", regimes[0])
        self.assertIn("elastic", regimes[0])
        states = [(0.0, 0.0, 0.0) for _ in hist.segments]
        for step in hist.steps:
            step_energy = 0.0
            step_ddiss = 0.0
            for seg_index, seg in enumerate(hist.segments):
                seg_step = step.segments[seg_index]
                b, length = b_ref(seg.triangle, pilot.Rebar(
                    AS, seg.px, seg.py, seg.qx, seg.qy))
                local = []
                for node in seg.nodes:
                    local.extend(history_u[step.step - 1][2 * node:2 * node + 2])
                eps = sum(b[i] * local[i] for i in range(6))
                ref = steel_ref(eps, states[seg_index])
                previous = states[seg_index]
                self.assertEqual(seg_step.steel_regime, ref["regime"])
                self.assertTrue(close(seg_step.steel_alpha, ref["alpha"],
                                      max(ref["alpha"], 1.0), 1e-8))
                self.assertTrue(close(seg_step.steel_plastic_strain, ref["eps_p"],
                                      max(abs(ref["eps_p"]), abs(eps)), 1e-8))
                self.assertTrue(close(seg_step.steel_dissipation,
                                      ref["dissipation"], abs(ref["dissipation"]), 1e-8))
                if seg_step.steel_regime == "elastic":
                    self.assertEqual(seg_step.steel_alpha, previous[1])
                    self.assertEqual(seg_step.steel_plastic_strain, previous[0])
                step_energy += AS * length * ref["energy"]
                step_ddiss += AS * length * ref["ddiss"]
                states[seg_index] = (ref["eps_p"], ref["alpha"], ref["dissipation"])
            self.assertTrue(close(step.energy, step_energy,
                                  abs(step_energy), 1e-8))
            self.assertTrue(close(step.dissipation_step, step_ddiss,
                                  abs(step_ddiss), 1e-8))
        # Unloading step preserves every plastic segment's state.
        for seg_index in range(len(hist.segments)):
            peak = hist.steps[0].segments[seg_index]
            unload = hist.steps[1].segments[seg_index]
            self.assertEqual(unload.steel_regime, "elastic")
            self.assertEqual(unload.steel_alpha, peak.steel_alpha)
            self.assertEqual(unload.steel_plastic_strain, peak.steel_plastic_strain)
            self.assertEqual(unload.steel_dissipation, peak.steel_dissipation)
            self.assertTrue(close(unload.steel_tangent, ES, ES, 1e-12))
        self.assertEqual(hist.steps[2].segments[1].steel_regime, "plastic")
        self.assertGreater(hist.steps[2].segments[1].steel_alpha,
                           hist.steps[0].segments[1].steel_alpha)

    def test_tie2d_steel_patch_against_decimal_histories(self):
        """Prescribe the affine patch to check the steel contribution in isolation."""
        ref = json.loads((ROOT / "validation/tie2d_reference/reference.json").read_text())
        nodes, triangles = structured_mesh(4, 3, width=0.8, height=0.15)
        bar = pilot.Rebar(3e-4, 0.0, 0.075, 0.8, 0.075)
        # Displacement response to one metre of axial end travel.
        mode = tuple(v for x, _ in nodes for v in (x / 0.8, 0.0))
        for law, history in ref["histories"].items():
            steps = history["steps"]
            loads = [tuple(s["u_bar_m"] * v for v in mode) for s in steps]
            result = pilot.solve_bar_mesh(
                self.steel, nodes, triangles, bar, loads, binary=BINARY,
            )
            self.assertEqual(len(result.segments), 8)
            self.assertEqual(len(result.steps), 8)
            dissipated = 0.0
            for record, target in zip(result.steps, steps, strict=True):
                with self.subTest(law=law, step=target["step"]):
                    steel = target["steel"]
                    self.assertEqual(len(record.segments), 8)
                    for seg in record.segments:
                        self.assertEqual(seg.steel_regime, steel["regime"])
                        self.assertAlmostEqual(seg.length, 0.1, delta=1e-15)
                        self.assertTrue(math.isclose(seg.axial_force, steel["force_N"],
                                                     rel_tol=1e-12, abs_tol=1e-9))
                        self.assertAlmostEqual(seg.steel_plastic_strain,
                                               steel["plastic_strain"], delta=1e-15)
                    # The centred bar ends halfway along the two boundary edges.
                    force = dict(record.forces)
                    for dof in range(len(mode)):
                        weight = {10: -0.5, 20: -0.5, 18: 0.5, 28: 0.5}.get(dof, 0.0)
                        self.assertAlmostEqual(force.get(dof, 0.0),
                                               weight * steel["force_N"], delta=1e-9)
                    stiffness = math.fsum(mode[i] * k * mode[j]
                                          for i, j, k in record.tangent)
                    self.assertTrue(math.isclose(stiffness, bar.As * steel["tangent_Pa"] / 0.8,
                                                 rel_tol=1e-11))
                    dissipated += record.dissipation_step
                    for actual, key in ((record.energy, "stored_energy_J"),
                                        (record.dissipation_step, "dissipation_step_J"),
                                        (dissipated, "dissipation_cum_J")):
                        self.assertTrue(math.isclose(actual, steel[key],
                                                     rel_tol=1e-12, abs_tol=1e-12), key)

    def test_affine_uniform_strain_matches_1d_analytic(self):
        nodes, triangles, rebar = self._mesh2()
        length = math.hypot(rebar.qx - rebar.px, rebar.qy - rebar.py)
        deformations = [
            ((1e-3, 0.0), (0.0, 0.0)),      # uniaxial x
            ((0.0, 0.0), (0.0, -5e-4)),     # uniaxial y
            ((0.0, 3e-4), (3e-4, 0.0)),     # shear
            ((0.0, -2e-4), (2e-4, 0.0)),    # rigid rotation
        ]
        for A in deformations:
            u = affine_displacements(nodes, A)
            result = pilot.solve_bar_mesh(
                self.steel, nodes, triangles, rebar, [u], binary=BINARY,
            )
            eps = affine_bar_strain(rebar, A)
            ref = steel_ref(eps, (0.0, 0.0, 0.0))
            for seg_step in result.steps[0].segments:
                self.assertLessEqual(abs(seg_step.strain - eps),
                                     1e-12 * max(1.0, abs(eps)))
                self.assertLessEqual(
                    abs(seg_step.steel_stress - ref["stress"]),
                    1e-7 * max(abs(ref["stress"]), ES * 1e-12),
                )
                self.assertEqual(seg_step.steel_regime, ref["regime"])
            self.assertLessEqual(
                abs(result.steps[0].energy - AS * length * ref["energy"]),
                1e-7 * max(abs(ref["energy"]) * AS * length,
                           ES * (1e-12) ** 2 * AS * length),
            )
        # Rank-one affine field gives a uniform 1D bar strain equal to eps.
        strain = 1.2e-3
        A = rank_one_affine(rebar, strain)
        u = affine_displacements(nodes, A)
        result = pilot.solve_bar_mesh(
            self.steel, nodes, triangles, rebar, [u], binary=BINARY,
        )
        ref = steel_ref(strain, (0.0, 0.0, 0.0))
        step = result.steps[0]
        for seg_step in step.segments:
            self.assertTrue(close(seg_step.strain, strain, strain, 1e-9))
            self.assertTrue(close(seg_step.axial_force, AS * ref["stress"],
                                  abs(AS * ref["stress"]), 1e-9))
        self.assertTrue(close(step.energy, AS * length * ref["energy"],
                              abs(ref["energy"]) * AS * length, 1e-8))
        # The matching 1D uniaxial tie steel response is identical.
        # (Concrete area is irrelevant to the steel-only mesh contribution.)

    def test_finite_difference_elastic_plastic_and_unloading(self):
        nodes, triangles, rebar = self._mesh2()
        dof = 2 * len(nodes)
        h = 1e-7
        u_elastic = (0.0, 0.0, 8.0e-4, 1.0e-4, -2.0e-4, 4.0e-4, 2.0e-4, -1.0e-4)
        u_plastic = (0.0, 0.0, 0.05, 0.0, 1.0e-3, 5.0e-4, 3.0e-4, -1.0e-4)
        u_unload = tuple(0.3 * v for v in u_plastic)

        def solve(history):
            return pilot.solve_bar_mesh(
                self.steel, nodes, triangles, rebar, history, binary=BINARY,
            )

        for label, prefix, target in (
            ("elastic", [], u_elastic),
            ("plastic", [], u_plastic),
            ("unload", [u_plastic], u_unload),
        ):
            base = solve(prefix + [target])
            base_step = base.steps[-1]
            tangent = sparse_dict(base_step.tangent)
            tscale = max(abs(v) for v in tangent.values())
            fd = {}
            for col in range(dof):
                plus = list(target)
                minus = list(target)
                plus[col] += h
                minus[col] -= h
                rp = solve(prefix + [tuple(plus)]).steps[-1]
                rm = solve(prefix + [tuple(minus)]).steps[-1]
                fp = force_dict(rp.forces)
                fm = force_dict(rm.forces)
                for row in range(dof):
                    fd[(row, col)] = (fp.get(row, 0.0) - fm.get(row, 0.0)) / (2.0 * h)
            fscale = max(abs(v) for v in fd.values())
            for key in set(fd) | set(tangent):
                got = tangent.get(key, 0.0)
                want = fd.get(key, 0.0)
                self.assertTrue(
                    close(got, want, max(tscale, fscale), 2e-4),
                    (label, key, got, want),
                )
            if label == "elastic":
                self.assertTrue(all(s.steel_regime == "elastic"
                                    for s in base_step.segments))
            if label == "plastic":
                self.assertIn("plastic",
                              [s.steel_regime for s in base_step.segments])
            if label == "unload":
                self.assertTrue(all(s.steel_regime == "elastic"
                                    for s in base_step.segments))
                peak = base.steps[0]
                for a, b in zip(peak.segments, base_step.segments):
                    if a.steel_regime == "plastic":
                        self.assertEqual(b.steel_alpha, a.steel_alpha)
                        self.assertEqual(b.steel_plastic_strain,
                                         a.steel_plastic_strain)
                        self.assertEqual(b.steel_dissipation,
                                         a.steel_dissipation)


def kval(entries, vector, dof):
    # Magnitude of |K| |v| row sums, used as the nullspace scale.
    mags = [0.0] * dof
    for r, c, value in entries:
        term = abs(value * vector[c])
        if term > mags[r]:
            mags[r] = term
    return mags


class MeshRejectionAndPilotTests(unittest.TestCase):
    def setUp(self):
        self.steel = pilot.Steel(ES, FY, H)
        self.rebar = pilot.Rebar(AS, 0.2, 0.15, 1.75, 0.85)

    def assert_rejected_text(self, text, code=2):
        proc = run_raw_text(text)
        self.assertEqual(proc.returncode, code, (proc.stdout, proc.stderr))
        self.assertEqual(proc.stdout, "")
        self.assertTrue(proc.stderr.startswith("reinforced:"), proc.stderr)

    def test_mesh_validation_refuses_gaps_overlaps_and_nonconforming_meshes(self):
        nodes, triangles = two_triangle_mesh()
        # Gap between two separated triangles.
        gap_nodes = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
                     (2.2, 0.0), (3.2, 0.0), (2.2, 1.0)]
        gap_tris = [(0, 1, 2), (3, 4, 5)]
        with self.assertRaises(ValueError):
            pilot.partition_bar(gap_nodes, gap_tris, self.rebar)
        with self.assertRaises(ValueError):
            pilot.solve_bar_mesh(
                self.steel, gap_nodes, gap_tris, self.rebar,
                [(0.0,) * 12], binary=BINARY,
            )
        # Overlapping triangles (one node inside another triangle).
        overlap_nodes = [(0.0, 0.0), (2.0, 0.0), (0.0, 2.0), (0.0, 0.5)]
        overlap_tris = [(0, 1, 2), (0, 3, 1)]
        with self.assertRaises(ValueError):
            pilot.partition_bar(overlap_nodes, overlap_tris, self.rebar)
        # Edge crossing without a shared node.
        cross_nodes = [(0.0, 0.0), (2.0, 0.0), (0.0, 2.0),
                       (0.5, -1.0), (2.5, 1.0), (0.5, -2.0)]
        cross_tris = [(0, 1, 2), (3, 4, 5)]
        with self.assertRaises(ValueError):
            pilot.partition_bar(cross_nodes, cross_tris, self.rebar)
        # Hanging node on a triangle edge.
        hanging_nodes = [(0.0, 0.0), (2.0, 0.0), (0.0, 2.0), (1.0, 0.0),
                         (1.0, 1.0)]
        hanging_tris = [(0, 1, 2), (3, 4, 1)]
        with self.assertRaises(ValueError):
            pilot.partition_bar(hanging_nodes, hanging_tris, self.rebar)
        # Duplicate triangle / duplicate node coordinates / bad indices.
        for bad_nodes, bad_tris in (
            (nodes, [(0, 1, 2), (2, 1, 0)]),
            ([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)],
             [(0, 1, 2)]),
            (nodes, [(0, 1, 3)]),
            (nodes, [(0, 1, 1)]),
            (nodes, [(0, 1)]),
            ([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)], [(0, 1, 2)]),
        ):
            with self.assertRaises(ValueError):
                pilot.partition_bar(bad_nodes, bad_tris, self.rebar)
        # Bar with an endpoint outside and bar with zero length.
        with self.assertRaises(ValueError):
            pilot.partition_bar(nodes, triangles,
                                pilot.Rebar(AS, 1.5, 0.5, 2.5, 0.5))
        with self.assertRaises(ValueError):
            pilot.partition_bar(nodes, triangles,
                                pilot.Rebar(AS, 0.5, 0.5, 0.5, 0.5))
        with self.assertRaises(ValueError):
            pilot.partition_bar(nodes, triangles,
                                pilot.Rebar(AS, 0.2, 0.15, float("nan"), 0.5))
        # Bad displacements are rejected before running Blood.
        for disp in ([(0.0,) * 7], [(0.0,) * 9], [()],
                     [(0.0,) * 7 + (float("nan"),)]):
            with self.assertRaises(ValueError):
                pilot.solve_bar_mesh(
                    self.steel, nodes, triangles, self.rebar, disp,
                    binary=BINARY,
                )
        with self.assertRaises(ValueError):
            pilot.solve_bar_mesh(
                self.steel, nodes, triangles, self.rebar, [], binary=BINARY,
            )

    def test_near_edge_owner_independent_of_order(self):
        nodes, triangles = two_triangle_mesh()
        for sign, owner in ((-1, triangles[0]), (1, triangles[1])):
            for delta in (1e-10, 5e-10):
                for order in (triangles, triangles[::-1]):
                    p = (0.3, 0.15 + sign * delta)
                    q = (1.7, 0.85 + sign * delta)
                    for start, end in ((p, q), (q, p)):
                        bar = pilot.Rebar(AS, *start, *end)
                        segment, = pilot.partition_bar(nodes, order, bar)
                        self.assertEqual(segment.nodes, owner)

    def test_blood_bounds_nodes_before_dof_multiplication(self):
        nodes, triangles = two_triangle_mesh()
        valid = pilot.format_mesh_bar_model(
            self.steel, nodes, triangles, self.rebar, [(0.0,) * 8],
        )
        self.assertIn("nodes 4", valid)
        for count in (500001, 2**63, 2**64 - 1):
            self.assert_rejected_text(valid.replace("nodes 4", f"nodes {count}"))

    def test_blood_rejects_broken_segment_chains(self):
        nodes, triangles = two_triangle_mesh()
        u = affine_displacements(nodes, ((1e-3, 0.0), (0.0, 0.0)))
        valid = pilot.format_mesh_bar_model(
            self.steel, nodes, triangles, self.rebar, [u],
        )
        self.assertEqual(run_raw_text(valid).returncode, 0)
        lines = valid.splitlines()
        seg_lines = [i for i, line in enumerate(lines)
                     if line.startswith("segment ")]
        self.assertEqual(len(seg_lines), 2)
        # Remove the last segment: gap / incomplete bar coverage.
        missing = list(lines)
        del missing[seg_lines[-1]]
        self.assert_rejected_text("\n".join(missing) + "\n")
        # Duplicate the first segment: overlap / double-counted length.
        duplicate = list(lines)
        duplicate.insert(seg_lines[-1], lines[seg_lines[0]])
        self.assert_rejected_text("\n".join(duplicate) + "\n")
        # Reversed segment orientation.
        reversed_seg = list(lines)
        fields = reversed_seg[seg_lines[0]].split()
        # Swap p and q in the segment record.
        fields[10], fields[11], fields[12], fields[13] = (
            fields[12], fields[13], fields[10], fields[11],
        )
        reversed_seg[seg_lines[0]] = " ".join(fields)
        self.assert_rejected_text("\n".join(reversed_seg) + "\n")
        # Wrong displacement count.
        bad_disp = [line for line in lines if not line.startswith("displacement ")]
        bad_disp.append("displacement " + " ".join(["0"] * 7))
        self.assert_rejected_text("\n".join(bad_disp) + "\n")
        # Missing nodes / missing segment / wrong keyword.
        self.assert_rejected_text(
            "\n".join(line for line in lines if not line.startswith("nodes ")) + "\n")
        self.assert_rejected_text(
            "\n".join(line for line in lines if not line.startswith("segment ")) + "\n")
        self.assert_rejected_text(valid + "unknown 1\n")

    def test_pilot_mesh_parser_rejects_tampered_output(self):
        nodes, triangles = two_triangle_mesh()
        u = affine_displacements(nodes, ((1e-3, 2e-4), (1e-4, -4e-4)))
        result = pilot.solve_bar_mesh(
            self.steel, nodes, triangles, self.rebar, [u], binary=BINARY,
        )
        self.assertEqual(len(result.segments), 2)
        text = pilot.format_mesh_bar_model(
            self.steel, nodes, triangles, self.rebar, [u],
        )
        proc = run_raw_text(text)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        stdout = proc.stdout
        lines = stdout.splitlines()
        self.assertEqual(len(pilot._parse_mesh_bar_output(
            stdout, self.steel, result.nodes, result.triangles,
            self.rebar, result.segments, (u,),
        )), 1)
        force_idx = next(i for i, line in enumerate(lines)
                         if line.startswith("force "))
        tangent_idx = next(i for i, line in enumerate(lines)
                           if line.startswith("tangent "))
        seg_idx = next(i for i, line in enumerate(lines)
                       if line.startswith("segment "))
        global_idx = next(i for i, line in enumerate(lines)
                          if line.startswith("global "))
        mutations = [
            lambda f: f.__setitem__(3, str(float(f[3]) + 1.0)),
            lambda f: f.__setitem__(2, "99"),
        ]
        for mutate in mutations:
            tampered = list(lines)
            fields = tampered[force_idx].split()
            mutate(fields)
            tampered[force_idx] = " ".join(fields)
            with self.assertRaises(pilot.PilotError):
                pilot._parse_mesh_bar_output(
                    "\n".join(tampered) + "\n", self.steel, result.nodes,
                    result.triangles, self.rebar, result.segments, (u,),
                )
        for mutate in (
            lambda f: f.__setitem__(4, str(float(f[4]) * 2.0)),
            lambda f: f.__setitem__(3, str(int(f[3]) + 1)),
            lambda f: f.__setitem__(2, str(int(f[2]) + 1)),
        ):
            tampered = list(lines)
            fields = tampered[tangent_idx].split()
            mutate(fields)
            tampered[tangent_idx] = " ".join(fields)
            with self.assertRaises(pilot.PilotError):
                pilot._parse_mesh_bar_output(
                    "\n".join(tampered) + "\n", self.steel, result.nodes,
                    result.triangles, self.rebar, result.segments, (u,),
                )
        for mutate in (
            lambda f: f.__setitem__(5, str(float(f[5]) * 1.5)),
            lambda f: f.__setitem__(13, "plastic"),
            lambda f: f.__setitem__(14, str(float(f[14]) + 1.0)),
            lambda f: f.__setitem__(4, "1e-2"),
        ):
            tampered = list(lines)
            fields = tampered[seg_idx].split()
            mutate(fields)
            tampered[seg_idx] = " ".join(fields)
            with self.assertRaises(pilot.PilotError):
                pilot._parse_mesh_bar_output(
                    "\n".join(tampered) + "\n", self.steel, result.nodes,
                    result.triangles, self.rebar, result.segments, (u,),
                )
        for mutate in (
            lambda f: f.__setitem__(3, str(float(f[3]) * 1.5)),
            lambda f: f.__setitem__(5, str(int(f[5]) + 1)),
            lambda f: f.__setitem__(2, str(float(f[2]) + 0.1)),
        ):
            tampered = list(lines)
            fields = tampered[global_idx].split()
            mutate(fields)
            tampered[global_idx] = " ".join(fields)
            with self.assertRaises(pilot.PilotError):
                pilot._parse_mesh_bar_output(
                    "\n".join(tampered) + "\n", self.steel, result.nodes,
                    result.triangles, self.rebar, result.segments, (u,),
                )
        # Missing or reordered sparse lines are refused.
        with self.assertRaises(pilot.PilotError):
            pilot._parse_mesh_bar_output(
                "\n".join(line for i, line in enumerate(lines) if i != force_idx) + "\n",
                self.steel, result.nodes, result.triangles, self.rebar,
                result.segments, (u,),
            )
        tampered = list(lines)
        tampered[tangent_idx], tampered[tangent_idx + 1] = (
            tampered[tangent_idx + 1], tampered[tangent_idx],
        )
        with self.assertRaises(pilot.PilotError):
            pilot._parse_mesh_bar_output(
                "\n".join(tampered) + "\n", self.steel, result.nodes,
                result.triangles, self.rebar, result.segments, (u,),
            )
        with self.assertRaises(pilot.PilotError):
            pilot._parse_mesh_bar_output(
                "garbage\n", self.steel, result.nodes, result.triangles,
                self.rebar, result.segments, (u,),
            )


if __name__ == "__main__":
    unittest.main()
