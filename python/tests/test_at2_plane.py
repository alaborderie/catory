"""End-to-end tests of the Python plane-stress AT2 phase-field API.

The strip oracle below is independent of Blood. For a homogeneous uniaxial
plane-stress state the undegraded driving energy density is
H = 0.5 E strain^2, the AT2 homogeneous damage is
d = max(d_old, 2(1-eta)H / (2(1-eta)H + Gc/length)), the degradation is
g = eta + (1-eta)(1-d)^2, the degraded stress is g E strain, the elastic
energy is volume g H and the fracture energy is volume Gc d^2/(2 length).
Tension and compression are isotropic in this model.
"""

import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import FrozenInstanceError
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import engine as catory_engine  # noqa: E402
from catory import results as result_module  # noqa: E402

REL = 1e-7

E = 1000.0
NU = 0.3
THICKNESS = 0.1
PEAK = 3e-4
AT2 = (1e-5, 0.1, 1e-4)
FRACTIONS = (0.5, 1.0, 0.35, 0.0, 0.8)


def make_strip(fractions=FRACTIONS, at2=AT2, cracks=None, axial=1.0,
               nx=2, ny=2):
    mesh = catory.rectangle(1.0, 0.2, nx, ny)
    options = {"at2": at2} if at2 is not None else {}
    if cracks is not None:
        options["at2_cracks"] = cracks
    model = catory.PlaneModel(
        mesh, E, NU, THICKNESS, fractions=fractions, **options)
    model.fix("xmin", ux=0.0)
    model.fix(0, uy=0.0)
    model.fix("xmax", ux=axial * PEAK)
    return model, mesh


def strip_oracle(fractions=FRACTIONS, at2=AT2, axial=1.0):
    gc, length, eta = at2
    area = THICKNESS * 0.2
    damage = 0.0
    rows = []
    for fraction in fractions:
        strain = axial * PEAK * fraction
        h = 0.5 * E * strain * strain
        drive = 2.0 * (1.0 - eta) * h
        damage = max(damage, drive / (drive + gc / length))
        degradation = eta + (1.0 - eta) * (1.0 - damage) ** 2
        stress = degradation * E * strain
        elastic = area * degradation * h
        fracture = area * 0.5 * gc * damage * damage / length
        rows.append({
            "fraction": fraction,
            "strain": strain,
            "damage": damage,
            "mean_g": degradation,
            "stress": stress,
            "elastic_J": elastic,
            "fracture_J": fracture,
            "total_J": elastic + fracture,
        })
    return rows


def read_vtu(path):
    piece = ET.parse(path).getroot().find("UnstructuredGrid/Piece")
    arrays = {}
    for kind in ("PointData", "CellData"):
        parent = piece.find(kind)
        if parent is None:
            continue
        for array in parent.findall("DataArray"):
            width = int(array.get("NumberOfComponents", 1))
            values = [float(value) for value in array.text.split()]
            arrays[array.get("Name")] = (kind, width, values)
    return piece, arrays


class Close(unittest.TestCase):
    def close(self, got, want, scale, rel=1e-6):
        self.assertLessEqual(
            abs(got - want),
            rel * max(abs(scale), abs(want), 1e-300) + 1e-12,
            f"got {got!r}, want {want!r}, scale {scale!r}")


class TensionCycle(Close):
    def check_cycle(self, result, mesh, direct):
        oracle = strip_oracle()
        self.assertEqual(result.method, "ldlt" if direct else "cg")
        self.assertEqual(result.factor_bytes > 0, direct)
        self.assertIsInstance(result.fraction_history, tuple)
        self.assertIs(result.fractions, result.fraction_history)
        self.assertEqual(len(result.fraction_history), len(FRACTIONS))
        area = THICKNESS * 0.2
        for step, (record, ref) in enumerate(
                zip(result.fraction_history, oracle), 1):
            self.assertIsInstance(record, catory.At2FractionRecord)
            self.assertEqual(record.fraction, ref["fraction"])
            self.assertEqual(record.step, step)
            self.assertGreaterEqual(record.alternations, 1)
            self.assertLessEqual(record.alternations, 500)
            self.assertGreaterEqual(record.linear_iterations, 0)
            self.assertGreaterEqual(record.sweeps, 1)
            self.assertLessEqual(record.sweeps, 100000)
            self.assertGreaterEqual(record.mechanical_residual, 0.0)
            self.assertLessEqual(record.mechanical_residual, 1e-9)
            self.assertGreaterEqual(record.damage_residual, 0.0)
            self.assertLessEqual(record.damage_residual, 1e-9)
            self.assertEqual(record.iterations, record.alternations)
            self.assertEqual(record.damage_iterations, record.sweeps)
            self.assertEqual(record.accepted_residual_norm,
                             record.mechanical_residual)
            self.assertEqual(record.elastic_J, record.elastic_energy_J)
            self.assertEqual(record.fracture_J, record.fracture_energy_J)
            self.assertEqual(record.total_J, record.total_energy_J)
            self.assertIsInstance(record.nodes, tuple)
            self.assertIsInstance(record.elements, tuple)
            self.assertEqual(len(record.nodes), len(mesh.points))
            self.assertEqual(len(record.elements), len(mesh.cells))
            self.close(record.elastic_energy_J, ref["elastic_J"],
                       ref["total_J"], 1e-6)
            self.close(record.fracture_energy_J, ref["fracture_J"],
                       ref["total_J"], 1e-6)
            self.close(record.total_energy_J, ref["total_J"],
                       ref["total_J"], 1e-6)
            stress = ref["stress"]
            for index, (node, x_y) in enumerate(zip(record.nodes,
                                                    mesh.points)):
                self.assertIsInstance(node, catory.At2NodeRecord)
                self.assertEqual(node.node, index)
                self.assertEqual(node.index, index)
                self.close(node.damage, ref["damage"], 1.0, 1e-6)
                x, y = x_y
                self.close(node.ux_m, x * ref["strain"],
                           abs(x * ref["strain"]) + 1e-12, 1e-6)
                self.close(node.uy_m, -NU * ref["strain"] * y,
                           abs(NU * ref["strain"] * y) + 1e-12, 1e-6)
                self.assertEqual(node.displacement_m, (node.ux_m, node.uy_m))
                self.assertEqual(node.reaction_N, (node.rx_N, node.ry_N))
            reaction = sum(record.nodes[index].rx_N for index in (2, 5, 8))
            self.close(reaction, stress * area, abs(stress * area) + 1e-12,
                       1e-6 if ref["fraction"] != 0.0 else 1e-9)
            for cell, element in enumerate(record.elements):
                self.assertIsInstance(element, catory.At2ElementRecord)
                self.assertEqual(element.element, cell)
                self.assertEqual(element.index, cell)
                self.assertEqual(element.degradation, element.mean_g)
                self.close(element.mean_g, ref["mean_g"], 1.0, 1e-6)
            if ref["fraction"] == 0.0:
                self.assertLessEqual(record.elastic_energy_J, 1e-15)
                for node in record.nodes:
                    self.assertEqual(node.ux_m, 0.0)
                    self.assertEqual(node.uy_m, 0.0)
                    self.close(node.damage, ref["damage"], 1.0, 1e-6)
        kappas = [[node.damage for node in record.nodes]
                  for record in result.fraction_history]
        for node in range(len(mesh.points)):
            values = [row[node] for row in kappas]
            for a, b in zip(values, values[1:]):
                self.assertGreaterEqual(b, a - 1e-12)
            self.assertGreater(values[1], 0.0)
            self.assertEqual(values[-1], values[1])
        final = result.fraction_history[-1]
        self.assertEqual(result.damage,
                         [node.damage for node in final.nodes])
        self.assertEqual(result.mean_g,
                         [element.mean_g for element in final.elements])
        self.assertEqual(result.kappa, [])
        self.assertIs(result.at2_damage, result.damage)
        self.assertIs(result.at2_mean_g, result.mean_g)
        self.assertIs(result.at2_nodes, final.nodes)
        self.assertIs(result.at2_elements, final.elements)
        self.assertEqual(result.elastic_energy_J, final.elastic_energy_J)
        self.assertEqual(result.fracture_energy_J, final.fracture_energy_J)
        self.assertEqual(result.total_energy_J, final.total_energy_J)
        final_ref = oracle[-1]
        for (sxx, syy, sxy), vm in zip(result.stress, result.von_mises):
            self.close(sxx, final_ref["stress"], abs(final_ref["stress"]),
                       1e-6)
            self.close(syy, 0.0, abs(final_ref["stress"]), 1e-6)
            self.close(sxy, 0.0, abs(final_ref["stress"]), 1e-6)
            self.close(vm, abs(final_ref["stress"]),
                       abs(final_ref["stress"]), 1e-6)
        return result

    def test_tension_cycle_pcg_and_direct_match_oracle(self):
        runs = {}
        for direct in (False, True):
            with self.subTest(direct=direct):
                model, mesh = make_strip()
                result = model.solve(direct=direct)
                runs[direct] = self.check_cycle(result, mesh, direct)
        for a, b in zip(runs[False].fraction_history,
                        runs[True].fraction_history):
            for na, nb in zip(a.nodes, b.nodes):
                self.close(na.damage, nb.damage, 1.0, 1e-5)
                self.close(na.rx_N, nb.rx_N, abs(na.rx_N) + 1e-12, 1e-5)
            for ea, eb in zip(a.elements, b.elements):
                self.close(ea.mean_g, eb.mean_g, 1.0, 1e-5)
            self.close(a.total_energy_J, b.total_energy_J,
                       abs(a.total_energy_J) + 1e-30, 1e-5)

    def test_history_records_are_immutable(self):
        model, mesh = make_strip(fractions=(0.5, 1.0))
        result = model.solve()
        record = result.fraction_history[0]
        node = record.nodes[0]
        element = record.elements[0]
        self.assertIsInstance(result.fraction_history, tuple)
        self.assertIsInstance(record.nodes, tuple)
        self.assertIsInstance(record.elements, tuple)
        with self.assertRaises(FrozenInstanceError):
            record.fraction = 0.1
        with self.assertRaises(FrozenInstanceError):
            record.alternations = 0
        with self.assertRaises(FrozenInstanceError):
            node.damage = 0.5
        with self.assertRaises(FrozenInstanceError):
            element.mean_g = 0.5
        with self.assertRaises(AttributeError):
            record.nodes = ()
        with self.assertRaises(AttributeError):
            node.damage = 0.0

    def test_isotropic_compression_matches_tension(self):
        fractions = (0.5, 1.0)
        tension_model, _ = make_strip(fractions=fractions, axial=1.0)
        compression_model, _ = make_strip(fractions=fractions, axial=-1.0)
        tension = tension_model.solve()
        compression = compression_model.solve()
        tension_oracle = strip_oracle(fractions, axial=1.0)
        compression_oracle = strip_oracle(fractions, axial=-1.0)
        for record, ref, cref in zip(
                compression.fraction_history, compression_oracle,
                tension_oracle):
            self.assertLess(record.fraction, 1.01)
            for node in record.nodes:
                self.close(node.damage, ref["damage"], 1.0, 1e-6)
            for element in record.elements:
                self.close(element.mean_g, ref["mean_g"], 1.0, 1e-6)
        for t_record, c_record in zip(tension.fraction_history,
                                      compression.fraction_history):
            for tn, cn in zip(t_record.nodes, c_record.nodes):
                self.close(cn.damage, tn.damage, 1.0, 1e-5)
                self.close(cn.ux_m, -tn.ux_m,
                           abs(tn.ux_m) + 1e-12, 1e-5)
                self.close(cn.uy_m, -tn.uy_m,
                           abs(tn.uy_m) + 1e-12, 1e-5)
            for te, ce in zip(t_record.elements, c_record.elements):
                self.close(ce.mean_g, te.mean_g, 1.0, 1e-5)
            self.close(c_record.elastic_energy_J, t_record.elastic_energy_J,
                       abs(t_record.elastic_energy_J) + 1e-30, 1e-5)
            self.close(c_record.fracture_energy_J, t_record.fracture_energy_J,
                       abs(t_record.fracture_energy_J) + 1e-30, 1e-5)
        final = compression.fraction_history[-1]
        ref = compression_oracle[-1]
        for sxx, syy, sxy in compression.stress:
            self.close(sxx, ref["stress"], abs(ref["stress"]), 1e-6)
            self.assertLess(sxx, 0.0)
            self.close(syy, 0.0, abs(ref["stress"]), 1e-6)
            self.close(sxy, 0.0, abs(ref["stress"]), 1e-6)
        reaction = sum(final.nodes[index].rx_N for index in (2, 5, 8))
        self.close(reaction, ref["stress"] * THICKNESS * 0.2,
                   abs(ref["stress"] * THICKNESS * 0.2), 1e-6)
        self.assertLess(reaction, 0.0)
        for tn, cn in zip(tension.fraction_history[-1].nodes,
                          final.nodes):
            self.close(cn.rx_N, -tn.rx_N, abs(tn.rx_N) + 1e-12, 1e-5)

    def test_crack_group_materials_and_text_composition(self):
        mesh = catory.rectangle(1.0, 0.2, 1, 2)
        model = catory.PlaneModel(
            mesh, E, NU, THICKNESS, at2=AT2, fractions=(0.5, 1.0),
            at2_cracks="ymin")
        self.assertEqual(model.at2, AT2)
        self.assertEqual((model.at2_gc, model.at2_length, model.at2_eta), AT2)
        self.assertEqual(model.at2_cracks, (0, 1))
        self.assertEqual(model.at2_crack_nodes, (0, 1))
        model.fix("xmin", ux=0.0)
        model.fix(0, uy=0.0)
        model.fix("xmax", ux=PEAK)
        model.assign_material(mesh.cell_group([0, 2]),
                              catory.Material(young=2000.0, poisson=0.45))
        before = model.to_text()
        lines = before.splitlines()
        self.assertIn("at2 1e-05 0.1 0.0001", lines)
        self.assertEqual(sum(line.startswith("at2 ") for line in lines), 1)
        self.assertEqual([line for line in lines
                          if line.startswith("at2_crack ")],
                         ["at2_crack 1", "at2_crack 2"])
        self.assertIn("material_element 1 2000.0 0.45", lines)
        self.assertIn("material_element 3 2000.0 0.45", lines)
        model.at2_crack(0)
        model.add_at2_crack([1])
        self.assertEqual(model.to_text(), before)
        result = model.solve()
        for record in result.fraction_history:
            self.assertTrue(record.nodes[0].damage == 1.0)
            self.assertTrue(record.nodes[1].damage == 1.0)
            for node in record.nodes[2:]:
                self.assertLess(node.damage, 1.0)
        self.assertEqual(result.damage[0], 1.0)
        self.assertEqual(result.damage[1], 1.0)
        # Repeated fractions stay separate records and history is irreversible.
        repeated_mesh = catory.rectangle(1.0, 0.2, 1, 1)
        repeated = catory.PlaneModel(
            repeated_mesh, E, NU, THICKNESS, at2=AT2,
            fractions=(0.5, 0.5, 1.0, 0.5))
        repeated.fix("xmin", ux=0.0)
        repeated.fix(0, uy=0.0)
        repeated.fix("xmax", ux=PEAK)
        repeated_result = repeated.solve()
        self.assertEqual([record.fraction for record in
                          repeated_result.fraction_history],
                         [0.5, 0.5, 1.0, 0.5])
        self.assertEqual([record.step for record in
                          repeated_result.fraction_history], [1, 2, 3, 4])
        first = repeated_result.fraction_history[0]
        second = repeated_result.fraction_history[1]
        for na, nb in zip(first.nodes, second.nodes):
            self.close(nb.damage, na.damage, 1.0, 1e-7)

    def test_rotation_does_not_hide_small_strain_in_python_checks(self):
        for cell in ((0, 1, 2), (2, 0, 1), (2, 1, 0)):
            mesh = catory.Mesh([(0., 0.), (1., 0.), (0., 1.)], [cell])
            for direct in (False, True):
                with self.subTest(cell=cell, direct=direct):
                    model = catory.PlaneModel(mesh, 1., 0., 1., at2=(5e-53, 1., 0.5))
                    model.fix(0, ux=0., uy=0.)
                    model.fix(1, ux=1e-26, uy=0.01)
                    model.fix(2, ux=-0.01, uy=0.)
                    result = model.solve(direct=direct)
                    for value in result.damage:
                        self.assertAlmostEqual(value, 0.5, delta=1e-9)
                    self.assertAlmostEqual(
                        result.fraction_history[0].total_energy_J / 1.875e-53, 1., delta=1e-10)

    def test_reaction_product_keeps_geometry_scale(self):
        cases = ((1e50, 1e100, 1e150, 5e139, 1e20, 3.125e269),
                 (1e-100, 1e-100, 1e-100, 5e-101, 1e-50, 3.125e-251))
        for size, thickness, young, gc, extension, force in cases:
            mesh = catory.Mesh([(0., 0.), (size, 0.), (0., size)], [(0, 1, 2)])
            for direct in (False, True):
                with self.subTest(size=size, direct=direct):
                    model = catory.PlaneModel(mesh, young, 0., thickness, at2=(gc, size, 0.5))
                    model.fix(0, ux=0., uy=0.)
                    model.fix(1, ux=extension, uy=0.)
                    model.fix(2, ux=0., uy=0.)
                    result = model.solve(direct=direct)
                    self.assertAlmostEqual(result.reaction[0][0] / force, -1., delta=1e-9)
                    self.assertAlmostEqual(result.damage[0], 0.5, delta=1e-9)

    def test_extreme_material_and_thickness_scales(self):
        mesh = catory.Mesh([(0., 0.), (1., 0.), (0., 1.)], [(0, 1, 2)])
        for young, thickness, gc in ((1e200, 1e-200, 5e195), (1e-200, 1e200, 5e-205)):
            for direct in (False, True):
                with self.subTest(young=young, direct=direct):
                    model = catory.PlaneModel(mesh, young, 0., thickness, at2=(gc, 1., 0.5))
                    model.fix(0, ux=0., uy=0.)
                    model.fix(1, ux=0.01, uy=0.)
                    model.fix(2, ux=0., uy=0.)
                    result = model.solve(direct=direct)
                    self.assertAlmostEqual(result.fraction_history[0].elastic_energy_J,
                                           1.5625e-5, delta=1e-14)

    def test_free_extension_under_rotation(self):
        from itertools import permutations
        for cell in permutations(range(3)):
            mesh = catory.Mesh([(0., 0.), (1., 0.), (0., 1.)], [cell])
            for direct in (False, True):
                with self.subTest(cell=cell, direct=direct):
                    model = catory.PlaneModel(mesh, 1e26, 0., 1., at2=(5e-27, 1., 0.5))
                    model.fix(0, uy=0.)
                    model.fix(1, ux=1e-26, uy=0.01)
                    model.fix(2, ux=-0.01, uy=0.)
                    result = model.solve(direct=direct)
                    self.assertAlmostEqual(result.displacement[0][0]/1e-26, 2/3, delta=1e-10)
                    self.assertAlmostEqual(result.damage[0], 0.25, delta=1e-9)

    def test_short_edge_projection_survives_node_permutations(self):
        from itertools import permutations
        points = [(1., 1.), (0., 1.), (2.**-80, 2.)]
        for cell in permutations(range(3)):
            mesh = catory.Mesh(points, [cell])
            for direct in (False, True):
                for free in (False, True):
                    with self.subTest(cell=cell, direct=direct, free=free):
                        model = catory.PlaneModel(mesh, 2.**86, 0., 1., at2=(2.**74, 1., 0.5))
                        for i, (x, y) in enumerate(points):
                            model.fix(i, ux=x/64, uy=None if free and i == 0 else (y-1)/64)
                        result = model.solve(direct=direct)
                        if free:
                            self.assertAlmostEqual(result.displacement[0][1] / 2.**-85, 1., delta=1e-9)
                            self.assertLess(abs(result.reaction[0][1]), 1e-9)
                        else:
                            self.assertAlmostEqual(result.reaction[0][1], -0.3125, delta=1e-9)

    def test_unrepresentable_edge_projection_is_rejected(self):
        from itertools import permutations
        size = 2.**60
        points = [(size, size), (0., size), (2.**-1016, 2 * size)]
        for cell in permutations(range(3)):
            mesh = catory.Mesh(points, [cell])
            for direct in (False, True):
                with self.subTest(cell=cell, direct=direct):
                    model = catory.PlaneModel(mesh, 2.**905, 0.25, 1.,
                                              at2=(2.**952 / 0.9375, size, 0.5))
                    for i, (_, y) in enumerate(points):
                        model.fix(i, ux=0., uy=(y-size)/64)
                    with self.assertRaisesRegex(catory.SolveFailed, "range"):
                        model.solve(direct=direct)

    def test_normalization_threshold_is_independent_of_first_vertex(self):
        from itertools import permutations
        # The largest edge component is 2 even when both edges from the
        # first vertex have unit vertical projection.
        for projection in (2.**-1022, 2.**-1021):
            points = [(0., 0.), (projection, 1.), (0.125, -1.)]
            for cell in permutations(range(3)):
                mesh = catory.Mesh(points, [cell])
                for direct in (False, True):
                    with self.subTest(projection=projection, cell=cell, direct=direct):
                        model = catory.PlaneModel(mesh, 2.**80, 0.25, 1.,
                                                  at2=(2.**67, 1., 0.5))
                        for i, (_, y) in enumerate(points):
                            model.fix(i, ux=0., uy=y/64)
                        if projection == 2.**-1022:
                            with self.assertRaisesRegex(catory.SolveFailed, "range"):
                                model.solve(direct=direct)
                        else:
                            result = model.solve(direct=direct)
                            stress = (2.**80 / 64) / (1 - 0.25**2)
                            expected = -0.5 * projection * stress * result.mean_g[0]
                            self.assertAlmostEqual(result.reaction[2][1] / expected, 1., delta=1e-10)

    def test_auxetic_force_allowance_avoids_intermediate_overflow(self):
        from itertools import permutations
        nu = -0.999998
        for cell in permutations(range(3)):
            mesh = catory.Mesh([(0., 0.), (1., 0.), (0., 1.)], [cell])
            for direct in (False, True):
                for axis in (0, 1):
                    with self.subTest(cell=cell, direct=direct, axis=axis):
                        model = catory.PlaneModel(mesh, 1e300, nu, 1., at2=(1., 1., 0.5),
                                                  at2_cracks=(0, 1, 2))
                        for i, (x, y) in enumerate(mesh.points):
                            model.fix(i, ux=0.1*x if axis == 0 else 0.,
                                      uy=0.1*y if axis == 1 else 0.)
                        result = model.solve(direct=direct)
                        force = 0.025e300 / ((1 - nu) * (1 + nu))
                        self.assertAlmostEqual(result.reaction[axis+1][axis] / force, 1., delta=1e-9)
                        self.assertAlmostEqual(result.elastic_energy_J / (0.05*force), 1., delta=1e-9)

    def test_auxetic_biaxial_at2_condition_limit(self):
        from itertools import permutations
        for nu in (math.nextafter(-1., 0.), -0.9999999999, -0.999998):
            for cell in permutations(range(3)):
                mesh = catory.Mesh([(0., 0.), (1., 0.), (0., 1.)], [cell])
                for direct in (False, True):
                    with self.subTest(nu=nu, cell=cell, direct=direct):
                        model = catory.PlaneModel(mesh, 1., nu, 1., at2=(1., 1., 0.5),
                                                  at2_cracks=(0, 1, 2))
                        for i, (x, y) in enumerate(mesh.points):
                            model.fix(i, ux=0.3*x, uy=0.3*y)
                        if nu < -0.999998:
                            with self.assertRaisesRegex(catory.SolveFailed, "condition"):
                                model.solve(direct=direct)
                            continue
                        result = model.solve(direct=direct)
                        stress = 0.15 / (1 - nu)
                        for value in result.stress[0][:2]:
                            self.assertAlmostEqual(value / stress, 1., delta=1e-9)
                        self.assertAlmostEqual(result.reaction[1][0] / (0.5*stress), 1., delta=1e-9)
                        self.assertAlmostEqual(result.elastic_energy_J / (0.15*stress), 1., delta=1e-9)

    def test_subnormal_strain_retains_normal_stress_and_reaction(self):
        from itertools import permutations
        size, tiny = 2.**100, 2.**-976
        points = [(0., 0.), (size, 0.), (0., size)]
        # Each tiny strain is 2^-1076. Applying E before conversion to
        # binary64 leaves a normal stress and a measurable reaction.
        for cell in permutations(range(3)):
            mesh = catory.Mesh(points, [cell])
            for direct in (False, True):
                for node, axis, u1, u2, expected in (
                    (1, 0, (tiny, 0.), (0., 1.), 2.**-778),
                    (2, 1, (1., 0.), (0., tiny), 2.**-778),
                    (1, 1, (0., tiny), (0., 1.), 2.**-779),
                ):
                    with self.subTest(cell=cell, direct=direct, node=node, axis=axis):
                        model = catory.PlaneModel(mesh, 2.**200, 0., 1., at2=(1., 1., 0.5),
                                                  at2_cracks=(0, 1, 2))
                        model.fix(0, ux=0., uy=0.)
                        model.fix(1, ux=u1[0], uy=u1[1])
                        model.fix(2, ux=u2[0], uy=u2[1])
                        result = model.solve(direct=direct)
                        self.assertEqual(result.reaction[node][axis], expected)

    def test_thin_cracked_triangle_energy_uses_compensated_area(self):
        from fractions import Fraction
        from itertools import permutations
        points = [(0., 0.), (0.3, 0.1500000003), (1., 0.5)]
        # For d = 1 and Gc = ell = thickness = 1 the fracture
        # energy is half the area, including for nearly collinear nodes.
        expected = float(abs(Fraction(points[1][0])/2 - Fraction(points[1][1]))/4)
        for cell in permutations(range(3)):
            mesh = catory.Mesh(points, [cell])
            for direct in (False, True):
                with self.subTest(cell=cell, direct=direct):
                    model = catory.PlaneModel(mesh, 1., 0.25, 1., at2=(1., 1., 0.5),
                                              at2_cracks=(0, 1, 2))
                    for i in range(3):
                        model.fix(i, ux=0., uy=0.)
                    result = model.solve(direct=direct)
                    self.assertAlmostEqual(result.fracture_energy_J / expected, 1., delta=1e-12)

    def test_physical_gradient_near_underflow(self):
        from itertools import permutations
        m = sys.float_info.min
        for projection, top, bottom, accepted in (
            (18*m, 9., -1., False),
            (math.nextafter(22*m, 0.), 11., -7., False),
            (22.01*m, 11., -7., True),
        ):
            points = [(0., 0.), (projection, top), (2., bottom)]
            for cell in permutations(range(3)):
                mesh = catory.Mesh(points, [cell])
                for direct in (False, True):
                    with self.subTest(projection=projection, cell=cell, direct=direct):
                        model = catory.PlaneModel(mesh, 2.**80, 0.25, 1.,
                                                  at2=(2.**90, 1., 0.5))
                        for i, (_, y) in enumerate(points):
                            model.fix(i, ux=0., uy=y/64)
                        if accepted:
                            result = model.solve(direct=direct)
                            stress = (2.**80 / 64) / (1 - 0.25**2)
                            expected = -0.5 * projection * stress * result.mean_g[0]
                            self.assertAlmostEqual(result.reaction[2][1] / expected, 1., delta=1e-10)
                        else:
                            with self.assertRaisesRegex(catory.SolveFailed, "range"):
                                model.solve(direct=direct)

    def test_force_driven_triangle_oracle(self):
        mesh = catory.Mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
                           [(0, 1, 2)])
        for direct in (False, True):
            with self.subTest(direct=direct):
                model = catory.PlaneModel(
                    mesh, 1000.0, 0.0, 0.1, at2=(1.0, 0.1, 0.001))
                model.fix(0, ux=0.0, uy=0.0)
                model.fix(1, uy=0.0)
                model.fix(2, ux=0.0, uy=0.0)
                model.force(1, fx=0.05)
                result = model.solve(direct=direct)
                record = result.fraction_history[0]
                self.assertEqual(record.fraction, 1.0)
                strain = result.displacement[1][0]
                drive = 0.999 * 1000.0 * strain * strain
                damage = drive / (drive + 10.0)
                degradation = 0.001 + 0.999 * (1.0 - damage) ** 2
                for node in record.nodes:
                    self.close(node.damage, damage, damage, 1e-6)
                self.close(record.nodes[0].rx_N, -0.05, 0.05, 1e-6)
                self.close(record.nodes[1].ux_m, strain, strain, 1e-8)
                self.close(50.0 * degradation * strain, 0.05, 0.05, 1e-6)
                self.close(record.elements[0].mean_g, degradation,
                           degradation, 1e-6)
                h = 0.5 * 1000.0 * strain * strain
                elastic = 0.05 * degradation * h
                fracture = 0.05 * 0.5 * damage * damage / 0.1
                self.close(record.elastic_energy_J, elastic, elastic, 1e-6)
                self.close(record.fracture_energy_J, fracture, fracture, 1e-6)
                for sxx, syy, sxy in result.stress:
                    self.close(sxx, 1000.0 * degradation * strain,
                               abs(1000.0 * degradation * strain), 1e-6)
                    self.close(syy, 0.0, abs(1000.0 * degradation * strain),
                               1e-6)
                    self.close(sxy, 0.0, abs(1000.0 * degradation * strain),
                               1e-6)


class ModelValidation(Close):
    def test_at2_validation_conflicts_and_atomic_setters(self):
        mesh = catory.rectangle(1.0, 1.0, 1, 1)
        model = catory.PlaneModel(mesh, E, NU, THICKNESS)
        self.assertIsNone(model.at2)
        self.assertEqual(model.at2_cracks, ())
        linear_text = model.to_text()
        with self.assertRaises(catory.ModelError):
            model.at2_crack(0)
        self.assertEqual(model.to_text(), linear_text)
        model.at2 = AT2
        self.assertEqual(model.at2, AT2)
        self.assertIn("at2 1e-05 0.1 0.0001", model.to_text().splitlines())
        for bad in (
                (), (1e-5, 0.1), (1e-5, 0.1, 1e-4, 1.0), "at2", {1, 2, 3},
                (0.0, 0.1, 1e-4), (-1e-5, 0.1, 1e-4),
                (1e-5, 0.0, 1e-4), (1e-5, -0.1, 1e-4),
                (1e-5, 0.1, 0.0), (1e-5, 0.1, 1.0), (1e-5, 0.1, 2.0),
                (math.nan, 0.1, 1e-4), (math.inf, 0.1, 1e-4),
                (1e-5, math.nan, 1e-4), (1e-5, 0.1, math.inf),
                (True, 0.1, 1e-4)):
            with self.subTest(bad=bad), self.assertRaises(catory.ModelError):
                catory.PlaneModel(mesh, E, NU, THICKNESS, at2=bad)
            before = model.to_text()
            with self.subTest(setter_bad=bad), self.assertRaises(
                    catory.ModelError):
                model.at2 = bad
            self.assertEqual(model.to_text(), before)
            self.assertEqual(model.at2, AT2)

        for bad in (-1, 4, True, b"xmin", "missing", [], {0, 1}, (0, 4),
                    ("xmin", "missing")):
            before = model.to_text()
            with self.subTest(crack_bad=bad), self.assertRaises(
                    catory.ModelError):
                model.at2_crack(bad)
            self.assertEqual(model.to_text(), before)
            self.assertEqual(model.at2_cracks, ())
        self.assertEqual(model.at2_crack("xmin"), None)
        self.assertEqual(model.at2_cracks, (0, 2))
        self.assertEqual(
            [line for line in model.to_text().splitlines()
             if line.startswith("at2_crack ")],
            ["at2_crack 1", "at2_crack 3"])
        with self.assertRaises(catory.ModelError):
            model.at2 = None
        self.assertEqual(model.at2, AT2)
        model.at2_cracks = None
        self.assertEqual(model.at2_cracks, ())
        model.at2 = None
        self.assertIsNone(model.at2)
        self.assertNotIn("at2 ", model.to_text())

        # Constructor incompatibilities in both directions.
        conflicts = (
            dict(mazars=(1e-4, 0.5, 2000.0, 1.34, 2537.0)),
            dict(plastic=(100.0, 1000.0)),
            dict(plastic=(100.0, 1000.0),
                 plastic_elements={0: (50.0, 0.0)}),
            dict(hyperelastic=True),
            dict(frictions={0: (0.0, 0.1)}),
        )
        for options in conflicts:
            with self.subTest(options=options), self.assertRaises(
                    catory.ModelError) as caught:
                catory.PlaneModel(mesh, E, NU, THICKNESS,
                                  at2=AT2, **options)
            self.assertIn("at2", str(caught.exception))
        with self.assertRaises(catory.ModelError):
            catory.PlaneModel(mesh, E, NU, THICKNESS, at2_cracks=(0,))
        empty = catory.PlaneModel(mesh, E, NU, THICKNESS, at2=AT2,
                                  frictions={})
        self.assertEqual(empty.frictions, {})
        self.assertIn("at2 ", empty.to_text())

        active = catory.PlaneModel(mesh, E, NU, THICKNESS, at2=AT2)
        thermal_result = result_module.ThermalResult(
            mesh=mesh, temperature=[0.0] * len(mesh.points),
            reaction=[0.0] * len(mesh.points), flux=[],
            temperature_unit="K", iterations=0, residual=0.0,
            energy={}, method="cg", factor_bytes=0)
        calls = [
            lambda: setattr(active, "mazars",
                            (1e-4, 0.5, 2000.0, 1.34, 2537.0)),
            lambda: setattr(active, "plastic", (100.0, 1000.0)),
            lambda: setattr(active, "hyperelastic", True),
            lambda: active.plastic_element(0, (100.0, 1000.0)),
            lambda: active.assign_plastic(mesh.cell_group([0]),
                                          (100.0, 1000.0)),
            lambda: active.friction(0, gap_m=0.0, mu=0.1),
            lambda: active.thermal_expansion(thermal_result, alpha=1e-5,
                                             reference=0.0),
        ]
        for call in calls:
            before = active.to_text()
            with self.subTest(call=call), self.assertRaises(
                    catory.ModelError):
                call()
            self.assertEqual(active.to_text(), before)
            self.assertEqual(active.at2, AT2)

        hyper = catory.PlaneModel(mesh, E, NU, THICKNESS, hyperelastic=True)
        plastic = catory.PlaneModel(mesh, E, NU, THICKNESS,
                                    plastic=(100.0, 1000.0))
        mazars = catory.PlaneModel(
            mesh, E, NU, THICKNESS,
            mazars=(1e-4, 0.5, 2000.0, 1.34, 2537.0))
        friction = catory.PlaneModel(mesh, E, NU, THICKNESS)
        friction.fix("xmin", ux=0.0)
        friction.fix(0, uy=0.0)
        friction.friction(3, gap_m=0.0, mu=0.1)
        expanded = catory.PlaneModel(mesh, E, NU, THICKNESS)
        expanded.thermal_expansion(thermal_result, alpha=1e-5, reference=0.0)
        for target in (hyper, plastic, mazars, friction, expanded):
            before = target.to_text()
            with self.subTest(target=target), self.assertRaises(
                    catory.ModelError):
                target.at2 = AT2
            self.assertEqual(target.to_text(), before)
            self.assertIsNone(target.at2)


class VtuAndExample(Close):
    def test_vtu_exports_nodal_damage_and_element_mean_g(self):
        model, mesh = make_strip(fractions=(0.5, 1.0))
        result = model.solve(direct=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "strip.vtu"
            result.write_vtu(path)
            piece, arrays = read_vtu(path)
        self.assertEqual(int(piece.get("NumberOfPoints")), len(mesh.points))
        self.assertEqual(int(piece.get("NumberOfCells")), len(mesh.cells))
        self.assertEqual(arrays["damage"][0], "PointData")
        self.assertEqual(arrays["damage"][1], 1)
        self.assertEqual(arrays["damage"][2], result.damage)
        self.assertEqual(arrays["mean_g"][0], "CellData")
        self.assertEqual(arrays["mean_g"][1], 1)
        self.assertEqual(arrays["mean_g"][2], result.mean_g)
        self.assertNotIn("kappa", arrays)
        self.assertEqual(arrays["displacement_m"][0], "PointData")
        self.assertEqual(arrays["displacement_m"][1], 3)
        self.assertEqual(arrays["reaction_N"][0], "PointData")
        self.assertEqual(arrays["stress_Pa"][0], "CellData")
        self.assertEqual(arrays["stress_Pa"][1], 6)
        self.assertEqual(arrays["von_mises_Pa"][0], "CellData")

        linear = catory.PlaneModel(mesh, E, NU, THICKNESS)
        linear.fix("xmin", ux=0.0)
        linear.fix(0, uy=0.0)
        linear.fix("xmax", ux=PEAK)
        linear_result = linear.solve()
        self.assertEqual(linear_result.damage, [])
        self.assertEqual(linear_result.mean_g, [])
        self.assertEqual(linear_result.kappa, [])
        self.assertEqual(linear_result.at2_elements, ())
        self.assertIsNone(linear_result.total_energy_J)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "linear.vtu"
            linear_result.write_vtu(path)
            _, linear_arrays = read_vtu(path)
        for name in ("damage", "kappa", "mean_g"):
            self.assertNotIn(name, linear_arrays)

    def run_example(self, folder, *arguments):
        script = PACKAGE / "examples" / "at2_strip.py"
        env = dict(os.environ, PYTHONPATH=str(PACKAGE))
        done = subprocess.run(
            [sys.executable, str(script), *map(str, arguments)],
            cwd=folder, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done

    def test_json_history_and_final_vtu(self):
        with tempfile.TemporaryDirectory() as folder_name:
            folder = Path(folder_name)
            json_path = folder / "curve.json"
            vtu_path = folder / "final.vtu"
            done = self.run_example(folder, json_path, vtu_path)
            history = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(history), 5)
            self.assertEqual([row["fraction"] for row in history],
                             list(FRACTIONS))
            self.assertEqual([row["step"] for row in history],
                             [1, 2, 3, 4, 5])
            oracle = strip_oracle()
            for row, ref in zip(history, oracle):
                self.assertEqual(len(row["nodes"]), 9)
                self.assertEqual(len(row["elements"]), 8)
                self.assertGreaterEqual(row["alternations"], 1)
                self.assertLessEqual(row["alternations"], 500)
                self.assertGreaterEqual(row["linear_iterations"], 0)
                self.assertGreaterEqual(row["sweeps"], 1)
                self.assertLessEqual(row["sweeps"], 100000)
                self.assertGreaterEqual(row["mechanical_residual"], 0.0)
                self.assertLessEqual(row["mechanical_residual"], 1e-9)
                self.assertGreaterEqual(row["damage_residual"], 0.0)
                self.assertLessEqual(row["damage_residual"], 1e-9)
                self.close(row["elastic_energy_J"], ref["elastic_J"],
                           ref["total_J"], 1e-6)
                self.close(row["fracture_energy_J"], ref["fracture_J"],
                           ref["total_J"], 1e-6)
                self.close(row["total_energy_J"], ref["total_J"],
                           ref["total_J"], 1e-6)
                for node in row["nodes"]:
                    self.close(node["damage"], ref["damage"], 1.0, 1e-6)
                for element in row["elements"]:
                    self.close(element["mean_g"], ref["mean_g"], 1.0, 1e-6)
            piece, arrays = read_vtu(vtu_path)
            self.assertEqual(int(piece.get("NumberOfPoints")), 9)
            self.assertEqual(int(piece.get("NumberOfCells")), 8)
            self.assertEqual(arrays["damage"][0], "PointData")
            self.assertEqual(arrays["mean_g"][0], "CellData")
            self.assertEqual(
                arrays["damage"][2],
                [node["damage"] for node in history[-1]["nodes"]])
            self.assertEqual(
                arrays["mean_g"][2],
                [element["mean_g"] for element in history[-1]["elements"]])
            self.assertIn("final sxx_Pa", done.stdout)

    def test_single_argument_conventions(self):
        with tempfile.TemporaryDirectory() as folder_name:
            folder = Path(folder_name)
            self.run_example(folder, "final.vtu")
            self.assertTrue((folder / "at2_strip.json").exists())
            self.assertTrue((folder / "final.vtu").exists())
            self.assertEqual(
                len(json.loads((folder / "at2_strip.json").read_text(
                    encoding="utf-8"))), 5)
        with tempfile.TemporaryDirectory() as folder_name:
            folder = Path(folder_name)
            self.run_example(folder, "curve.json")
            self.assertTrue((folder / "curve.json").exists())
            self.assertTrue((folder / "curve.vtu").exists())


class DiagnosticsValidation(Close):
    FRACTIONS = (0.5, 1.0, 0.35, 0.0, 0.8)

    def setUp(self):
        self.mesh = catory.rectangle(1.0, 0.2, 2, 2)
        self.model = catory.PlaneModel(
            self.mesh, E, NU, THICKNESS, at2=AT2,
            fractions=self.FRACTIONS)
        self.model.fix("xmin", ux=0.0)
        self.model.fix(0, uy=0.0)
        self.model.fix("xmax", ux=PEAK)
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.reply = self.capture(self.model)
        self.fake = self.folder / "fake-plane"
        self.fake.write_text(
            '#!/bin/sh\ncat "$(dirname "$0")/reply"\n'
            'cat "$(dirname "$0")/diag" >&2\n')
        self.fake.chmod(self.fake.stat().st_mode | stat.S_IXUSR)
        (self.folder / "diag").write_text("", encoding="utf-8")
        (self.folder / "reply").write_text(self.reply, encoding="utf-8")

    def capture(self, model):
        model_path = self.folder / "model.txt"
        model_path.write_text(model.to_text(), encoding="utf-8")
        out_path = self.folder / "real.out"
        err_path = self.folder / "real.err"
        executable = catory_engine.find_binary("plane")
        with out_path.open("wb") as out, err_path.open("wb") as err:
            done = subprocess.run(
                [str(executable), str(model_path)], stdout=out, stderr=err,
                timeout=120)
        self.assertEqual(done.returncode, 0, err_path.read_text())
        return out_path.read_text(encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def solve_reply(self, text):
        (self.folder / "reply").write_text(text, encoding="utf-8")
        return self.model.solve(binary=self.fake)

    def line(self, prefix):
        return next(line for line in self.reply.splitlines()
                    if line.startswith(prefix))

    def mutate(self, prefix, changes, text=None):
        source = self.reply if text is None else text
        lines = source.splitlines()
        index = next(i for i, line in enumerate(lines)
                     if line.startswith(prefix))
        fields = lines[index].split()
        for position, value in changes.items():
            fields[position] = value
        lines[index] = " ".join(fields)
        return "\n".join(lines) + "\n"

    def replace_once(self, old, new):
        self.assertIn(old, self.reply)
        text = self.reply.replace(old, new, 1)
        self.assertNotEqual(text, self.reply)
        return text

    def test_valid_parse_and_truncated_reads(self):
        result = self.solve_reply(self.reply)
        self.assertEqual(len(result.fraction_history), len(self.FRACTIONS))
        self.assertEqual(result.damage,
                         [node.damage for node in
                          result.fraction_history[-1].nodes])
        self.assertEqual(result.mean_g,
                         [element.mean_g for element in
                          result.fraction_history[-1].elements])
        for length in (0, 1, 10, len(self.reply) // 2,
                       len(self.reply) - 1):
            with self.subTest(length=length), self.assertRaises(
                    catory.OutputError):
                self.solve_reply(self.reply[:length])

    def test_missing_extra_reordered_and_malformed_lines(self):
        lines = self.reply.splitlines()
        marker = next(i for i, line in enumerate(lines)
                      if line.startswith("# catory plane:"))
        step1 = self.line("at2_step 1 ")
        node1 = self.line("at2_node 1 1 ")
        node2 = self.line("at2_node 1 2 ")
        element1 = self.line("at2_element 1 1 ")
        element2 = self.line("at2_element 1 2 ")
        last_node = self.line("at2_node 5 9 ")
        bad = {
            "empty": "",
            "no trailing newline": self.reply.rstrip("\n"),
            "missing header": "\n".join(lines[3:]) + "\n",
            "malformed header": self.reply.replace(
                "# at2_element step element mean_g",
                "# at2_element step element g", 1),
            "missing plane header": self.reply.replace(
                "# catory plane:", "# plane:", 1),
            "repeated plane header": self.reply + "# catory plane:\n",
            "blank in at2": "\n".join(
                lines[:marker] + [""] + lines[marker:]) + "\n",
            "blank at end": self.reply + "\n",
            "garbage in at2": "\n".join(
                lines[:marker] + ["at2_chatter 1"] + lines[marker:]) + "\n",
            "garbage after state": self.reply + "chatter\n",
            "missing step1": self.reply.replace(step1 + "\n", "", 1),
            "extra step1": self.reply.replace(
                step1 + "\n", step1 + "\n" + step1 + "\n", 1),
            "missing node line": self.reply.replace(node1 + "\n", "", 1),
            "extra node line": self.reply.replace(
                node1 + "\n", node1 + "\n" + node1 + "\n", 1),
            "reordered nodes": self.reply.replace(
                node1 + "\n" + node2, node2 + "\n" + node1, 1),
            "reordered elements": self.reply.replace(
                element1 + "\n" + element2,
                element2 + "\n" + element1, 1),
            "wrong fraction": self.mutate("at2_step 1 ", {2: "0.25"}),
            "wrong step id": self.replace_once("at2_step 1 ", "at2_step 2 "),
            "leading zero step": self.replace_once(
                "at2_step 1 ", "at2_step 01 "),
            "wrong node id": self.mutate("at2_node 1 1 ", {2: "3"}),
            "leading zero node": self.mutate("at2_node 1 1 ", {2: "01"}),
            "wrong node step": self.mutate("at2_node 1 1 ", {1: "2"}),
            "wrong element id": self.mutate("at2_element 1 1 ", {2: "2"}),
            "leading zero element": self.mutate(
                "at2_element 1 1 ", {2: "01"}),
            "wrong element step": self.mutate(
                "at2_element 1 1 ", {1: "2"}),
            "malformed step": self.mutate("at2_step 1 ", {0: "at2_steps"}),
            "malformed node": self.mutate("at2_node 1 1 ", {0: "at2_nodes"}),
            "malformed element": self.mutate(
                "at2_element 1 1 ", {0: "at2_elements"}),
            "truncated node fields": self.mutate(
                "at2_node 1 1 ", {7: ""}),
            "truncated element fields": self.mutate(
                "at2_element 1 1 ", {3: ""}),
            "missing last node": self.reply.replace(last_node + "\n", "", 1),
            "truncated mid node": self.reply[:self.reply.index(last_node)
                                               + len(last_node) // 2] + "\n",
            "nan damage": self.mutate("at2_node 1 1 ", {3: "nan"}),
            "inf damage": self.mutate("at2_node 1 1 ", {3: "inf"}),
            "underflow damage": self.mutate("at2_node 1 1 ", {3: "1e-999"}),
            "separator damage": self.mutate("at2_node 1 1 ", {3: "0.1_8"}),
            "nan energy": self.mutate("at2_step 1 ", {8: "nan"}),
            "leading zero alternations": self.mutate(
                "at2_step 1 ", {3: "02"}),
        }
        for name, text in bad.items():
            self.assertNotEqual(text, self.reply, name)
            with self.subTest(name=name), self.assertRaises(
                    catory.OutputError):
                self.solve_reply(text)

    def test_rejects_bad_intermediate_reactions_damage_and_counters(self):
        peak = float(self.line("at2_node 2 1 ").split()[3])
        for prefix, changes in (
            ("at2_node 4 1 ", {6: "1e20"}),
            ("at2_node 2 2 ", {7: "1e-4"}),
            ("at2_node 3 1 ", {3: repr(peak - 1e-14)}),
            ("at2_step 1 ", {4: "9" * 4500}),
            ("at2_step 1 ", {4: str(2**64)}),
        ):
            with self.subTest(prefix=prefix), self.assertRaises(catory.OutputError):
                self.solve_reply(self.mutate(prefix, changes))

    def test_inconsistent_history_kinematics_energies_and_final_state(self):
        step1 = self.line("at2_step 1 ")
        elastic, fracture = step1.split()[8], step1.split()[9]
        bad = {
            "damage above one": self.mutate("at2_node 1 1 ", {3: "1.1"}),
            "damage below zero": self.mutate("at2_node 1 1 ", {3: "-0.1"}),
            "decreasing damage": self.mutate("at2_node 2 1 ", {3: "0.0"}),
            "mean_g mismatch": self.mutate("at2_element 1 1 ", {3: "0.5"}),
            "mean_g zero": self.mutate("at2_element 1 1 ", {3: "0.0"}),
            "mean_g above one": self.mutate("at2_element 1 1 ", {3: "1.1"}),
            "negative mechanical residual": self.mutate(
                "at2_step 1 ", {6: "-1e-12"}),
            "mechanical residual too large": self.mutate(
                "at2_step 1 ", {6: "1e-8"}),
            "negative damage residual": self.mutate(
                "at2_step 1 ", {7: "-1e-12"}),
            "damage residual too large": self.mutate(
                "at2_step 1 ", {7: "1e-8"}),
            "zero alternations": self.mutate("at2_step 1 ", {3: "0"}),
            "too many alternations": self.mutate("at2_step 1 ", {3: "501"}),
            "zero sweeps": self.mutate("at2_step 1 ", {5: "0"}),
            "too many sweeps": self.mutate("at2_step 1 ", {5: "100001"}),
            "negative elastic energy": self.mutate(
                "at2_step 1 ", {8: "-1e-7"}),
            "negative fracture energy": self.mutate(
                "at2_step 1 ", {9: "-1e-7"}),
            "negative total energy": self.mutate(
                "at2_step 1 ", {10: "-1e-7"}),
            "total energy mismatch": self.mutate(
                "at2_step 1 ", {10: "1.0"}),
            "elastic oracle mismatch": self.mutate(
                "at2_step 1 ",
                {8: repr(float(elastic) * 1.0001),
                 10: repr(float(elastic) * 1.0001 + float(fracture))}),
            "fracture oracle mismatch": self.mutate(
                "at2_step 1 ",
                {9: repr(float(fracture) * 1.0001),
                 10: repr(float(elastic) + float(fracture) * 1.0001)}),
            "fixed displacement wrong": self.mutate(
                "at2_node 1 3 ", {4: "0.00016"}),
            "fixed zero displacement wrong": self.mutate(
                "at2_node 1 1 ", {5: "1e-9"}),
            "unscaled prescribed displacement": self.mutate(
                "at2_node 1 3 ", {4: "0.0003"}),
            "final reminder": "",
        }
        bad.pop("final reminder")
        for name, text in bad.items():
            self.assertNotEqual(text, self.reply, name)
            with self.subTest(name=name), self.assertRaises(
                    catory.OutputError):
                self.solve_reply(text)

        # Final consistency against the ordinary plane stdout state.
        final_bad = {
            "final node displacement mismatch": self.mutate(
                "at2_node 5 2 ", {4: "0.0002"}),
            "final node reaction mismatch": self.mutate(
                "at2_node 5 1 ", {6: "0.1"}),
            "solver iterations mismatch": self.mutate("# solver ", {5: "999"}),
            "solver residual mismatch": self.mutate("# solver ", {7: "0.5"}),
            "equilibrium mismatch": self.mutate(
                "# equilibrium ", {3: "1.0"}),
            "stdout node displacement mismatch": None,
            "stdout stress mismatch": None,
            "stdout von Mises mismatch": None,
        }
        lines = self.reply.splitlines()
        node_index = next(i for i, line in enumerate(lines)
                          if line.startswith("node 2 "))
        fields = lines[node_index].split()
        fields[4] = repr(float(fields[4]) + 1e-5)
        lines[node_index] = " ".join(fields)
        final_bad["stdout node displacement mismatch"] = (
            "\n".join(lines) + "\n")
        lines = self.reply.splitlines()
        element_index = next(i for i, line in enumerate(lines)
                             if line.startswith("element 1 "))
        fields = lines[element_index].split()
        fields[2] = repr(float(fields[2]) + 0.1)
        lines[element_index] = " ".join(fields)
        final_bad["stdout stress mismatch"] = "\n".join(lines) + "\n"
        lines = self.reply.splitlines()
        index = next(i for i, line in enumerate(lines)
                     if line.startswith("element 1 "))
        fields = lines[index].split()
        fields[5] = repr(float(fields[5]) + 0.1)
        lines[index] = " ".join(fields)
        final_bad["stdout von Mises mismatch"] = "\n".join(lines) + "\n"
        for name, text in final_bad.items():
            self.assertNotEqual(text, self.reply, name)
            with self.subTest(name=name), self.assertRaises(
                    catory.OutputError):
                self.solve_reply(text)

    def test_crack_node_irreversibility(self):
        mesh = catory.rectangle(1.0, 0.2, 1, 1)
        model = catory.PlaneModel(
            mesh, E, NU, THICKNESS, at2=AT2, at2_cracks=(0,),
            fractions=(0.5, 1.0))
        model.fix("xmin", ux=0.0)
        model.fix(0, uy=0.0)
        model.fix("xmax", ux=PEAK)
        original_model = self.model
        self.model = model
        output = self.capture(model)
        self.assertEqual(len(self.solve_reply(output).fraction_history), 2)
        cracked = next(line for line in output.splitlines()
                       if line.startswith("at2_node 1 1 "))
        fields = cracked.split()
        fields[3] = "0.999"
        mutated = output.replace(cracked, " ".join(fields), 1)
        with self.assertRaises(catory.OutputError):
            self.solve_reply(mutated)
        self.model = original_model


if __name__ == "__main__":
    unittest.main()
