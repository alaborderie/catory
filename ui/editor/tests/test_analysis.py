"""Analyse modale 2D et flambement linéaire 2D de l'éditeur (lecture seule)."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree as ET

EDITOR = Path(__file__).resolve().parents[1]
ROOT = EDITOR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.editor import (  # noqa: E402
    BodyForce, Constraint, EdgePressure, EditorModel, ElasticMaterial,
    Groups, ModelError, NodalForce, Node, Triangle, run_buckling_analysis,
    run_modal_analysis,
)

EDITOR_RUN = EDITOR / "run.py"
LOCK_TARGET = "/tmp/catory-heavy.lock"


def make_grid(nx, ny, *, length=1.0, height=0.05, E=210e9, nu=0.0,
              thickness=0.01, constraints=(), forces=(), groups=None,
              pressures=(), body_forces=()):
    """Grille T3 conforme, identifiants de nœuds 1..n contigus et positifs."""
    def node_id(i, j):
        return j * (nx + 1) + i + 1

    nodes = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            nodes.append(Node(
                node_id(i, j), length * i / nx, height * j / ny))
    triangles = []
    identifier = 0
    for j in range(ny):
        for i in range(nx):
            a = node_id(i, j)
            b = node_id(i + 1, j)
            c = node_id(i, j + 1)
            d = node_id(i + 1, j + 1)
            identifier += 1
            triangles.append(Triangle(identifier, a, b, d))
            identifier += 1
            triangles.append(Triangle(identifier, a, d, c))
    return EditorModel(
        nodes, triangles, ElasticMaterial(E, nu), thickness,
        constraints=list(constraints), forces=list(forces), groups=groups,
        pressures=list(pressures), body_forces=list(body_forces))


def clamp_edge(model, predicate):
    constraints = []
    for node in model.nodes:
        if predicate(node.x_m, node.y_m):
            constraints.append(Constraint(node.id, "x", 0.0))
            constraints.append(Constraint(node.id, "y", 0.0))
    return constraints


def bar_model(nx=4, ny=1, **kwargs):
    model = make_grid(nx, ny, **kwargs)
    constraints = clamp_edge(model, lambda x, y: abs(x) <= 1e-12)
    return make_grid(nx, ny, constraints=constraints, **kwargs)


def tip_nodes(model, length=1.0):
    return sorted(node.id for node in model.nodes
                  if abs(node.x_m - length) <= 1e-12)


def column_model(nx=6, ny=1, forces=None, **kwargs):
    model = make_grid(nx, ny, **kwargs)
    constraints = clamp_edge(model, lambda x, y: abs(x) <= 1e-12)
    if forces is None:
        tip = sorted(node.id for node in model.nodes
                     if abs(node.x_m - 1.0) <= 1e-12)
        share = -500.0 / len(tip)
        forces = [NodalForce(node, "x", share) for node in tip]
    return make_grid(nx, ny, constraints=constraints, forces=forces, **kwargs)



class NonContiguousProxy:
    """Modèle duck-typé à identifiants non contigus, validation légère."""

    def __init__(self, base):
        mapping = {node.id: 100 + 7 * index
                   for index, node in enumerate(base.nodes)}
        self.nodes = [
            Node(mapping[node.id], node.x_m, node.y_m)
            for node in base.nodes
        ]
        self.triangles = [
            Triangle(triangle.id, mapping[triangle.n1],
                     mapping[triangle.n2], mapping[triangle.n3])
            for triangle in base.triangles
        ]
        self.constraints = [
            Constraint(mapping[item.node], item.axis, item.value_m)
            for item in base.constraints
        ]
        self.forces = [
            NodalForce(mapping[item.node], item.axis, item.value_N)
            for item in base.forces
        ]
        self.material = base.material
        self.thickness_m = base.thickness_m
        self.hypothesis = base.hypothesis
        self.material_assignments = []
        self.material_groups = ()
        self.thermal_load = None
        self.validate_called = False

    def validate(self):
        self.validate_called = True
        return self

    def resolved_forces(self):
        return list(self.forces)


class ModalAnalysisTests(unittest.TestCase):
    def test_bar_frequencies_and_read_only(self):
        model = bar_model(4, 1, height=0.05)
        before = model.to_json()
        consistent = run_modal_analysis(
            model, density_kg_m3=7850.0, n_modes=3)
        self.assertEqual(model.to_json(), before)
        self.assertEqual(len(consistent.modes), 3)
        self.assertEqual(consistent.n_nodes, len(model.nodes))
        self.assertEqual(consistent.n_elements, len(model.triangles))
        self.assertFalse(consistent.plane_strain)
        self.assertEqual(consistent.mass_formulation, "consistent")
        frequencies = [mode.frequency_hz for mode in consistent.modes]
        self.assertEqual(frequencies, sorted(frequencies))
        self.assertTrue(all(value > 0.0 and math.isfinite(value)
                            for value in frequencies))
        for position, mode in enumerate(consistent.modes, 1):
            self.assertEqual(mode.mode_index, position)
            self.assertLess(mode.relative_residual, 1e-10)
        expected_mass = 7850.0 * 1.0 * 0.05 * 0.01
        self.assertAlmostEqual(
            consistent.total_mass_kg, expected_mass, places=12)
        lumped = run_modal_analysis(
            model, density_kg_m3=7850.0, n_modes=3,
            mass_formulation="lumped")
        self.assertEqual(model.to_json(), before)
        self.assertEqual(lumped.mass_formulation, "lumped")
        self.assertEqual(len(lumped.modes), 3)
        for mode in lumped.modes:
            self.assertGreater(mode.frequency_hz, 0.0)
            self.assertLess(mode.relative_residual, 1e-10)
        # Les deux formulations restent proches pour une barre fine.
        self.assertLess(
            abs(lumped.modes[0].frequency_hz - frequencies[0]) / frequencies[0],
            0.2)

    def test_plane_strain_flag(self):
        model = bar_model(3, 1, height=0.05, nu=0.3)
        model.hypothesis = "plane_strain"
        result = run_modal_analysis(
            model, density_kg_m3=2700.0, n_modes=2)
        self.assertTrue(result.plane_strain)
        self.assertEqual(len(result.modes), 2)
        self.assertTrue(all(mode.frequency_hz > 0.0 for mode in result.modes))

    def test_non_contiguous_node_ids_use_id_to_index_table(self):
        base = bar_model(3, 1, height=0.05)
        proxy = NonContiguousProxy(base)
        before = [(node.id, node.x_m, node.y_m) for node in proxy.nodes]
        expected = run_modal_analysis(
            base, density_kg_m3=7850.0, n_modes=2)
        actual = run_modal_analysis(
            proxy, density_kg_m3=7850.0, n_modes=2)
        self.assertTrue(proxy.validate_called)
        self.assertEqual(
            [(node.id, node.x_m, node.y_m) for node in proxy.nodes], before)
        self.assertEqual(actual.n_nodes, expected.n_nodes)
        for first, second in zip(expected.modes, actual.modes):
            self.assertLess(
                abs(first.frequency_hz - second.frequency_hz)
                / first.frequency_hz, 1e-9)
            self.assertEqual(first.displacements, second.displacements)

    def test_refuses_axisymmetric_heterogeneous_and_prescribed(self):
        model = bar_model(2, 1, height=0.05)
        model.hypothesis = "axisymmetric"
        with self.assertRaises(ModelError) as caught:
            run_modal_analysis(model, density_kg_m3=7850.0)
        self.assertIn("axisym", str(caught.exception).lower())

        group_model = make_grid(
            2, 1, height=0.05,
            groups=Groups(cells={"all": tuple(range(1, 5))}))
        group_model.assign_material("all", 70e9, 0.33)
        with self.assertRaises(ModelError):
            run_modal_analysis(group_model, density_kg_m3=7850.0)

        groups_proxy_model = bar_model(2, 1, height=0.05)
        groups_proxy_model.material_groups = ("hetero",)
        with self.assertRaises(ModelError):
            run_modal_analysis(groups_proxy_model, density_kg_m3=7850.0)

        prescribed = make_grid(
            2, 1, height=0.05,
            constraints=[Constraint(1, "x", 0.0),
                         Constraint(1, "y", 0.0),
                         Constraint(2, "y", 1e-5)])
        with self.assertRaises(ModelError) as caught:
            run_modal_analysis(prescribed, density_kg_m3=7850.0)
        self.assertIn("homogènes", str(caught.exception))

    def test_rejects_invalid_numeric_inputs_without_formatting(self):
        model = bar_model(2, 1, height=0.05)
        bad_density = [True, False, float("nan"), float("inf"),
                       float("-inf"), 0.0, -1.0, 10 ** 5000]
        for value in bad_density:
            with self.subTest(density=type(value).__name__):
                with self.assertRaises(ModelError) as caught:
                    run_modal_analysis(model, density_kg_m3=value)
                text = str(caught.exception)
                self.assertIn("density_kg_m3", text)
                self.assertLess(len(text), 200)
        bad_modes = [True, 0, -2, float("nan"), float("inf"), 10 ** 5000]
        for value in bad_modes:
            with self.subTest(modes=type(value).__name__):
                with self.assertRaises(ModelError) as caught:
                    run_modal_analysis(
                        model, density_kg_m3=7850.0, n_modes=value)
                self.assertLess(len(str(caught.exception)), 200)
        with self.assertRaises(ModelError):
            run_modal_analysis(
                model, density_kg_m3=7850.0, mass_formulation="bad")
        with self.assertRaises(ModelError):
            run_modal_analysis(
                model, density_kg_m3=7850.0, mass_formulation=True)

    def test_refuses_more_than_240_free_dofs(self):
        model = bar_model(14, 8, height=0.5)
        with self.assertRaises(ModelError) as caught:
            run_modal_analysis(model, density_kg_m3=7850.0, n_modes=1)
        self.assertIn("240", str(caught.exception))


class BucklingAnalysisTests(unittest.TestCase):
    def test_column_critical_load_and_read_only(self):
        model = column_model(6, 1, height=0.05)
        before = model.to_json()
        result = run_buckling_analysis(model, n_modes=2)
        self.assertEqual(model.to_json(), before)
        self.assertIsNotNone(result)
        self.assertEqual(len(result.modes), 2)
        self.assertEqual(result.n_nodes, len(model.nodes))
        self.assertEqual(result.n_elements, len(model.triangles))
        factors = [mode.load_factor for mode in result.modes]
        self.assertEqual(factors, sorted(factors))
        self.assertTrue(all(value > 0.0 and math.isfinite(value)
                            for value in factors))
        for position, mode in enumerate(result.modes, 1):
            self.assertEqual(mode.mode_index, position)
            self.assertLess(mode.relative_residual, 1e-10)
            self.assertGreater(mode.max_displacement_m, 0.0)

    def test_load_scaling_invariance(self):
        base = column_model(5, 1, height=0.05)
        doubled = make_grid(
            5, 1, height=0.05,
            constraints=clamp_edge(base, lambda x, y: abs(x) <= 1e-12),
            forces=[NodalForce(item.node, item.axis, 2.0 * item.value_N)
                    for item in base.forces])
        first = run_buckling_analysis(base, n_modes=2)
        second = run_buckling_analysis(doubled, n_modes=2)
        for left, right in zip(first.modes, second.modes):
            relative = abs(2.0 * right.load_factor - left.load_factor)
            relative /= left.load_factor
            self.assertLess(relative, 1e-9)
        # Charge critique physique indépendante de l'échelle des charges.
        self.assertLess(
            abs(first.modes[0].load_factor * 1000.0
                - second.modes[0].load_factor * 2000.0)
            / (first.modes[0].load_factor * 1000.0), 1e-9)

    def test_pressure_and_nodal_forces_are_combined(self):
        height = 0.05
        thickness = 0.01
        total = 1000.0
        pressure = total / (thickness * height)
        groups = Groups(edges={"tip": ((5, 10),)})
        pressure_model = make_grid(
            4, 1, height=height, thickness=thickness, groups=groups,
            constraints=clamp_edge(
                make_grid(4, 1, height=height),
                lambda x, y: abs(x) <= 1e-12),
            forces=[NodalForce(5, "x", -100.0)],
            pressures=[EdgePressure("tip", "tip", pressure)])
        explicit = make_grid(
            4, 1, height=height, thickness=thickness,
            constraints=clamp_edge(
                make_grid(4, 1, height=height),
                lambda x, y: abs(x) <= 1e-12),
            forces=[NodalForce(5, "x", -100.0 - total / 2.0),
                    NodalForce(10, "x", -total / 2.0)])
        from_pressure = run_buckling_analysis(pressure_model, n_modes=1)
        from_explicit = run_buckling_analysis(explicit, n_modes=1)
        self.assertGreater(from_pressure.modes[0].load_factor, 0.0)
        self.assertLess(
            abs(from_pressure.modes[0].load_factor
                - from_explicit.modes[0].load_factor)
            / from_explicit.modes[0].load_factor, 1e-9)

    def test_body_forces_combined_with_nodal_forces(self):
        height = 0.05
        thickness = 0.01
        base = make_grid(4, 1, height=height, thickness=thickness)
        constraints = clamp_edge(base, lambda x, y: abs(x) <= 1e-12)
        combined = make_grid(
            4, 1, height=height, thickness=thickness,
            constraints=constraints,
            forces=[NodalForce(5, "x", -100.0), NodalForce(10, "x", -100.0)],
            body_forces=[BodyForce("volume", None, -5.0e5, 0.0)])
        resolved = combined.resolved_forces()
        self.assertTrue(any(item.value_N != 0.0 for item in resolved))
        explicit = make_grid(
            4, 1, height=height, thickness=thickness,
            constraints=constraints, forces=resolved)
        from_combined = run_buckling_analysis(combined, n_modes=1)
        from_explicit = run_buckling_analysis(explicit, n_modes=1)
        self.assertLess(
            abs(from_combined.modes[0].load_factor
                - from_explicit.modes[0].load_factor)
            / from_explicit.modes[0].load_factor, 1e-9)

    def test_refuses_thermal_missing_load_tension_and_limits(self):
        model = column_model(4, 1, height=0.05)
        model.set_thermal_load(1.0e-5, 300.0, 350.0)
        with self.assertRaises(ModelError) as caught:
            run_buckling_analysis(model, n_modes=1)
        self.assertIn("thermique", str(caught.exception))

        unloaded = make_grid(
            4, 1, height=0.05,
            constraints=clamp_edge(
                make_grid(4, 1, height=0.05),
                lambda x, y: abs(x) <= 1e-12))
        with self.assertRaises(ModelError):
            run_buckling_analysis(unloaded, n_modes=1)

        tension = make_grid(
            4, 1, height=0.05,
            constraints=clamp_edge(
                make_grid(4, 1, height=0.05),
                lambda x, y: abs(x) <= 1e-12),
            forces=[NodalForce(5, "x", 500.0),
                    NodalForce(10, "x", 500.0)])
        with self.assertRaises(ModelError):
            run_buckling_analysis(tension, n_modes=1)

        big = column_model(14, 8, height=0.5)
        with self.assertRaises(ModelError) as caught:
            run_buckling_analysis(big, n_modes=1)
        self.assertIn("240", str(caught.exception))

        with self.assertRaises(ModelError):
            run_buckling_analysis(model, n_modes=True)

        # Huge node/triangle IDs must raise ModelError, never ValueError.
        from dataclasses import replace
        for huge in (10**5000, -(10**5000)):
            bad_node = column_model(2, 1)
            bad_node.nodes[0] = replace(bad_node.nodes[0], id=huge)
            with self.assertRaises(ModelError):
                run_buckling_analysis(bad_node, n_modes=1)
            with self.assertRaises(ModelError):
                run_modal_analysis(bad_node, density_kg_m3=7850.0, n_modes=1)
            bad_tri = column_model(2, 1)
            bad_tri.triangles[0] = replace(bad_tri.triangles[0], id=huge)
            with self.assertRaises(ModelError):
                run_buckling_analysis(bad_tri, n_modes=1)


class AnalysisCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def save(self, model, name="model.json"):
        path = self.directory / name
        model.save(path)
        return path

    def run_cli(self, *arguments):
        return subprocess.run(
            [sys.executable, str(EDITOR_RUN), *map(str, arguments)],
            cwd=str(ROOT), capture_output=True, text=True)

    def test_modal_text_json_and_vtu(self):
        model = bar_model(4, 1, height=0.05)
        path = self.save(model)
        text_run = self.run_cli(
            "modal", path, "--density", "7850", "--modes", "2")
        self.assertEqual(text_run.returncode, 0, text_run.stderr)
        self.assertEqual(text_run.stderr, "")
        self.assertIn("Analyse modale 2D", text_run.stdout)
        self.assertIn("Hz", text_run.stdout)

        json_run = self.run_cli(
            "modal", path, "--density", "7850", "--modes", "2",
            "--mass", "lumped", "--json")
        self.assertEqual(json_run.returncode, 0, json_run.stderr)
        self.assertNotIn("NaN", json_run.stdout)
        payload = json.loads(
            json_run.stdout,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(token)))
        self.assertEqual(payload["mass_formulation"], "lumped")
        self.assertEqual(len(payload["modes"]), 2)
        self.assertTrue(all(mode["frequency_hz"] > 0.0
                            for mode in payload["modes"]))

        vtu = self.directory / "modes.vtu"
        vtu_run = self.run_cli(
            "modal", path, "--density", "7850", "--modes", "2",
            "--json", "--vtu", vtu)
        self.assertEqual(vtu_run.returncode, 0, vtu_run.stderr)
        json.loads(vtu_run.stdout)
        root = ET.parse(vtu).getroot()
        self.assertEqual(root.tag, "VTKFile")
        names = {element.get("Name")
                 for element in root.iter("DataArray")}
        self.assertIn("mode_displacement_m", names)
        self.assertIn("frequency_hz", names)
        self.assertIn("points", names)

    def test_buckling_text_json_and_vtu(self):
        model = column_model(5, 1, height=0.05)
        path = self.save(model, "column.json")
        text_run = self.run_cli("buckling", path, "--modes", "1")
        self.assertEqual(text_run.returncode, 0, text_run.stderr)
        self.assertEqual(text_run.stderr, "")
        self.assertIn("flambement", text_run.stdout.lower())
        self.assertIn("facteur de charge critique", text_run.stdout)

        json_run = self.run_cli(
            "buckling", path, "--modes", "1", "--json")
        self.assertEqual(json_run.returncode, 0, json_run.stderr)
        payload = json.loads(
            json_run.stdout,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(token)))
        self.assertEqual(len(payload["modes"]), 1)
        self.assertGreater(payload["modes"][0]["load_factor"], 0.0)

        vtu = self.directory / "buckling.vtu"
        vtu_run = self.run_cli(
            "buckling", path, "--modes", "1", "--vtu", vtu)
        self.assertEqual(vtu_run.returncode, 0, vtu_run.stderr)
        root = ET.parse(vtu).getroot()
        self.assertEqual(root.tag, "VTKFile")
        names = {element.get("Name")
                 for element in root.iter("DataArray")}
        self.assertIn("mode_displacement_m", names)
        self.assertIn("load_factor", names)

    def test_vtu_refuses_model_collisions_and_heavy_lock(self):
        model = bar_model(3, 1, height=0.05)
        path = self.save(model)
        before = path.read_bytes()
        for target in (path, self.directory / "." / "model.json"):
            with self.subTest(target=str(target)):
                proc = self.run_cli(
                    "modal", path, "--density", "7850", "--modes", "1",
                    "--vtu", target)
                self.assertEqual(proc.returncode, 1)
                self.assertIn("collision", proc.stderr)
                self.assertEqual(path.read_bytes(), before)

        alias = self.directory / "hardlink.json"
        os.link(path, alias)
        proc = self.run_cli(
            "modal", path, "--density", "7850", "--modes", "1",
            "--vtu", alias)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("collision", proc.stderr)
        self.assertEqual(path.read_bytes(), before)

        proc = self.run_cli(
            "modal", path, "--density", "7850", "--modes", "1",
            "--vtu", LOCK_TARGET)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("collision", proc.stderr)
        self.assertEqual(path.read_bytes(), before)

    def test_vtu_refuses_target_and_parent_symlinks(self):
        model = bar_model(3, 1, height=0.05)
        path = self.save(model)
        victim = self.directory / "victim.txt"
        victim.write_bytes(b"intact")
        target_link = self.directory / "linked.vtu"
        target_link.symlink_to(victim)
        proc = self.run_cli(
            "modal", path, "--density", "7850", "--modes", "1",
            "--vtu", target_link)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("symbolique", proc.stderr)
        self.assertEqual(victim.read_bytes(), b"intact")
        self.assertTrue(target_link.is_symlink())

        real_directory = self.directory / "real"
        real_directory.mkdir()
        parent_link = self.directory / "parent"
        parent_link.symlink_to(real_directory, target_is_directory=True)
        output = parent_link / "out.vtu"
        proc = self.run_cli(
            "modal", path, "--density", "7850", "--modes", "1",
            "--vtu", output)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("symbolique", proc.stderr)
        self.assertFalse((real_directory / "out.vtu").exists())

    def test_clean_exit_one_on_analysis_error(self):
        model = bar_model(3, 1, height=0.05)
        path = self.save(model)
        proc = self.run_cli(
            "modal", path, "--density", "-1", "--modes", "1")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(proc.stdout, "")
        self.assertIn("erreur", proc.stderr)

        unloaded = make_grid(
            3, 1, height=0.05,
            constraints=clamp_edge(
                make_grid(3, 1, height=0.05),
                lambda x, y: abs(x) <= 1e-12))
        path_unloaded = self.save(unloaded, "unloaded.json")
        proc = self.run_cli("buckling", path_unloaded, "--modes", "1")
        self.assertEqual(proc.returncode, 1)
        self.assertTrue(proc.stderr.startswith("erreur :"))

        proc = self.run_cli(
            "modal", path, "--density", "1e5000", "--modes", "1")
        self.assertEqual(proc.returncode, 1)
        self.assertTrue(proc.stderr.startswith("erreur :"))


if __name__ == "__main__":
    unittest.main()
