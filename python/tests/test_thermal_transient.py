"""Only RealBinaryTransient needs the thermal executable."""

import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import catory  # noqa: E402
from catory.results import read_thermal_transient  # noqa: E402


def simplex(d=2):
    points = [tuple(int(i == j) for j in range(1, d + 1)) for i in range(d + 1)]
    mesh = catory.Mesh(points, [range(d + 1)], {"film": [range(1, d + 1)]})
    return catory.ThermalModel(mesh, 2, thickness=1 if d == 2 else None)


class TransientSerializationAndValidation(unittest.TestCase):
    def test_uniform_and_targeted(self):
        model = simplex()
        model.heat_capacity(12)
        model.heat_capacity(18, group=model.mesh.cell_group([0]))
        model.initial_temperature(20)
        model.transient(0.25, 4)
        lines = model.to_text().splitlines()
        for line in ("capacity 12.0", "capacity_element 1 18.0", "transient 0.25 4"):
            self.assertEqual(lines.count(line), 1)
        self.assertEqual([s for s in lines if s.startswith("initial_temperature ")],
                         [f"initial_temperature {i} 20.0" for i in range(1, 4)])
        model = simplex()
        model.initial_temperature("film", 30)
        model.initial_temperature(0, 20)
        model.initial_temperature([2, 1], 30)
        self.assertEqual([s for s in model.to_text().splitlines() if s.startswith("initial_")],
                         ["initial_temperature 1 20.0", "initial_temperature 2 30.0",
                          "initial_temperature 3 30.0"])

    def test_atomic_validation(self):
        mesh = catory.rectangle(1, 1, 1, 1)
        model = catory.ThermalModel(mesh, 2, thickness=1)
        model.heat_capacity(12)
        model.heat_capacity(18, mesh.cell_group([1]))
        model.initial_temperature(2, 20)
        model.transient(1, 100000)
        before = model.to_text()
        invalid = [(model.initial_temperature, ([0, 2], 30)),
                   (model.initial_temperature, ([0, 4], 20)),
                   (model.initial_temperature, (30,)),
                   (model.initial_temperature, (0, None)),
                   (model.heat_capacity, (15, mesh.cell_group([0, 1]))),
                   (model.heat_capacity, (15, simplex().mesh.cell_group([0]))),
                   (model.heat_capacity, (15, [0]))]
        for x in (True, "1", math.inf, math.nan, 1e-310, -1e-310):
            invalid.extend([(model.initial_temperature, (x,)),
                            (model.initial_temperature, (0, x))])
        for x in (True, "1", math.inf, math.nan, 1e-310, 0, -1):
            invalid.extend([(model.heat_capacity, (x,)), (model.transient, (x, 1))])
        for n in (False, True, 0, -1, 100001, 1.0, "4"):
            invalid.append((model.transient, (1, n)))
        for method, args in invalid:
            with self.subTest(method=method.__name__, args=args):
                with self.assertRaises(catory.ModelError):
                    method(*args)
                self.assertEqual(model.to_text(), before)


HEADER = "# transient scheme backward_euler dt 0.5 steps 2"
OUTPUT = f"""# catory thermal: dimension 2 nodes 3 elements 1 parts 1
# dofs total 3 free 3
{HEADER}
""" + "".join(f"""# step {i} time_s {i / 2}
# solver cg jacobi iterations 1 relative_residual 0
# energy source_W 12 boundary_flux_W 0 reaction_W 0 storage_W 12 imbalance_W 0
node 1 0 0 {20+i} 0
node 2 1 0 {20+i} 0
node 3 0 1 {20+i} 0
element 1 0 0
""" for i in (1, 2))


class TransientResultParsing(unittest.TestCase):
    def test_history(self):
        mesh = simplex().mesh
        result = read_thermal_transient(mesh, OUTPUT, "K", expected_steps=2, expected_dt=0.5,
                                        expected_convection_facets=0)
        self.assertIsInstance(result, catory.ThermalTransientResult)
        self.assertIs(result.mesh, mesh)
        self.assertEqual((result.scheme, result.dt_s, result.temperature_unit, result.method),
                         ("backward_euler", 0.5, "K", "cg"))
        self.assertIsInstance(result.steps, tuple)
        self.assertEqual(len(result.steps), 2)
        for i, step in enumerate(result.steps, 1):
            self.assertIsInstance(step, catory.ThermalStepResult)
            self.assertEqual((step.step, step.time_s), (i, i / 2))
            self.assertEqual(list(step.temperature), [20 + i] * 3)
            self.assertEqual((step.method, step.iterations, step.residual, step.factor_bytes),
                             ("cg", 1, 0, 0))
            self.assertEqual(step.energy, dict(source_W=12, boundary_flux_W=0, reaction_W=0,
                                               storage_W=12, imbalance_W=0))
            self.assertIsNone(step.convection)
        for name in ("temperature", "reaction", "flux", "energy", "convection"):
            self.assertEqual(getattr(result, name), getattr(result.steps[-1], name))

    def test_malformed_history(self):
        mesh = simplex().mesh
        for old, new in ((HEADER, ""), (HEADER, HEADER + "\n" + HEADER),
                         ("backward_euler", "forward_euler"), ("dt 0.5", "dt 0"),
                         ("steps 2", "steps 3"), ("step 2", "step 1"),
                         ("time_s 1.0", "time_s 1.1"), ("element 1 0 0\n", ""),
                         ("node 3", "node 2"), ("storage_W 12", "storage_W 11"),
                         ("storage_W 12 ", ""), ("imbalance_W 0", "imbalance_W 1")):
            with self.subTest(old=old, new=new), self.assertRaises(catory.OutputError):
                read_thermal_transient(mesh, OUTPUT.replace(old, new, 1), "K")
        for options in (dict(expected_steps=1), dict(expected_dt=1),
                        dict(expected_convection_facets=1)):
            with self.subTest(options=options), self.assertRaises(catory.OutputError):
                read_thermal_transient(mesh, OUTPUT, "K", **options)
        # Unexpected non-comment record before first step is rejected (R7).
        with self.assertRaises(catory.OutputError):
            read_thermal_transient(mesh, OUTPUT.replace(HEADER + "\n", HEADER + "\nnode 1 0 0 0 0\n", 1), "K")
        # Subnormal balanced totals do not raise OverflowError in _scaled_closure (R2).
        subnormal = OUTPUT.replace("source_W 12 boundary_flux_W 0 reaction_W 0 storage_W 12",
                                   "source_W 5e-309 boundary_flux_W 0 reaction_W 0 storage_W 5e-309")
        read_thermal_transient(mesh, subnormal, "K")


def modes(d):
    # The free block preserves the mean and zero-sum subspaces separately.
    v = Fraction(1, math.factorial(d))
    b = 2 * d * v
    m = 12 * v / ((d + 1) * (d + 2))
    dt = Fraction(1, 4)
    mean, swing = 30, 6
    for _ in range(4):
        old = mean
        mean = 15 + (old - 15) * (d + 1) * m / ((d + 1) * m + dt * 4 * v)
        swing *= m / (m + dt * (2 * v + b / (d * (d + 1))))
        reaction = d * (m * (mean - old) / dt + 2 * v * (20 - mean))
        storage = 12 * v * d * (mean - old) / ((d + 1) * dt)
        heat = b * (10 - mean)
        assert storage == reaction + heat
        yield [20, mean + swing, mean - swing] + [mean] * (d - 2), reaction, storage, heat


def check_frame(case, frame, result, step, groups):
    mesh = result.mesh
    root = ET.parse(frame).getroot()
    case.assertEqual(root.get("type"), "UnstructuredGrid")
    grid = root.find("UnstructuredGrid")
    case.assertEqual([child.tag for child in grid], ["FieldData", "Piece"])
    fields, piece = grid
    count = len(mesh.cells)
    case.assertEqual(int(piece.get("NumberOfPoints")), len(mesh.points))
    case.assertEqual(int(piece.get("NumberOfCells")), count)

    def check_array(parent, name, expected, kind="Float64", width=1):
        array = parent.find(f"DataArray[@Name='{name}']")
        case.assertIsNotNone(array, name)
        case.assertEqual(array.get("type"), kind, name)
        case.assertEqual(int(array.get("NumberOfComponents", "1")), width, name)
        case.assertEqual(list(map(float, array.text.split())), expected, name)
        return array

    expected = {"TimeValue": step.time_s}
    for key in ("source_W", "boundary_flux_W", "reaction_W", "storage_W", "imbalance_W"):
        expected["balance_" + key] = step.energy[key]
    if step.convection is not None:
        expected["convection_W"] = step.convection.heat_W
        expected["neumann_flux_W"] = step.convection.neumann_flux_W
    case.assertCountEqual([a.get("Name") for a in fields], expected.keys())
    for name, value in expected.items():
        array = check_array(fields, name, [value])
        case.assertEqual(array.get("NumberOfTuples"), "1")

    def xyz(rows):
        return [v for row in rows for v in tuple(row) + (0.,) * (3 - mesh.dim)]

    check_array(piece.find("Points"), "points", xyz(mesh.points), width=3)
    cells = piece.find("Cells")
    check_array(cells, "connectivity", [j for cell in mesh.cells for j in cell], "Int64")
    check_array(cells, "offsets", [i * (mesh.dim + 1) for i in range(1, count + 1)], "Int64")
    check_array(cells, "types", [5 if mesh.dim == 2 else 10] * count, "UInt8")
    nodes = piece.find("PointData")
    check_array(nodes, "temperature_" + result.temperature_unit, list(step.temperature))
    check_array(nodes, "reaction_W", list(step.reaction))
    data = piece.find("CellData")
    flux = check_array(data, "heat_flux_W_m2", xyz(step.flux), width=3)
    case.assertEqual([flux.get(f"ComponentName{i}") for i in range(3)], list("XYZ"))
    for name, group in groups.items():
        mask = [int(i in group.cells) for i in range(count)]
        check_array(data, "group_" + name, mask, "UInt8")

    steady = catory.ThermalResult(mesh, step.temperature, step.reaction, step.flux,
                                  result.temperature_unit, step.iterations, step.residual,
                                  step.energy, step.method, step.factor_bytes)
    reference = frame.parent.parent / "steady.vtu"
    steady.write_vtu(reference, cell_groups=groups)
    case.assertIsNone(ET.parse(reference).find(".//FieldData"))
    raw = frame.read_bytes()
    start = raw.index(b"<FieldData>")
    end = raw.index(b"</FieldData>") + len(b"</FieldData>")
    case.assertEqual(raw[:start] + raw[end:], reference.read_bytes())


def check_export(case, result):
    mesh = result.mesh
    groups = {"wall": mesh.cell_group([0])}
    if len(mesh.cells) > 1:
        groups["even"] = mesh.cell_group(range(0, len(mesh.cells), 2))
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp) / "history"
        index = result.write_pvd(directory, cell_groups=groups)
        case.assertEqual(index, directory / "series.pvd")
        moved = directory.rename(Path(temp) / "moved history")
        root = ET.parse(moved / index.name).getroot()
        case.assertEqual(root.get("type"), "Collection")
        rows = root.findall("./Collection/DataSet")
        case.assertEqual(len(rows), len(result.steps))
        for entry, step in zip(rows, result.steps):
            with case.subTest(step=step.step):
                case.assertEqual(float(entry.get("timestep")), step.time_s)
                case.assertEqual(entry.get("file"), f"step_{step.step:06d}.vtu")
                check_frame(case, moved / entry.get("file"), result, step, groups)


class TransientExport(unittest.TestCase):
    def test_refuse_moved_nodes_before_directory_creation(self):
        history = read_thermal_transient(simplex().mesh, OUTPUT, "K")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "new"
            history.mesh.points[1] = (2.0, 0.0)
            with self.assertRaisesRegex(catory.OutputError, "mesh changed"):
                history.write_pvd(path)
            self.assertFalse(path.exists())

    def test_rebinding_reordered_cells_does_not_relabel_flux(self):
        for mesh in (catory.rectangle(1, 1, 2, 1), catory.box(1, 1, 1, 2, 1, 1)):
            with self.subTest(d=mesh.dim), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "series"
                power = dict(source_W=0., boundary_flux_W=0., reaction_W=0.,
                             storage_W=0., imbalance_W=0.)
                flux = [(float(j),) * mesh.dim for j in range(len(mesh.cells))]
                step = catory.ThermalStepResult(
                    1, 1., [20.] * len(mesh.points), [0.] * len(mesh.points),
                    flux, 1, 0., power, "cg", 0)
                history = catory.ThermalTransientResult(
                    mesh, "degC", "backward_euler", 1., (step,), "cg")
                mesh.cells.reverse()
                catory.ThermalModel(mesh, 2., thickness=1. if mesh.dim == 2 else None)
                with self.assertRaisesRegex(catory.OutputError, "mesh changed"):
                    history.write_pvd(path)
                self.assertFalse(path.exists())
                mesh.cells.reverse()
                self.assertTrue(history.write_pvd(path).is_file())

    def test_replace_and_stale_group_fail_before_mkdir(self):
        for mesh in (catory.rectangle(1, 1, 1, 1), catory.box(1, 1, 1, 1, 1, 1)):
            with self.subTest(dim=mesh.dim), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "history"
                power = dict(source_W=0., boundary_flux_W=0., reaction_W=0.,
                             storage_W=0., imbalance_W=0.)
                flux = [(float(i),) * mesh.dim for i in range(len(mesh.cells))]
                step = catory.ThermalStepResult(
                    1, 1., [20.] * len(mesh.points), [0.] * len(mesh.points),
                    flux, 1, 0., power, "cg", 0)
                history = catory.ThermalTransientResult(
                    mesh, "K", "backward_euler", 1., (step,), "cg")
                original = mesh.cell_group([0])
                mesh.cells.reverse()
                temporary = mesh.cell_group([0])
                catory.ThermalModel(mesh, 1., .1 if mesh.dim == 2 else None)
                copied = replace(history, temperature_unit="degC")
                with patch.object(Path, "mkdir") as mkdir:
                    with self.assertRaisesRegex(catory.OutputError, "mesh changed"):
                        copied.write_pvd(path, cell_groups={"first": temporary})
                    mesh.cells.reverse()
                    with self.assertRaisesRegex(catory.OutputError, "connectivity"):
                        copied.write_pvd(path, cell_groups={"first": temporary})
                    mkdir.assert_not_called()
                self.assertFalse(path.exists())
                copied.write_pvd(path, cell_groups={"first": original})
                frame = path / "step_000001.vtu"
                data = ET.parse(frame)
                mask = data.find(".//DataArray[@Name='group_first']")
                self.assertEqual(mask.text.split(), ["1"] + ["0"] * (len(flux) - 1))
                values = data.find(".//DataArray[@Name='heat_flux_W_m2']")
                self.assertEqual(list(map(float, values.text.split()))[::3],
                                 [row[0] for row in flux])
                before = {p.name: p.read_bytes() for p in path.iterdir()}
                mesh.cells.reverse()
                with self.assertRaisesRegex(catory.OutputError, "mesh changed"):
                    copied.write_pvd(path)
                self.assertEqual({p.name: p.read_bytes() for p in path.iterdir()}, before)

    def test_manual_invalid_mesh_rejected_before_mkdir(self):
        steps = read_thermal_transient(simplex().mesh, OUTPUT, "K").steps
        broken = simplex().mesh
        broken.points = None
        with tempfile.TemporaryDirectory() as temp, patch.object(Path, "mkdir") as mkdir:
            for mesh in (None, object(), broken):
                history = catory.ThermalTransientResult(
                    mesh, "K", "backward_euler", steps[0].time_s, steps, "cg")
                with self.assertRaisesRegex(catory.OutputError, "mesh changed"):
                    history.write_pvd(Path(temp) / "history")
            mkdir.assert_not_called()

    def test_read_then_export(self):
        check_export(self, read_thermal_transient(simplex().mesh, OUTPUT, "K"))

    def test_simplex_modes(self):
        for d in (2, 3):
            steps = []
            for i, (temps, reaction, storage, heat) in enumerate(modes(d), 1):
                flux = [float(-2 * (v - temps[0])) for v in temps[1:]]
                energy = dict(source_W=0., boundary_flux_W=float(heat),
                              reaction_W=float(reaction), storage_W=float(storage), imbalance_W=0.)
                steps.append(catory.ThermalStepResult(
                    i, i / 4, list(map(float, temps)), [float(reaction)] + [0.] * d,
                    [flux], 1, 0., energy, "cg", 0, catory.ConvectionResult(float(heat), 0., 1)))
            with self.subTest(d=d):
                check_export(self, catory.ThermalTransientResult(
                    simplex(d).mesh, "degC", "backward_euler", .25, tuple(steps), "cg"))

    def test_overlapping_groups_and_steady_vtu(self):
        for mesh in (catory.rectangle(1, 1, 2, 1), catory.box(1, 1, 1, 2, 1, 1)):
            steps = []
            for i in (1, 2):
                temps = [20. + i + sum(point) for point in mesh.points]
                # Distinct vectors expose any permutation of cells or components.
                flux = [tuple(float(i + 3 * j + k) for k in range(mesh.dim))
                        for j in range(len(mesh.cells))]
                energy = dict(source_W=12., boundary_flux_W=0., reaction_W=0.,
                              storage_W=12., imbalance_W=0.)
                steps.append(catory.ThermalStepResult(
                    i, float(i), temps, [0.] * len(temps), flux, 1, 0., energy, "cg", 0))
            with self.subTest(d=mesh.dim):
                check_export(self, catory.ThermalTransientResult(
                    mesh, "degC", "backward_euler", 1., tuple(steps), "cg"))

    def test_cleanup_and_existing_target(self):
        history = read_thermal_transient(simplex().mesh, OUTPUT, "K")
        first, last = history.steps
        film = catory.ConvectionResult(0., 0., 1)

        def changed_last(**changes):
            return replace(history, steps=(first, replace(last, **changes)))

        invalid = {
            "empty": replace(history, steps=()),
            "nan dt": replace(history, dt_s=math.nan),
            "zero dt": replace(history, dt_s=0.),
            "negative dt": replace(history, dt_s=-1.),
            "scheme": replace(history, scheme="other"),
            "unit": replace(history, temperature_unit="F"),
            "order": changed_last(step=1),
            "time": changed_last(time_s=.9),
            "flux": changed_last(flux=[(1.,)]),
            "reaction": changed_last(reaction=[0., math.inf, 0.]),
            "temperature": changed_last(temperature=[20., math.nan, 20.]),
            "missing balance": changed_last(energy={k: v for k, v in last.energy.items()
                                                    if k != "storage_W"}),
            "closure": changed_last(energy=dict(last.energy, source_W=13.)),
            "added film": changed_last(convection=film),
            "removed film": replace(history, steps=(replace(first, convection=film), last)),
            "changed facets": replace(history, steps=(
                replace(first, convection=film), replace(last, convection=replace(film, facets=2)))),
        }
        for facets in (0, -1, True, 1.5):
            bad = replace(film, facets=facets)
            invalid[f"facets {facets}"] = replace(
                history, steps=tuple(replace(s, convection=bad) for s in history.steps))

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "history"
            for name, result in invalid.items():
                with self.subTest(error=name), patch.object(Path, "mkdir") as mkdir:
                    with self.assertRaises(catory.OutputError):
                        result.write_pvd(path)
                    mkdir.assert_not_called()
                    self.assertFalse(path.exists())
            with self.assertRaises(catory.OutputError):
                history.write_pvd(path, cell_groups={"alien": simplex().mesh.cell_group([0])})
            self.assertFalse(path.exists())
            with self.assertRaises(FileNotFoundError):
                history.write_pvd(path / "nested")
            self.assertFalse(path.exists())

            write = ET.ElementTree.write

            def fail_write(tree, out, *args, **kwargs):
                seen.append(Path(out.name).name)
                if seen[-1] == target:
                    out.write(b"partial")
                    raise OSError("no space")
                return write(tree, out, *args, **kwargs)

            order = ["step_000001.vtu", "step_000002.vtu", "series.pvd"]
            for target in order[1:]:
                with self.subTest(target=target):
                    seen = []
                    with patch.object(ET.ElementTree, "write", fail_write):
                        with self.assertRaisesRegex(OSError, "no space"):
                            history.write_pvd(path)
                    self.assertEqual(seen, order[:order.index(target) + 1])
                    self.assertFalse(path.exists())

            # A competing writer creates frame 2 while frame 1 is being written.
            collision = path / order[1]

            def create_collision(tree, out, *args, **kwargs):
                if Path(out.name).name == order[0]:
                    collision.write_bytes(b"other writer")
                return write(tree, out, *args, **kwargs)

            with patch.object(ET.ElementTree, "write", create_collision):
                with self.assertRaises(FileExistsError):
                    history.write_pvd(path)
            self.assertEqual(list(path.iterdir()), [collision])
            self.assertEqual(collision.read_bytes(), b"other writer")
            collision.unlink()
            path.rmdir()

            path.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                history.write_pvd(path)
            self.assertEqual(path.read_bytes(), b"keep")
            path.unlink()
            path.mkdir()
            existing = path / "series.pvd"
            existing.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                history.write_pvd(path)
            self.assertEqual(list(path.iterdir()), [existing])
            self.assertEqual(existing.read_bytes(), b"keep")


class RealBinaryTransient(unittest.TestCase):
    def test_modes(self):
        for d in (2, 3):
            for direct in (False, True):
                with self.subTest(d=d, direct=direct):
                    model = simplex(d)
                    model.temperature(0, 20)
                    model.convection("film", 2 / math.sqrt(d), 10)
                    model.heat_capacity(12)
                    for i, t in enumerate([20, 36, 24, 30][:d + 1]):
                        model.initial_temperature(i, t)
                    model.transient(0.25, 4)
                    result = model.solve(direct=direct)
                    self.assertEqual(result.method, "ldlt" if direct else "cg")
                    self.assertEqual(len(result.steps), 4)
                    check_export(self, result)
                    for step, (target, reaction, storage, heat) in zip(result.steps, modes(d)):
                        self.assertEqual(len(step.temperature), d + 1)
                        for t, expected in zip(step.temperature, target):
                            self.assertAlmostEqual(t, float(expected))
                        self.assertAlmostEqual(step.reaction[0], float(reaction))
                        self.assertAlmostEqual(step.energy["reaction_W"], float(reaction))
                        self.assertAlmostEqual(step.energy["storage_W"], float(storage))
                        self.assertAlmostEqual(step.convection.heat_W, float(heat))
                        self.assertAlmostEqual(step.energy["imbalance_W"], 0)

    def test_uniform_cooling_order(self):
        mesh = catory.Mesh([(0, 0), (1, 0), (0.5, math.sqrt(3) / 2)], [(0, 1, 2)],
                           {"all": [(0, 1), (1, 2), (2, 0)]})
        # The three equal films preserve the uniform mode, h*A/(cv*V) = 1/s.
        for direct in (False, True):
            errors = []
            for n in (8, 16, 32):
                model = catory.ThermalModel(mesh, 1000, thickness=1)
                model.convection("all", math.sqrt(3), 10)
                model.heat_capacity(12)
                model.initial_temperature(30)
                model.transient(1 / n, n)
                result = model.solve(direct=direct)
                errors.append(max(abs(t - (10 + 20 * math.exp(-1))) for t in result.temperature))
            for coarse, fine in zip(errors, errors[1:]):
                self.assertGreater(math.log2(coarse / fine), 0.85)

    def test_adiabatic(self):
        for direct in (False, True):
            for d in (2, 3):
                with self.subTest(d=d, direct=direct):
                    model = simplex(d)
                    model.heat_capacity(12)
                    model.initial_temperature(0, 36)
                    model.initial_temperature(1, 24)
                    model.initial_temperature(range(2, d + 1), 30)
                    model.transient(1, 24)
                    result = model.solve(direct=direct)
                    for step in result.steps:
                        self.assertAlmostEqual(sum(step.temperature), 30 * (d + 1))
                        self.assertAlmostEqual(step.energy["storage_W"], 0)
                    for t in result.temperature:
                        self.assertAlmostEqual(t, 30)
                    model = simplex(d)
                    model.heat_capacity(12)
                    model.initial_temperature(20)
                    model.source(24)
                    model.transient(0.25, 4)
                    for step in model.solve(direct=direct).steps:
                        for t in step.temperature:
                            self.assertAlmostEqual(t, 20 + 2 * step.time_s)
                        self.assertAlmostEqual(step.energy["storage_W"], 24 / math.factorial(d))

    def test_two_layer_wall(self):
        for d in (2, 3):
            mesh = (catory.rectangle(0.2, 1, 4, 2) if d == 2
                    else catory.box(0.2, 1, 0.5, 4, 2, 1))
            left = mesh.cell_group([i for i, cell in enumerate(mesh.cells)
                                    if max(mesh.points[j][0] for j in cell) <= 0.1])
            model = catory.ThermalModel(mesh, 1.5, thickness=0.5 if d == 2 else None)
            model.heat_capacity(1.2e6)
            model.heat_capacity(2.4e6, left)
            model.source(2000)
            model.convection("xmax", 12, 10)
            model.initial_temperature(20)
            model.transient(600, 4)
            # Equal cell volumes. Integrate cv*dT/dt independently of the solver.
            volume = 0.1 / len(mesh.cells)
            for direct in (False, True):
                previous = [20] * len(mesh.points)
                for step in model.solve(direct=direct).steps:
                    storage = 0
                    for i, cell in enumerate(mesh.cells):
                        cv = 2.4e6 if i in left.cells else 1.2e6
                        change = sum(step.temperature[j] - previous[j] for j in cell) / len(cell)
                        storage += volume * cv * change / 600
                    self.assertLess(step.convection.heat_W, 0)
                    self.assertAlmostEqual(step.energy["source_W"], 200)
                    self.assertAlmostEqual(step.energy["storage_W"], storage, delta=1e-6)
                    self.assertAlmostEqual(storage, 200 + step.convection.heat_W, delta=1e-5)
                    previous = step.temperature

    def test_incomplete_models(self):
        for missing in ("capacity", "initial", "transient"):
            model = simplex()
            model.temperature(0, 20)
            if missing != "capacity":
                model.heat_capacity(12)
            model.initial_temperature([0, 1] if missing == "initial" else [0, 1, 2], 20)
            if missing != "transient":
                model.transient(1, 4)
            with self.subTest(missing=missing), self.assertRaises(catory.InputRejected):
                model.solve()


if __name__ == "__main__":
    unittest.main()
