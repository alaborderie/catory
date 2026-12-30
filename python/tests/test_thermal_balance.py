"""Manufactured steady thermal output. No solver or subprocess is involved."""

from itertools import permutations
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import catory  # noqa: E402


def output(model, temp, reaction, flux, source=0, boundary=0, support=0,
           imbalance=0, film=None, residual=0, facets=1):
    mesh = model.mesh
    lines = [f"# catory thermal: T{mesh.dim + 1}",
             f"# solver cg jacobi iterations 1 relative_residual {residual}",
             f"# energy source_W {source} boundary_flux_W {boundary} "
             f"reaction_W {support} imbalance_W {imbalance}"]
    if film is not None:
        heat, neumann = film
        lines.append(f"# convection heat_W {heat} neumann_flux_W {neumann} facets {facets}")
    for i, point in enumerate(mesh.points):
        lines.append(" ".join(map(str, ("node", i+1, *point, temp[i], reaction[i]))))
    for e, q in enumerate(flux):
        lines.append(" ".join(map(str, ("element", e+1, *q))))
    return "\n".join(lines) + "\n"


def simplex(d, size=1, reverse=False):
    points = [(0,) * d] + [tuple(size if i == j else 0 for j in range(d))
                           for i in range(d)]
    cell = tuple(range(d+1))
    facet = cell[:-1]
    return catory.Mesh(points, [(1, 0, *cell[2:]) if reverse else cell],
                       {"film": [facet], "reverse": [facet[::-1]]})


def rotated_grid(ny, degrees, nx=2):
    grid = catory.rectangle(1, 1, nx, ny)
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)

    def rotate(x, y):
        return c*x - s*y, s*x + c*y

    mesh = catory.Mesh([rotate(*p) for p in grid.points], grid.cells, grid.boundaries)
    return catory.ThermalModel(mesh, 1, thickness=1), rotate


def manufactured(d, offset=0):
    # T = 20 + 6x. Consistent film integration on the facet opposite the free apex.
    k, h, reactions = ((2, 2, [6, 20, 0]) if d == 2 else (6, 12, [17, 32, 23, 0]))
    model = catory.ThermalModel(simplex(d), k, thickness=1 if d == 2 else None)
    temp = [offset + 20] * (d+1)
    temp[1] += 6
    for i in range(d):
        model.temperature(i, temp[i])
    model.convection("film", h, offset + 10)
    heat = -sum(reactions)
    return model, dict(temp=temp, reaction=reactions, flux=[[-6*k] + [0]*(d-1)],
                       boundary=heat, support=-heat, film=(heat, 0))


class SteadyBalance(unittest.TestCase):
    def test_manufactured_mutations(self):
        for d in (2, 3):
            model, data = manufactured(d)
            model._read(output(model, **data), "cg")
            t, r, q = data["temp"], data["reaction"], data["flux"][0][0]
            heat = data["boundary"]
            mutations = {
                "fixed temperature": dict(temp=[21] + t[1:]),
                "free temperature": dict(temp=t[:-1] + [30]),
                "reaction transfer": dict(reaction=[r[0]+100, r[1]-100] + r[2:]),
                "reaction on free apex": dict(reaction=[r[0]-1] + r[1:-1] + [1]),
                "wrong reaction sum": dict(reaction=[0]*(d+1)),
                "wrong Fourier sign": dict(flux=[[-q] + [0]*(d-1)]),
                "fictitious Neumann load": dict(film=(heat-10, 10)),
                "wrong Fourier magnitude": dict(flux=[[q*2] + [0]*(d-1)]),
                "free reaction only": dict(reaction=r[:-1] + [1]),
                "source_W": dict(source=1, imbalance=1),
                "boundary_flux_W": dict(boundary=heat+1, film=(heat+1, 0), imbalance=1),
                "reaction_W": dict(support=1-heat, imbalance=1),
                "nonfinite residual": dict(residual="nan"),
            }
            for name, changes in mutations.items():
                with self.subTest(d=d, name=name), self.assertRaises(catory.OutputError):
                    model._read(output(model, **(data | changes)), "cg")

    def test_mixed_loads_and_material(self):
        for d in (2, 3):
            t = 0.25 if d == 2 else 1
            model = catory.ThermalModel(simplex(d, reverse=True), 7,
                                        thickness=t if d == 2 else None)
            k = 2 if d == 2 else 6
            model.assign_material(catory.CellGroup(model.mesh, [0]), catory.Material(k))
            _, data = manufactured(d)
            for i, value in enumerate(data["temp"]):
                model.temperature(i, value)
            for value in (1e20, 4, -1e20):
                model.source(value)
                model.flux("reverse" if value == 4 else "film", value)
            for name in ("film", "reverse"):
                model.convection(name, 1 if d == 2 else 6, 10)
            source = 4*t / math.factorial(d)
            flux = 4*t / math.factorial(d-1)
            heat = t * data["boundary"]
            reaction = [t*r - source/(d+1) - (flux/d if i < d else 0)
                        for i, r in enumerate(data["reaction"])]
            data.update(source=source, boundary=flux+heat, film=(heat, flux),
                        support=-(source+flux+heat), reaction=reaction)
            model._read(output(model, **data), "cg")
            with self.assertRaisesRegex(catory.OutputError, "Fourier"):
                model._read(output(model, **(data | dict(flux=[[-42]+[0]*(d-1)]))), "cg")
            if d == 2:
                for changes in (dict(flux=[[-12*t, 0]]),
                                dict(reaction=[r/t for r in reaction])):
                    with self.assertRaises(catory.OutputError):
                        model._read(output(model, **(data | changes)), "cg")

    def test_free_film_node_with_generation(self):
        for d in (2, 3):
            _, data = manufactured(d)
            model = catory.ThermalModel(simplex(d), 2 if d == 2 else 6,
                                        thickness=1 if d == 2 else None)
            for i in range(1, d+1):
                model.temperature(i, data["temp"][i])
            # Supply 2 W at every corner, then cancel the remaining origin
            # reaction with an equal Neumann share at each film vertex.
            source = 2*(d+1)
            flux = d*(data["reaction"][0]-2)
            model.source(source * math.factorial(d))
            model.flux("reverse", flux * math.factorial(d-1))
            model.convection("film", 2 if d == 2 else 12, 10)
            reaction = [r-2-(flux/d if i < d else 0)
                        for i, r in enumerate(data["reaction"])]
            heat = data["boundary"]
            data.update(source=source, boundary=heat+flux, film=(heat, flux),
                        support=sum(reaction), reaction=reaction)
            model._read(output(model, **data), "cg")
            # Unlike the unloaded apex, this free row has a nonzero shifted RHS.
            with self.assertRaisesRegex(catory.OutputError, "solver residual"):
                model._read(output(model, **data, residual=1e-3), "cg")

    def test_extreme_geometry(self):
        for d in (2, 3):
            for size in (1e-150, 1e-50, 1e50, 1e150):
                with self.subTest(d=d, size=size):
                    model = catory.ThermalModel(simplex(d, size), size,
                                                thickness=1 if d == 2 else None)
                    temp = [0, 1] + [0]*(d-1)
                    for i, value in enumerate(temp):
                        model.temperature(i, value)
                    model.source(1/size)
                    model.flux("reverse", 1)
                    source = size**(d-1) / math.factorial(d)
                    boundary = source*d
                    reaction = [source*(v-1/(d+1)) - (boundary/d if i < d else 0)
                                for i, v in enumerate([-1, 1] + [0]*(d-1))]
                    model._read(output(model, temp, reaction, [[-1]+[0]*(d-1)],
                                       source, boundary, -source-boundary), "cg")

    def test_large_offset(self):
        for d in (2, 3):
            model, data = manufactured(d, 1e9)
            data["temp"][-1] += math.ulp(1e9)
            model._read(output(model, **data), "cg")
        # A large common offset must not inflate the free-component RHS scale
        # and mask an opposite-sign free residual with zero global imbalance.
        model = catory.ThermalModel(simplex(2), 2, thickness=1)
        model.temperature(0, 1e9)
        bad = output(model, [1e9, 1e9 + 100.0, 1e9 - 100.0],
                     [0.0, 100.0, -100.0], [[-200.0, 200.0]])
        with self.assertRaisesRegex(catory.OutputError, "free residual"):
            model._read(bad, "cg")

    def test_pure_robin(self):
        model = catory.ThermalModel(simplex(2), 2, thickness=1)
        model.convection("film", 4, 20)
        model.flux("film", -8)
        text = output(model, [18]*3, [0]*3, [[0, 0]], film=(8, -8))
        model._read(text, "cg")
        with self.assertRaisesRegex(catory.OutputError, "neumann_flux_W"):
            model._read(text.replace("8 neumann_flux_W -8", "7 neumann_flux_W -7"), "cg")

    def test_component_residual(self):
        mesh = catory.Mesh([(0, 0), (1, 0), (0, 1), (2, 0), (3, 0), (2, 1)],
                           [(0, 1, 2), (3, 4, 5)], {"load": [(3, 5)]})
        model = catory.ThermalModel(mesh, 2, thickness=1)
        model.temperature(0, 1e15)
        model.temperature(3, 0.0)
        model.temperature(4, 1.0)
        model.flux("load", 2)

        def field(delta):
            # Node 5 couples only to node 3. Its Neumann share supplies 1 W.
            return output(model, [1e15]*3 + [0.0, 1.0, 1.0 + delta],
                          [0.0]*3 + [-3.0 - delta, 1.0, delta],
                          [[0.0, 0.0], [-2.0, -2.0 * (1.0 + delta)]],
                          boundary=2, support=-2-delta, imbalance=-delta, residual=1e-9)

        model._read(field(1e-9), "cg")
        with self.assertRaisesRegex(catory.OutputError, "free residual"):
            model._read(field(0.1), "cg")

    def test_shifted_zero_rhs_rejects_free_residual(self):
        model = catory.ThermalModel(simplex(2), 2, thickness=1)
        model.temperature(0, 1e4)
        text = output(model, [1e4, 1e4 + 0.001, 1e4], [-0.001, 0.001, 0.0],
                      [[-0.002, 0.0]], support=-0.001, imbalance=-0.001)
        with self.assertRaisesRegex(catory.OutputError, "free residual"):
            model._read(text, "cg")

    def test_grid(self):
        mesh = catory.rectangle(1, 1, 20, 20)
        model = catory.ThermalModel(mesh, 2, thickness=0.5)
        model.temperature("xmin", 0)
        model.flux("xmax", 2)
        reaction = [0 if x else (-0.025 if y in (0, 1) else -0.05)
                    for x, y in mesh.points]
        text = output(model, [x for x, y in mesh.points], reaction,
                      [[-2, 0]]*len(mesh.cells), boundary=1, support=-1)
        model._read(text, "cg")
        with self.assertRaisesRegex(catory.OutputError, "boundary_flux_W"):
            model._read(text.replace("boundary_flux_W 1 reaction_W -1",
                                     "boundary_flux_W 2 reaction_W -2"), "cg")

    def test_zero_boundary_bilayer(self):
        mesh = catory.rectangle(2, 1, 2, 1)
        model = catory.ThermalModel(mesh, 400, thickness=1)
        right = [e for e, cell in enumerate(mesh.cells)
                 if min(mesh.points[i][0] for i in cell) == 1]
        model.assign_material(catory.CellGroup(mesh, right), catory.Material(0.04))
        model.temperature("xmin", 0)
        model.temperature("xmax", 100)
        heat = 100 / (1/400 + 1/0.04)
        temp = [heat/400 + y*1e-14 if x == 1 else x*50 for x, y in mesh.points]
        reaction = [(x-1)*heat/2 for x, y in mesh.points]
        flux = [[-heat, 0] for _ in mesh.cells]
        model._read(output(model, temp, reaction, flux), "cg")
        flux[0][1] = 1e-3
        with self.assertRaisesRegex(catory.OutputError, "Fourier"):
            model._read(output(model, temp, reaction, flux), "cg")

    def test_zero_field_with_nonzero_reference(self):
        model = catory.ThermalModel(simplex(2), 1, thickness=1)
        model.convection("film", 1, 0)
        model.convection("film", 1, 100)
        model.flux("film", -100)
        model._read(output(model, [0]*3, [0]*3, [[1e-14, 0]], film=(100, -100)), "cg")

    def test_zero_boundary_thin_film_wall(self):
        for mesh in (catory.rectangle(0.01, 1, 1, 1), catory.box(0.01, 1, 1, 1, 1, 1)):
            d = mesh.dim
            model = catory.ThermalModel(mesh, 1e8, thickness=1 if d == 2 else None)
            model.temperature("xmin", 0)
            model.convection("xmax", 1, 100)
            heat = 100 / (1 + 1e-10)
            temp = [heat*1e-10 + 1e-14 if p[0] else 0 for p in mesh.points]
            reaction = [0.0]*len(temp)
            faces = mesh.boundaries["xmin"]
            for face in faces:
                for i in face:
                    reaction[i] -= heat / (len(faces)*d)
            flux = [[-heat] + [0]*(d-1)]*len(mesh.cells)
            model._read(output(model, temp, reaction, flux, boundary=heat, support=-heat,
                               film=(heat, 0), facets=len(faces)), "cg")

    def test_tetrahedral_flux_rounding(self):
        # Integrate the constant physical flux over opposite faces to obtain
        # reactions independently of the verifier's shape gradients.
        def check(points, cells, temp, q, reported_z, bad_z):
            mesh = catory.Mesh(points, cells)
            model = catory.ThermalModel(mesh, 1)
            reaction = [0.0]*len(points)
            for i, t in enumerate(temp):
                model.temperature(i, t)
            for cell in cells:
                for i in cell:
                    a, b, c = [points[j] for j in cell if j != i]
                    u, v, w = [[x-y for x, y in zip(p, a)] for p in (b, c, points[i])]
                    normal = [u[j]*v[k] - u[k]*v[j] for j, k in ((1, 2), (2, 0), (0, 1))]
                    sign = math.copysign(1, math.fsum(x*y for x, y in zip(normal, w)))
                    reaction[i] -= sign * math.fsum(x*y for x, y in zip(normal, q)) / 6
            flux = [[*q[:2], reported_z] for _ in cells]
            model._read(output(model, temp, reaction, flux), "cg")
            flux[0][2] = bad_z
            with self.assertRaisesRegex(catory.OutputError, "Fourier"):
                model._read(output(model, temp, reaction, flux), "cg")

        points = [(0., 0., 0.), (.93, 0., 0.), (.83, .1, 0.), (.42, .51, .46)]
        check(points, [(0, 3, 2, 1)], [100, 0, 0, 0], (100/.93, 100/.93, 0), 0, 1e-3)
        points.append((.33, .24, -.35))
        check(points, [(4, 2, 0, 1), (2, 1, 3, 0)], [x+y for x, y, z in points],
              (-1, -1, 0), 1e-15, 1e-3)
        check([(0, 0, 0), (1, 0, 0), (0, 1, 0), (.25, .25, 1e-9)],
              [(0, 1, 2, 3)], [0, 0, 0, 1], (0, 0, -1e9), -1e9+100, -1e9+1e6)

    def test_extreme_load_permutations(self):
        for loads in permutations([1e308, 1e308, 1., -1e308, -1e308]):
            model = catory.ThermalModel(simplex(2), 1, thickness=1)
            for i in range(3):
                model.temperature(i, 0)
            for value in loads:
                model.source(value)
                model.flux("film", value)
            data = dict(temp=[0]*3, reaction=[-2/3, -2/3, -1/6], flux=[[0, 0]],
                        boundary=1, support=-1.5)
            model._read(output(model, **data, source=0.5), "cg")
            with self.assertRaisesRegex(catory.OutputError, "source_W"):
                model._read(output(model, **data, source=1, imbalance=0.5), "cg")

    def test_prescribed_temperature_exact(self):
        for value, error in ((1e9, 9e-4), (1e15, 900)):
            model = catory.ThermalModel(simplex(2), 1, thickness=1)
            model.temperature(0, value)
            with self.assertRaisesRegex(catory.OutputError, "prescribed temperature"):
                model._read(output(model, [value+error]*3, [0]*3, [[0, 0]]), "cg")

    def test_orthogonal_free_nodes(self):
        mesh = catory.Mesh([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)],
                           {"large": [(0, 1)], "small": [(0, 2)]})
        model = catory.ThermalModel(mesh, 2, thickness=1)
        model.temperature(0, 0)
        model.flux("large", 2e6)
        model.flux("small", 2)
        text = output(model, [0, 1e6, 1.9], [-2000002.9, 0, .9], [[-2e6, -3.8]],
                      boundary=2000002, support=-2000002.9, imbalance=-.9)
        with self.assertRaisesRegex(catory.OutputError, "free residual"):
            model._read(text, "cg")

    def test_rotated_symmetric_wall(self):
        model, rotate = rotated_grid(1, 10)
        model.temperature("xmin", 0)
        model.temperature("xmax", 100)

        def field(delta):
            mid = 50 + delta
            flux = [rotate(-2*mid, 0)]*2 + [rotate(-2*(100-mid), 0)]*2
            return output(model, [0, mid, 100]*2, [-mid, 2*delta, 100-mid]*2,
                          flux, support=-4*delta, imbalance=-4*delta, residual=1.0)

        model._read(field(0), "cg")
        with self.assertRaisesRegex(catory.OutputError, "free residual"):
            model._read(field(0.001), "cg")

    def test_zero_field_rejects_spurious_residual(self):
        model = catory.ThermalModel(simplex(2), 1, thickness=1)
        model.temperature(0, 0)
        with self.assertRaisesRegex(catory.OutputError, "solver residual"):
            model._read(output(model, [0]*3, [0]*3, [[0, 0]], residual=1e-3), "cg")

    def test_rotated_grid_cold_component(self):
        model, rotate = rotated_grid(2, 30)
        model.temperature(0, 100)
        for i in (2, 4, 6):
            model.temperature(i, 0)

        def field(delta):
            # Axis-aligned edges have weight 1 inside and 1/2 on the boundary.
            temp = [100, 25, 0, 25, 0, 0, 0, 0, delta]
            reaction = [75, 0, -12.5, 0, -50, -delta/2, -12.5, -delta/2, delta]
            flux = [(150, 50), (50, 150), (50, 0), (0, 50),
                    (50, 0), (0, 50), (0, -2*delta), (-2*delta, 0)]
            return output(model, temp, reaction, [rotate(*q) for q in flux])

        model._read(field(1e-14), "cg")
        with self.assertRaisesRegex(catory.OutputError, "free residual"):
            model._read(field(1e-3), "cg")

    def test_rotated_grid_cg_residual(self):
        n = 8
        model, rotate = rotated_grid(n, 5, nx=n)
        # Prescribe the linear hot-side profile along the axes, and zero
        # along the anti-diagonal. Only tiny diagonal couplings cross it.
        temp = []
        for i in range((n+1)**2):
            y, x = divmod(i, n+1)
            temp.append(100 * max(0, n-x-y) / n)
            if x == 0 or y == 0 or x+y == n:
                model.temperature(i, temp[i])

        def field(delta):
            temp[-1] = delta
            reaction = [0.0]*len(temp)
            flux = []
            for a, b, c in model.mesh.cells:
                if b != a+1:
                    b, c = c, b
                # The two legs of each right triangle conduct with weight 1/2.
                for i in (a, c):
                    heat = (temp[i] - temp[b])/2
                    reaction[i] += heat
                    reaction[b] -= heat
                q = (n*(temp[a]-temp[b]), n*(temp[b]-temp[c]))
                flux.append(rotate(*q) if b == a+1 else rotate(*q[::-1]))
            return output(model, temp, reaction, flux, residual=1e-10)

        model._read(field(3e-9), "cg")
        with self.assertRaisesRegex(catory.OutputError, "free residual"):
            model._read(field(1e-2), "cg")

    def test_symmetric_bounds_zero_roundoff(self):
        model, rotate = rotated_grid(2, 5)
        temp = [100, 0, 1e-14, 0, 0, 0, -1e-14, 0, -100]
        for i in (0, 1, 3, 5, 7, 8):
            model.temperature(i, temp[i])
        reaction = [100, -50, 0, -50, 0, 50, 0, 50, -100]
        flux = [rotate(200, 0), rotate(0, 200)] + [(0, 0)]*4 + [
            rotate(0, 200), rotate(200, 0)]
        model._read(output(model, temp, reaction, flux), "cg")
        reaction[2] += 1e-3
        reaction[6] -= 1e-3
        with self.assertRaisesRegex(catory.OutputError, "reaction at node"):
            model._read(output(model, temp, reaction, flux), "cg")

    def test_cancelling_trapezoid_edge(self):
        mesh = catory.Mesh([(-1, 0), (1, 0), (.5, 1), (-.5, 1)],
                           [(0, 1, 2), (0, 2, 3)], {"large": [(0, 1)], "small": [(2, 3)]})
        model = catory.ThermalModel(mesh, 2, thickness=1)
        model.temperature(1, 0)
        model.temperature(3, 0)
        model.flux("large", 2e6)
        model.flux("small", 2)

        def field(delta):
            # The diagonal contributions -1/2 and +1/2 cancel, leaving
            # independent free rows (13/8) T0 = 2e6 and (13/4) T2 = 1.
            a, b = 2e6 * 8/13, (1 + delta) * 4/13
            reaction = [0, -a/8 - 1.5*b - 2e6, delta, -1.5*a - 1.75*b - 1]
            flux = [(a, a/2 - 2*b), (-2*b, 2*a + b)]
            return output(model, [a, 0, b, 0], reaction, flux, boundary=4000002,
                          support=-4000002-delta, imbalance=-delta)

        model._read(field(0), "cg")
        with self.assertRaisesRegex(catory.OutputError, "free residual"):
            model._read(field(.9), "cg")

    def test_exact_zero_uncoupled_axes(self):
        # Right T3/T4 simplex with 2e6 W vs 1 W on orthogonal axes: every
        # elemental product gi[a]*gj[a] between the two free axis nodes is
        # identically zero, so ±1% (and smaller) errors on the 1 W node must
        # be refused even when reactions and global balance stay consistent.
        for d in (2, 3):
            pts = [(0,) * d] + [tuple(int(i == j) for j in range(d)) for i in range(d)]
            groups = {"large": [(0, 1) if d == 2 else (0, 1, 3)],
                      "small": [(0, 2) if d == 2 else (0, 2, 3)]}
            mesh = catory.Mesh(pts, [tuple(range(d + 1))], groups)
            k = 2 if d == 2 else 6
            model = catory.ThermalModel(mesh, k, thickness=1 if d == 2 else None)
            model.temperature(0, 0.0)
            if d == 3:
                model.temperature(3, 0.0)
            model.flux("large", k * 2e6)
            model.flux("small", k)

            def field(delta):
                u = [0.0, 2e6 - delta, 1.0 + delta] + [0.0] * (d - 2)
                power = d * 2000001
                reactions = [-4000002.0, -delta, delta] + [-2000001.0] * (d - 2)
                flux = [[-k * x for x in u[1:]]]
                return output(model, u, reactions, flux, boundary=power, support=-power)

            model._read(field(0.0), "cg")
            for delta in (0.01, -0.01, 0.1, 1e-4, -1e-4):
                with self.subTest(d=d, delta=delta), self.assertRaisesRegex(
                        catory.OutputError, "free residual"):
                    model._read(field(delta), "cg")

    def test_residual_threshold_and_weak_reported_discrimination(self):
        # Single free axis node with rhs = 1.0 W, merged_rhs = 1.0 W,
        # merged_span = 0.0, so limit = (_ACCEPT + _SOLVER_ACCEPT) = 1.01e-6 W
        # and nodal rounding floor ~ 7.1e-14 W.
        mesh = catory.Mesh([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], {"load": [(0, 1)]})
        model = catory.ThermalModel(mesh, 2, thickness=1)
        model.temperature(0, 0.0)
        model.temperature(2, 0.0)
        model.flux("load", 2.0)

        def field(delta, reported=None):
            rep = delta if reported is None else reported
            return output(model, [0.0, 1.0 + delta, 0.0],
                          [-2.0 - delta, rep, 0.0], [[-2.0 * (1.0 + delta), 0.0]],
                          boundary=2.0, support=-2.0 - delta, imbalance=-delta)

        # Accepts below _ACCEPT, refuses at 50x _ACCEPT (discriminates _ACCEPT x 1000).
        model._read(field(5e-7), "cg")
        with self.assertRaisesRegex(catory.OutputError, "free residual"):
            model._read(field(5e-5), "cg")

        # Weak-only exceedance: weak - floor > 1.01e-6 while reported - floor < 1.01e-6,
        # with |reported - weak| = 6e-14 < floor (~7.1e-14) so nodal reaction check passes.
        with self.assertRaisesRegex(catory.OutputError, "free residual"):
            model._read(field(1.0100001e-6, reported=1.01000004e-6), "cg")

        # Reported-only exceedance: reported - floor > 1.01e-6 while weak - floor < 1.01e-6,
        # with |reported - weak| = 6e-14 < floor (~7.1e-14) so nodal reaction check passes.
        with self.assertRaisesRegex(catory.OutputError, "free residual"):
            model._read(field(1.01000004e-6, reported=1.0100001e-6), "cg")

    def test_merged_span_shift_and_overflow_refusal(self):
        # R-A: rotated two-triangle mesh where split component {1} has zero own
        # RHS (T0=100, T1=100), while Blood merges {1, 2} via tiny rotated coupling
        # with span 100 (T3=T4=0). Dropping shift_rhs wrongly rejects delta=1e-7.
        angle = math.radians(5.0)
        c, s = math.cos(angle), math.sin(angle)

        def transform(x, y):
            x, y = x + 0.3, y + 0.7
            return c * x - s * y, s * x + c * y

        def rot(vx, vy):
            return c * vx - s * vy, s * vx + c * vy

        pts = [transform(*p) for p in ((0, 0), (1, 0), (0, 1), (0, 2), (1, 2))]
        mesh = catory.Mesh(pts, [(0, 1, 2), (3, 2, 4)])
        model = catory.ThermalModel(mesh, 2, thickness=1)
        model.temperature(0, 100.0)
        model.temperature(3, 0.0)
        model.temperature(4, 0.0)

        def field(delta):
            t1, t2 = 100.0 + delta, 50.0
            # Cell (0,1,2): legs (0,1) and (0,2) have weight 1 each ->
            # R0 = (100 - t1) + (100 - t2) = 50 - delta, R1 = delta, R2_0 = -50.
            # Cell (3,2,4): legs (3,2) and (3,4) have weight 1 each ->
            # R3 = (0 - t2) + (0 - 0) = -50, R2_1 = 50, R4 = 0.
            temp = [100.0, t1, t2, 0.0, 0.0]
            reaction = [50.0 - delta, delta, 0.0, -50.0, 0.0]
            flux = [rot(-2.0 * delta, 100.0), rot(0.0, 100.0)]
            return output(model, temp, reaction, flux, support=-delta, imbalance=-delta)

        model._read(field(1e-7), "cg")
        with self.assertRaisesRegex(catory.OutputError, "free residual"):
            model._read(field(1e-3), "cg")

        # R-B: extreme supports +-8e307 whose span overflows binary64 must not
        # produce an infinite allowance that accepts a 10% antisymmetric error.
        big = 8e307
        mesh_big = catory.Mesh([(0, 0), (1, 0), (0, 1), (1, 1)],
                               [(0, 1, 2), (3, 2, 1)])
        model_big = catory.ThermalModel(mesh_big, 2, thickness=1)
        model_big.temperature(0, big)
        model_big.temperature(3, -big)
        # Antisymmetric error on free nodes 1 and 2 (true T1=T2=0).
        err = 0.1 * big
        temp_big = [big, err, -err, -big]
        # K_cond on unit square: node 1 connects to 0 (w=1) and 3 (w=1), so
        # R1 = (err - big) + (err + big) = 2*err, R2 = -2*err, R0 = 2*big, R3 = -2*big.
        # Use k=0.25 so reactions and fluxes stay finite while span=1.6e308 overflows!
        model_big = catory.ThermalModel(mesh_big, 0.25, thickness=1)
        model_big.temperature(0, big)
        model_big.temperature(3, -big)
        r_free = 0.25 * err
        r_fixed = 0.25 * big
        flux_big = [(-0.25 * (err - big), -0.25 * (-err - big)),
                    (-0.25 * (-big + err), -0.25 * (-big - err))]
        bad_big = output(model_big, temp_big, [r_fixed, r_free, -r_free, -r_fixed],
                         flux_big, support=0.0, imbalance=0.0)
        with self.assertRaises(catory.OutputError):
            model_big._read(bad_big, "cg")

    def test_large_finite_shift_does_not_disable_equilibrium(self):
        for scale in (1.0, 1e300, 4e307, 8e307):
            mesh = catory.Mesh([(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 1, 2), (1, 3, 2)])
            model = catory.ThermalModel(mesh, 2, thickness=1)
            model.temperature(0, -scale)
            model.temperature(3, scale)

            def field(delta):
                a = scale * delta
                q = (-2 * (scale + a), -2 * (scale - a))
                return output(model, [-scale, a, -a, scale],
                              [-2 * scale, 2 * a, -2 * a, 2 * scale], [q, q])

            model._read(field(0.0), "cg")
            for delta in (0.001, -0.001, 0.1, -0.1):
                with self.subTest(scale=scale, delta=delta):
                    with self.assertRaisesRegex(catory.OutputError, "free residual"):
                        model._read(field(delta), "cg")

    def test_temperature_span_outside_binary64(self):
        # The temperature span exceeds binary64 but its conductance-weighted
        # contribution and all fluxes and reactions remain representable.
        mesh = catory.Mesh([(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 1, 2), (1, 3, 2)])
        model = catory.ThermalModel(mesh, 0.5, thickness=1)
        scale = 1e308
        model.temperature(0, -scale)
        model.temperature(3, scale)

        def field(a):
            q = (-0.5 * (scale + a), -0.5 * (scale - a))
            return output(model, [-scale, a, -a, scale],
                          [-0.5 * scale, 0.5 * a, -0.5 * a, 0.5 * scale], [q, q])

        model._read(field(0.0), "cg")
        with self.assertRaisesRegex(catory.OutputError, "free residual"):
            model._read(field(1e306), "cg")

    def test_rotated_orthogonal_legs(self):
        points = [(0, 0), (1, 1), (-1, 1)]
        for cell in permutations(range(3)):
            mesh = catory.Mesh(points, [cell], {"a": [(0, 1)], "b": [(0, 2)]})
            model = catory.ThermalModel(mesh, 2, thickness=1)
            model.temperature(0, 0.0)
            model.flux("a", 4e6 / math.sqrt(2))
            model.flux("b", 2 / math.sqrt(2))

            def field(delta):
                x, y = 2e6 - delta, 1 + delta
                return output(model, [0.0, x, y], [-4000002.0, -delta, delta],
                              [(y - x, -x - y)], boundary=4000002.0, support=-4000002.0)

            model._read(field(0.0), "cg")
            for delta in (0.01, -0.01):
                with self.subTest(cell=cell, delta=delta):
                    with self.assertRaisesRegex(catory.OutputError, "free residual"):
                        model._read(field(delta), "cg")

    def test_rotated_orthogonal_legs_t4(self):
        points = [(0, 0, 0), (1, 1, 0), (-1, 1, 0), (0, 0, 1)]
        for cell in permutations(range(4)):
            mesh = catory.Mesh(points, [cell], {"a": [(0, 1, 3)], "b": [(0, 2, 3)]})
            model = catory.ThermalModel(mesh, 6)
            model.temperature(0, 0.0)
            model.temperature(3, 0.0)
            model.flux("a", 12e6 / math.sqrt(2))
            model.flux("b", 6 / math.sqrt(2))

            def field(delta):
                x, y = 2e6 - delta, 1 + delta
                return output(model, [0.0, x, y, 0.0],
                              [-4000002.0, -delta, delta, -2000001.0],
                              [(3 * (y - x), -3 * (x + y), 0.0)],
                              boundary=6000003.0, support=-6000003.0)

            model._read(field(0.0), "cg")
            for delta in (0.01, -0.01):
                with self.subTest(cell=cell, delta=delta):
                    with self.assertRaisesRegex(catory.OutputError, "free residual"):
                        model._read(field(delta), "cg")
