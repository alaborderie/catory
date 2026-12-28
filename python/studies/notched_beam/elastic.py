"""Linear three-point bending check. Inputs and outputs are in SI units."""

import argparse
import json
from pathlib import Path
import tempfile

import catory
from mesh_writer import write_mesh


def beam(geometry, h, *, at2=None, fractions=None, spectral=False, platen_width=None):
    dims = dict(geometry)
    thickness = dims.pop("thickness")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "beam.msh"
        write_mesh(path, h=h, platen_width=platen_width, **dims)
        mesh, _ = catory.read_gmsh(path)
    index = {p: i for i, p in enumerate(mesh.points)}
    half = dims["span"] / 2
    lip = dims["notch_width"] / 2
    left, right = index[-half, 0.], index[half, 0.]
    top = index[0., dims["height"]]
    lips = index[-lip, 0.], index[lip, 0.]
    model = catory.PlaneModel(mesh, 37e9, 0.21, thickness, at2=at2, fractions=fractions,
                              at2_spectral=spectral)
    model.fix(left, ux=0., uy=0.)
    model.fix(right, uy=0.)
    return model, left, right, top, lips


def measure(geometry, h, *, binary=None, direct=False):
    model, left, right, top, (a, b) = beam(geometry, h)
    model.force(top, fy=-100.)
    result = model.solve(binary=binary, direct=direct, timeout=30)
    u = result.displacement
    r = result.reaction
    # Maxwell-Betti: an outward unit pair at the lips gives the
    # opening per unit downward force at the loading point.
    dual, *_ = beam(geometry, h)
    dual.force(a, fx=-1.)
    dual.force(b, fx=1.)
    check = dual.solve(binary=binary, direct=direct, timeout=30)
    opening = u[b][0] - u[a][0]
    points = model.mesh.points
    by_point = dict(zip(points, u))
    mirror_error = max(abs(uy - by_point[-x, y][1])
                       for (x, y), (_, uy) in by_point.items())
    return dict(h_m=h, triangles=len(model.mesh.cells),
                left_N=r[left][1], right_N=r[right][1], horizontal_N=r[left][0],
                load_point_travel_m=-u[top][1], cmod_m=opening,
                reciprocal_cmod_m=-100 * check.displacement[top][1],
                symmetry_error_m=mirror_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--binary")
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--h", type=float, nargs="+", default=[0.02, 0.01, 0.005])
    args = parser.parse_args()
    record = json.loads(args.record.read_text(encoding="utf-8"))
    rows = [measure(record["geometry_m"], h, binary=args.binary, direct=args.direct)
            for h in args.h]
    print(json.dumps({"specimen": record["specimen"], "levels": rows}, indent=2))
