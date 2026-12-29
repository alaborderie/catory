"""Offline light tests for the elastic non-affine tie spatial pilot.

No Blood binary is invoked and no shared lock is used: payloads come from a
small independent pure-Python elastic solver, the fake executable emits
synthetic stdout, and the lock/preflight stand-ins live under the test temp
directory.  Positive synthetic checks and mutations cover geometry, steel
partition, affine control, non-affinity, equilibrium, work/energy, plastic
state, monotonic energy and the common-partition energy identity.
"""

from __future__ import annotations

import copy
import dataclasses
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import nonaffine as na  # noqa: E402


def _fmt(value):
    return format(float(value), ".17g")


def _assemble_stiffness(domain, level):
    mesh = na.get_meshes(domain)[level]
    segments = na.get_segments(domain, level)
    t_net, _total_area = na._uniform_thickness(mesh)
    d11, d12, d33 = na._plane_stress_matrix()
    n = 2 * len(mesh.nodes)
    rows = [dict() for _ in range(n)]

    def add(i, j, value):
        rows[i][j] = rows[i].get(j, 0.0) + value

    owners = na._segment_owner_for(mesh, segments)
    for e, conn in enumerate(mesh.triangles):
        gx, gy, area, _det = na._triangle_geometry(mesh.nodes, conn)
        vol = area * t_net
        B = [[0.0] * 6 for _ in range(3)]
        for k in range(3):
            B[0][2 * k] = gx[k]
            B[1][2 * k + 1] = gy[k]
            B[2][2 * k] = gy[k]
            B[2][2 * k + 1] = gx[k]
        D = ((d11, d12, 0.0), (d12, d11, 0.0), (0.0, 0.0, d33))
        DB = [
            [sum(D[i][k] * B[k][j] for k in range(3)) for j in range(6)]
            for i in range(3)
        ]
        for a in range(3):
            for ax in range(2):
                li = 2 * a + ax
                gi = 2 * conn[a] + ax
                for b in range(3):
                    for bx in range(2):
                        lj = 2 * b + bx
                        gj = 2 * conn[b] + bx
                        value = sum(
                            B[k][li] * DB[k][lj] for k in range(3)
                        ) * vol
                        if value:
                            add(gi, gj, value)
    for s, seg in enumerate(segments):
        owner = owners[s]
        conn = mesh.triangles[owner]
        gx = na._triangle_geometry(mesh.nodes, conn)[0]
        b = [0.0] * 6
        for k in range(3):
            b[2 * k] = gx[k]
        coefficient = na.AS * na.ES * seg.length
        for i in range(6):
            gi = 2 * conn[i // 2] + i % 2
            for j in range(6):
                gj = 2 * conn[j // 2] + j % 2
                add(gi, gj, coefficient * b[i] * b[j])
    return mesh, segments, rows


def _solve_step(rows, mesh, target):
    n = 2 * len(mesh.nodes)
    fixed, driven, left, right, bottom_left = na.boundary_conditions(mesh)
    prescribed = {2 * node + axis for node, axis in fixed}
    prescribed |= {2 * node + axis for node, axis in driven}
    free = [i for i in range(n) if i not in prescribed]
    u = [0.0] * n
    for node in right:
        u[2 * node] = target
    if target == 0.0:
        return u
    rhs = [0.0] * n
    for i in free:
        s = 0.0
        for j, value in rows[i].items():
            if j in prescribed:
                s += value * u[j]
        rhs[i] = -s

    def apply_free(vector):
        out = [0.0] * n
        for i in free:
            s = 0.0
            for j, value in rows[i].items():
                if j in free:
                    s += value * vector[j]
            out[i] = s
        return out

    diagonal = {i: rows[i].get(i, 0.0) for i in free}
    x = [0.0] * n
    r = [0.0] * n
    for i in free:
        r[i] = rhs[i]
    z = [0.0] * n
    for i in free:
        z[i] = r[i] / diagonal[i]
    p = z[:]
    rz = sum(r[i] * z[i] for i in free)
    bnorm = math.sqrt(sum(rhs[i] * rhs[i] for i in free))
    tol = 1e-13 * max(bnorm, 1e-300)
    for _iteration in range(20000):
        rnorm = math.sqrt(sum(r[i] * r[i] for i in free))
        if rnorm <= tol:
            break
        ap = apply_free(p)
        denom = sum(p[i] * ap[i] for i in free)
        if not denom > 0.0:
            raise RuntimeError("non-positive CG denominator")
        alpha = rz / denom
        for i in free:
            x[i] += alpha * p[i]
            r[i] -= alpha * ap[i]
            z[i] = r[i] / diagonal[i]
        rz_new = sum(r[i] * z[i] for i in free)
        beta = rz_new / rz
        for i in free:
            p[i] = z[i] + beta * p[i]
        rz = rz_new
    else:
        raise RuntimeError("test CG did not converge")
    for i in free:
        u[i] = x[i]
    return u


def _payload_from_displacements(domain, level, u_steps):
    mesh = na.get_meshes(domain)[level]
    segments = na.get_segments(domain, level)
    owners = na._segment_owner_for(mesh, segments)
    n_nodes = len(mesh.nodes)
    t_net, total_area = na._uniform_thickness(mesh)
    d11, d12, d33 = na._plane_stress_matrix()
    fixed, driven, left, right, bottom_left = na.boundary_conditions(mesh)
    prescribed = {2 * node + axis for node, axis in fixed}
    prescribed |= {2 * node + axis for node, axis in driven}
    free = [i for i in range(2 * n_nodes) if i not in prescribed]
    fixed_x = [node for node, axis in fixed if axis == 0]
    fixed_y = [node for node, axis in fixed if axis == 1]
    driven_x = [node for node, axis in driven]
    steps = []
    for step_index, (target, u) in enumerate(zip(na.LOADS, u_steps)):
        concrete = []
        fc = [[0.0, 0.0] for _ in range(n_nodes)]
        element_strains = []
        for e, conn in enumerate(mesh.triangles):
            gx, gy, area, _det = na._triangle_geometry(mesh.nodes, conn)
            exx = sum(gx[k] * u[2 * conn[k]] for k in range(3))
            eyy = sum(gy[k] * u[2 * conn[k] + 1] for k in range(3))
            gxy = sum(
                gy[k] * u[2 * conn[k]] + gx[k] * u[2 * conn[k] + 1]
                for k in range(3)
            )
            sxx = d11 * exx + d12 * eyy
            syy = d12 * exx + d11 * eyy
            sxy = d33 * gxy
            volume = area * t_net
            edens = 0.5 * (sxx * exx + syy * eyy + sxy * gxy)
            element_strains.append((exx, eyy, gxy))
            concrete.append({
                "element": e, "area_m2": area, "thickness_m": t_net,
                "volume_m3": volume, "exx": exx, "eyy": eyy, "gxy": gxy,
                "sxx_Pa": sxx, "syy_Pa": syy, "sxy_Pa": sxy,
                "damage": 0.0, "kappa": 0.0, "tangent_Pa": na.EC,
                "secant_Pa": na.EC, "energy_density_J_m3": edens,
                "stored_energy_J": volume * edens,
            })
            for k in range(3):
                n = conn[k]
                fc[n][0] += volume * (gx[k] * sxx + gy[k] * sxy)
                fc[n][1] += volume * (gy[k] * syy + gx[k] * sxy)
        steel = []
        fs = [[0.0, 0.0] for _ in range(n_nodes)]
        for s, seg in enumerate(segments):
            owner = owners[s]
            conn = mesh.triangles[owner]
            gx = na._triangle_geometry(mesh.nodes, conn)[0]
            exx = element_strains[owner][0]
            stress = na.ES * exx
            axial = na.AS * stress
            edens = 0.5 * stress * exx
            steel.append({
                "segment": s, "length_m": seg.length, "strain": exx,
                "steel_stress_Pa": stress, "steel_yield_Pa": na.FY,
                "steel_plastic_strain": 0.0, "steel_alpha": 0.0,
                "steel_tangent_Pa": na.ES,
                "steel_dissipation_J_m3": 0.0,
                "steel_dissipation_step_J_m3": 0.0,
                "steel_energy_J_m3": edens, "steel_regime": "elastic",
                "axial_force_N": axial,
                "segment_energy_J": na.AS * seg.length * edens,
                "segment_dissipation_step_J": 0.0,
            })
            for k in range(3):
                n = conn[k]
                fs[n][0] += axial * seg.length * gx[k]
        nodes = []
        total = []
        for n in range(n_nodes):
            fx_c, fy_c = fc[n]
            fx_s, fy_s = fs[n]
            total.append((fx_c + fx_s, fy_c + fy_s))
            nodes.append({
                "node": n, "ux_m": u[2 * n], "uy_m": u[2 * n + 1],
                "fx_concrete_N": fx_c, "fy_concrete_N": fy_c,
                "fx_steel_N": fx_s, "fy_steel_N": fy_s,
                "fx_total_N": fx_c + fx_s,
                "fy_total_N": fy_c + fy_s,
            })
        flat = []
        for fx, fy in total:
            flat.extend((fx, fy))
        rx = max((abs(flat[i]) for i in free if i % 2 == 0), default=0.0)
        ry = max((abs(flat[i]) for i in free if i % 2 == 1), default=0.0)
        energy_c = sum(row["stored_energy_J"] for row in concrete)
        energy_s = sum(row["segment_energy_J"] for row in steel)
        global_row = {
            "step": step_index, "u_bar_m": target,
            "free_dofs": len(free), "newton_iterations": 1,
            "predictor_used": False,
            "residual_max_N": max(rx, ry), "residual_x_N": rx,
            "residual_y_N": ry,
            "tangent_condensed_N_per_m": (
                na.EC * t_net * total_area / na.L + na.ES * na.AS / na.L
            ),
            "energy_concrete_J": energy_c, "energy_steel_J": energy_s,
            "energy_total_J": energy_c + energy_s,
            "dissipation_concrete_step_J": 0.0,
            "dissipation_concrete_cum_J": 0.0,
            "dissipation_steel_step_J": 0.0,
            "dissipation_steel_cum_J": 0.0,
            "dissipation_total_step_J": 0.0,
            "dissipation_total_cum_J": 0.0,
            "reaction_fixed_x_N": sum(total[n][0] for n in fixed_x),
            "reaction_driven_x_N": sum(total[n][0] for n in driven_x),
            "reaction_fixed_y_N": sum(total[n][1] for n in fixed_y),
            "reaction_driven_y_N": 0.0,
            "volume_concrete_m3": total_area * t_net,
            "volume_steel_m3": na.AS * na.L,
        }
        steps.append({
            "step": step_index, "u_bar_m": target,
            "free_dofs": len(free), "newton_iterations": 1,
            "predictor_used": False,
            "residual_max_N": max(rx, ry), "residual_x_N": rx,
            "residual_y_N": ry,
            "tangent_condensed_N_per_m":
                global_row["tangent_condensed_N_per_m"],
            "energy_concrete_J": energy_c, "energy_steel_J": energy_s,
            "energy_total_J": energy_c + energy_s,
            "dissipation_concrete_step_J": 0.0,
            "dissipation_concrete_cum_J": 0.0,
            "dissipation_steel_step_J": 0.0,
            "dissipation_steel_cum_J": 0.0,
            "dissipation_total_step_J": 0.0,
            "dissipation_total_cum_J": 0.0,
            "reaction_fixed_x_N": global_row["reaction_fixed_x_N"],
            "reaction_driven_x_N": global_row["reaction_driven_x_N"],
            "reaction_fixed_y_N": global_row["reaction_fixed_y_N"],
            "reaction_driven_y_N": 0.0,
            "volume_concrete_m3": total_area * t_net,
            "volume_steel_m3": na.AS * na.L,
            "concrete": concrete, "steel": steel, "nodes": nodes,
        })
    return {"steps": steps}


def _affine_rectangle_displacements(level):
    mesh = na.get_meshes("rectangle")[level]
    fixed, _driven, _left, _right, bottom_left = na.boundary_conditions(mesh)
    y_bottom = mesh.nodes[bottom_left][1]
    steps = []
    for target in na.LOADS:
        eps = target / na.L
        u = []
        for x, y in mesh.nodes:
            u.extend((eps * x, -na.NU * eps * (y - y_bottom)))
        steps.append(u)
    return steps


def _valid_case(domain, level):
    if domain == "rectangle":
        u_steps = _affine_rectangle_displacements(level)
    else:
        _mesh, _segments, rows = _assemble_stiffness(domain, level)
        u_steps = [_solve_step(rows, _mesh, target) for target in na.LOADS]
    payload = _payload_from_displacements(domain, level, u_steps)
    return payload


def _field(payload, step, table, index, key):
    return payload["steps"][step][table][index][key]


def _set_field(payload, step, table, index, key, value):
    payload["steps"][step][table][index][key] = value


def _failure_categories(report):
    return {failure.get("category") for failure in report.get("failures", [])}


def _failure_fields(report):
    return {failure.get("field") for failure in report.get("failures", [])}


def _condensed_tangent(mesh, rows):
    fixed, driven, _left, _right, _bottom_left = na.boundary_conditions(mesh)
    prescribed = {2 * node + axis for node, axis in fixed}
    prescribed |= {2 * node + axis for node, axis in driven}
    free = [i for i in range(2 * len(mesh.nodes)) if i not in prescribed]
    driven_dofs = [2 * node for node, _axis in driven]
    nfree = len(free)
    a_free = [
        rows[row].get(col, 0.0) for row in free for col in free
    ]
    rhs = [
        sum(rows[row].get(col, 0.0) for col in driven_dofs)
        for row in free
    ]
    x = pilot_dense_solve(a_free, rhs, nfree)
    direct = sum(
        rows[i].get(j, 0.0) for i in driven_dofs for j in driven_dofs
    )
    coupling = sum(rhs[i] * x[i] for i in range(nfree))
    return direct - coupling


def pilot_dense_solve(matrix, rhs, n):
    import pilot

    return pilot._dense_solve(matrix, rhs, n)


def _raw_coupled_stdout(domain, level, payload, mesh, segments, rows):
    import pilot

    lines = [
        "# reinforced coupled T3 concrete + embedded rebar tie: offline fake",
        f"# concrete elastic Ec_Pa {_fmt(na.EC)} nu {_fmt(na.NU)}",
        f"# steel Es_Pa {_fmt(na.ES)} fy_Pa {_fmt(na.FY)} "
        f"H_Pa {_fmt(na.HARDENING)}",
        f"# model thickness_m {_fmt(na.THICKNESS)} "
        f"formulation {na.FORMULATION} nodes {len(mesh.nodes)} "
        f"elements {len(mesh.triangles)} segments {len(segments)} "
        f"bar_As_m2 {_fmt(na.AS)} "
        f"bar_length_m {_fmt(math.fsum(seg.length for seg in segments))}",
    ]
    for i, (x, y) in enumerate(mesh.nodes):
        lines.append(f"# node_coord {i} {_fmt(x)} {_fmt(y)}")
    for e, conn in enumerate(mesh.triangles):
        lines.append(f"# element {e} {conn[0]} {conn[1]} {conn[2]}")
    for seg in segments:
        tri = seg.triangle
        geom = pilot._bar_geometry(
            tri, pilot.Rebar(na.AS, seg.px, seg.py, seg.qx, seg.qy)
        )
        values = [
            tri.x1, tri.y1, tri.x2, tri.y2, tri.x3, tri.y3,
            seg.px, seg.py, seg.qx, seg.qy, seg.length,
        ] + list(geom["b"])
        lines.append(
            "# segment " + str(seg.index) + " "
            + " ".join(str(v) for v in seg.nodes) + " "
            + " ".join(_fmt(v) for v in values)
        )
    lines.append(
        "# concrete_columns " + " ".join(pilot._COUPLED_CONCRETE_COLUMNS)
    )
    lines.append(
        "# steel_columns " + " ".join(pilot._COUPLED_STEEL_COLUMNS)
    )
    lines.append(
        "# node_columns " + " ".join(pilot._COUPLED_NODE_COLUMNS)
    )
    lines.append(
        "# global_columns " + " ".join(pilot._COUPLED_GLOBAL_COLUMNS)
    )
    tangent_condensed = _condensed_tangent(mesh, rows)
    for step_index, step in enumerate(payload["steps"]):
        for row in step["concrete"]:
            concrete_order = [
                "area_m2", "thickness_m", "volume_m3", "exx", "eyy",
                "gxy", "sxx_Pa", "syy_Pa", "sxy_Pa", "damage", "kappa",
                "tangent_Pa", "secant_Pa", "energy_density_J_m3",
                "stored_energy_J",
            ]
            lines.append(
                f"concrete {step_index} {row['element']} "
                + " ".join(_fmt(row[key]) for key in concrete_order)
            )
        for row in step["steel"]:
            steel_order = [
                "length_m", "strain", "steel_stress_Pa", "steel_yield_Pa",
                "steel_plastic_strain", "steel_alpha", "steel_tangent_Pa",
                "steel_dissipation_J_m3", "steel_dissipation_step_J_m3",
                "steel_energy_J_m3",
            ]
            lines.append(
                f"steel {step_index} {row['segment']} "
                + " ".join(_fmt(row[key]) for key in steel_order)
                + f" {row['steel_regime']} "
                + " ".join(_fmt(row[key]) for key in (
                    "axial_force_N", "segment_energy_J",
                    "segment_dissipation_step_J",
                ))
            )
        for row in step["nodes"]:
            node_order = [
                "ux_m", "uy_m", "fx_concrete_N", "fy_concrete_N",
                "fx_steel_N", "fy_steel_N", "fx_total_N", "fy_total_N",
            ]
            lines.append(
                f"node {step_index} {row['node']} "
                + " ".join(_fmt(row[key]) for key in node_order)
            )
        global_order = [
            "u_bar_m", "free_dofs", "newton_iterations", "predictor_used",
            "residual_max_N", "residual_x_N", "residual_y_N",
            "tangent_condensed_N_per_m", "energy_concrete_J",
            "energy_steel_J", "energy_total_J",
            "dissipation_concrete_step_J", "dissipation_concrete_cum_J",
            "dissipation_steel_step_J", "dissipation_steel_cum_J",
            "dissipation_total_step_J", "dissipation_total_cum_J",
            "reaction_fixed_x_N", "reaction_driven_x_N",
            "reaction_fixed_y_N", "reaction_driven_y_N",
            "volume_concrete_m3", "volume_steel_m3",
        ]
        values = []
        for key in global_order:
            if key == "free_dofs":
                values.append(str(step[key]))
            elif key == "newton_iterations":
                values.append(str(step[key]))
            elif key == "predictor_used":
                values.append("1" if step[key] else "0")
            elif key == "tangent_condensed_N_per_m":
                values.append(_fmt(tangent_condensed))
            else:
                values.append(_fmt(step[key]))
        lines.append(f"global {step_index} " + " ".join(values))
    return "\n".join(lines) + "\n"


def _write_fake_binary(directory, outputs_text, *, fail=False,
                       partial="partial fake stdout\n", error_text="fake error\n"):
    script = Path(directory) / "fake_blood.py"
    if fail:
        source = (
            "#!/usr/bin/env python3\n"
            "import sys\n"
            f"sys.stdout.write({partial!r})\n"
            f"sys.stderr.write({error_text!r})\n"
            "raise SystemExit(1)\n"
        )
    else:
        source = (
            "#!/usr/bin/env python3\n"
            "import sys\n"
            f"sys.stdout.write({outputs_text!r})\n"
        )
    script.write_text(source, encoding="utf-8")
    script.chmod(0o755)
    return script


def _write_python_script(directory, name, source):
    script = Path(directory) / name
    script.write_text(source, encoding="utf-8")
    script.chmod(0o755)
    return script


def _write_descendant_blocker(directory, *, prefix=""):
    pid_file = Path(directory) / "solver.pid"
    child_pid_file = Path(directory) / "descendant.pid"
    marker = Path(directory) / "started.marker"
    source = (
        "#!/usr/bin/env python3\n"
        "import os, signal, subprocess, sys, time\n"
        f"sys.stdout.write({prefix!r})\n"
        "sys.stdout.flush()\n"
        f"open({str(marker)!r}, 'w').write('started')\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "child = subprocess.Popen([\n"
        "    sys.executable, '-c',\n"
        "    'import signal,time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)'\n"
        "])\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(120)\n"
    )
    return (
        _write_python_script(directory, "blocker.py", source),
        pid_file, child_pid_file, marker,
    )


def _probe_private_lock(lock_path):
    """Independent process tries the private flock; True means acquired."""
    code = (
        "import fcntl, sys\n"
        "stream = open(sys.argv[1], 'a+b')\n"
        "try:\n"
        "    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "except BlockingIOError:\n"
        "    sys.exit(1)\n"
        "sys.exit(0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(lock_path)],
        capture_output=True, text=True, timeout=5.0, check=False,
    )
    return result.returncode == 0


def _minimal_plan():
    return {
        "schema_version": na.SCHEMA_VERSION,
        "scope": "isolated fake pilot lock test",
        "criteria": dict(na.CRITERIA),
        "cases": [{
            "key": "trapezoid|L0",
            "domain": "trapezoid",
            "level": 0,
        }],
        "memory_budget": na._local_memory_budget(431, 384, 1314),
    }


def _write_fake_pilot_script(directory):
    source = (
        "#!/usr/bin/env python3\n"
        "import fcntl, json, sys, types\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(HERE)!r})\n"
        "import nonaffine as na\n"
        "plan = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        "out_path = Path(sys.argv[2])\n"
        "lock_path = Path(sys.argv[3])\n"
        "binary = Path(sys.argv[4])\n"
        "class FakePreflightError(RuntimeError):\n"
        "    pass\n"
        "class FakeLock:\n"
        "    def __init__(self, path):\n"
        "        self.path = Path(path)\n"
        "        self._stream = None\n"
        "    def __enter__(self):\n"
        "        self._stream = open(self.path, 'a+b')\n"
        "        try:\n"
        "            fcntl.flock(self._stream.fileno(),\n"
        "                        fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "        except BlockingIOError:\n"
        "            self._stream.close()\n"
        "            self._stream = None\n"
        "            raise FakePreflightError('busy')\n"
        "        return self\n"
        "    def __exit__(self, exc_type, exc, tb):\n"
        "        try:\n"
        "            if self._stream is not None:\n"
        "                fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)\n"
        "        finally:\n"
        "            if self._stream is not None:\n"
        "                self._stream.close()\n"
        "                self._stream = None\n"
        "        return False\n"
        "def estimate_required_bytes(a, b, c):\n"
        "    return na._local_memory_budget(a, b, c)\n"
        "guards = types.SimpleNamespace(\n"
        "    HeavyLock=FakeLock, PreflightError=FakePreflightError,\n"
        "    MIN_AVAILABLE_BYTES=4 * 1024 ** 3, LOCK_PATH=lock_path,\n"
        "    estimate_required_bytes=estimate_required_bytes,\n"
        "    preflight_memory=None, _loaded_sha256=None)\n"
        "def preflight(required_bytes, *, min_available_bytes):\n"
        "    return {'margin_ok': True, 'required_bytes': required_bytes}\n"
        "report = na.execute_plan(\n"
        "    plan, binary, 10.0, out_path, guards=guards,\n"
        "    lock_path=lock_path, preflight_fn=preflight)\n"
        "sys.exit(0 if report.get('stopped', {}).get('reason') in "
        "('signal', 'cleanup') or report.get('passed') else 1)\n"
    )
    return _write_python_script(directory, "fake_pilot.py", source)


def _wait_for_file(path, timeout=3.0):
    path = Path(path)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if path.is_file() and path.read_text(encoding="utf-8").strip():
                return True
        except OSError:
            pass
        time.sleep(0.01)
    return False


def _pid_exists(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_gone(pid, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_exists(pid):
            return True
        time.sleep(0.01)
    return not _pid_exists(pid)


class FakePreflightError(RuntimeError):
    pass


class FakeHeavyLock:
    def __init__(self, path):
        self.path = Path(path)
        self._stream = None

    def __enter__(self):
        self._stream = open(self.path, "a+b")
        try:
            fcntl.flock(
                self._stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
            )
        except BlockingIOError as error:
            self._stream.close()
            self._stream = None
            raise FakePreflightError(f"fake lock busy: {self.path}") from error
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self._stream is not None:
                fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)
        finally:
            if self._stream is not None:
                self._stream.close()
                self._stream = None
        return False


def _fake_guards(lock_path, estimate_calls=None, required_override=None):
    def estimate_required_bytes(max_free_dofs, max_elements,
                                max_output_records):
        if estimate_calls is not None:
            estimate_calls.append(
                (max_free_dofs, max_elements, max_output_records)
            )
        budget = na._local_memory_budget(
            max_free_dofs, max_elements, max_output_records
        )
        if required_override is not None:
            budget = dict(budget)
            budget["required_bytes"] = int(required_override)
            budget["required_MiB"] = (
                int(required_override) / (1024 ** 2)
            )
        return budget

    return types.SimpleNamespace(
        HeavyLock=FakeHeavyLock,
        PreflightError=FakePreflightError,
        MIN_AVAILABLE_BYTES=4 * 1024 ** 3,
        LOCK_PATH=Path(lock_path),
        preflight_memory=None,
        estimate_required_bytes=estimate_required_bytes,
        _loaded_sha256=None,
    )


class NonAffineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payloads = {}
        cls.case_reports = {}
        for domain in na.DOMAINS:
            for level in na.LEVELS:
                payload = _valid_case(domain, level)
                cls.payloads[(domain, level)] = payload
                cls.case_reports[(domain, level)] = na.evaluate_case(
                    domain, level, payload
                )

    # ---- positive synthetic checks ----
    def test_mesh_counts_nesting_convexity_and_diagonal(self):
        for domain in na.DOMAINS:
            meshes = na.get_meshes(domain)
            for level, expected in na.EXPECTED_COUNTS.items():
                mesh = meshes[level]
                self.assertEqual(len(mesh.nodes), expected[0])
                self.assertEqual(len(mesh.triangles), expected[1])
                self.assertLessEqual(len(mesh.triangles), 2 * len(mesh.nodes))
                report = na.geometry_report(domain, level)
                self.assertTrue(
                    report["passed"],
                    (domain, level, report["failures"][:3]),
                )
            for level in (1, 2):
                fine = meshes[level]
                coarse = meshes[level - 1]
                self.assertEqual(
                    fine.nodes[:len(coarse.nodes)], coarse.nodes
                )
                self.assertEqual(
                    len(fine.triangles), 4 * len(coarse.triangles)
                )
        # Fixed diagonal n00--n11 in every initial cell.
        mesh = na.get_meshes("trapezoid")[0]
        stride = na.INITIAL_NX + 1
        cell_diagonals = 0
        for iy in range(na.INITIAL_NY):
            for ix in range(na.INITIAL_NX):
                n00 = iy * stride + ix
                n11 = n00 + stride + 1
                found = [
                    tri for tri in mesh.triangles
                    if n00 in tri and n11 in tri
                ]
                self.assertEqual(len(found), 2)
                cell_diagonals += 1
        self.assertEqual(cell_diagonals, 12)
        self.assertAlmostEqual(
            na._domain_area("trapezoid"), na.L * 0.13, places=15
        )
        self.assertAlmostEqual(
            na._domain_area("rectangle"), na.L * na.RECT_WIDTH, places=15
        )

    def test_steel_partition_and_uniform_thickness(self):
        for domain in na.DOMAINS:
            for level in na.LEVELS:
                report = na.partition_report(domain, level)
                self.assertTrue(
                    report["passed"],
                    (domain, level, report["failures"][:3]),
                )
                self.assertAlmostEqual(
                    report["details"]["total_length_m"], na.L, places=12
                )
                self.assertEqual(
                    report["details"]["segments"],
                    na.EXPECTED_COUNTS[level][2],
                )
                mesh = na.get_meshes(domain)[level]
                clearance = min(
                    abs(y - na.BAR_Y) for _x, y in mesh.nodes
                )
                self.assertGreater(clearance, na.BAR_CLEARANCE_MIN_M)
                self.assertAlmostEqual(clearance, 0.00317, places=12)
                form = na.formulation_report(domain, level)
                self.assertTrue(form["passed"], form["failures"][:3])
                self.assertGreater(
                    form["details"]["uniform_thickness_m"], 0.0
                )
                self.assertAlmostEqual(
                    form["details"]["concrete_volume_m3"]
                    + form["details"]["steel_volume_m3"],
                    form["details"]["gross_volume_m3"],
                    places=12,
                )
                # Uniform thickness applies to every element in the payload.
                thicknesses = {
                    row["thickness_m"]
                    for row in self.payloads[(domain, level)]["steps"][1][
                        "concrete"
                    ]
                }
                self.assertEqual(len(thicknesses), 1)

    def test_boundary_conditions_and_free_dof_counts(self):
        for domain in na.DOMAINS:
            for level in na.LEVELS:
                mesh = na.get_meshes(domain)[level]
                fixed, driven, left, right, bottom_left = (
                    na.boundary_conditions(mesh)
                )
                self.assertEqual(len(left), 2 * (2 ** level) + 1)
                self.assertEqual(len(right), 2 * (2 ** level) + 1)
                self.assertEqual(
                    sum(1 for node, axis in fixed if axis == 1), 1
                )
                self.assertEqual(
                    (bottom_left, 1) in fixed, True
                )
                self.assertEqual(
                    all(axis == 0 for _node, axis in driven), True
                )
                self.assertEqual(
                    2 * len(mesh.nodes) - len(fixed) - len(driven),
                    na.EXPECTED_COUNTS[level][3],
                )

    def test_positive_all_six_payloads_and_nonaffinity_metrics(self):
        for domain in na.DOMAINS:
            for level in na.LEVELS:
                report = self.case_reports[(domain, level)]
                self.assertTrue(
                    report["passed"],
                    (domain, level, report["failures"][:5]),
                )
                self.assertGreater(report["stored_energy_J"], 0.0)
                if domain == "trapezoid":
                    self.assertGreaterEqual(
                        report["nonaffinity"], na.NONAFFINITY_MIN
                    )
                else:
                    self.assertLessEqual(
                        report["nonaffinity"], na.AFFINE_NONAFFINITY_MAX
                    )

    def test_positive_study_monotone_and_energy_identity(self):
        reports = [
            self.case_reports[(domain, level)]
            for domain in na.DOMAINS for level in na.LEVELS
        ]
        study = na.evaluate_study(reports)
        self.assertTrue(study["passed"], study["failures"][:5])
        energies = study["details"]["domains"]["trapezoid"][
            "stored_energy_J"
        ]
        self.assertGreater(energies[0], energies[1])
        self.assertGreater(energies[1], energies[2])
        self.assertGreater(
            study["details"]["domains"]["trapezoid"][
                "total_energy_decrease_J"
            ],
            na.ENERGY_DECREASE_MIN_J,
        )
        for pair_name, pair in study["details"]["pairs"].items():
            self.assertLessEqual(
                abs(pair["difference_J"]),
                max(
                    na.ENERGY_IDENTITY_ABS_J,
                    na.ENERGY_IDENTITY_REL * max(
                        abs(pair["Q_J"]), abs(pair["I_total_J"])
                    ),
                ),
                pair_name,
            )

    def test_plan_dry_run_contract_and_dependency(self):
        plan = na.build_plan()
        self.assertEqual(len(plan["cases"]), 6)
        self.assertEqual(
            [case["key"] for case in plan["cases"]],
            ["trapezoid|L0", "trapezoid|L1", "trapezoid|L2",
             "rectangle|L0", "rectangle|L1", "rectangle|L2"],
        )
        self.assertTrue(all(
            case["precheck"]["geometry_passed"]
            and case["precheck"]["partition_passed"]
            and case["precheck"]["formulation_passed"]
            for case in plan["cases"]
        ))
        self.assertEqual(plan["minimum_available_bytes"], 4 * 1024 ** 3)
        self.assertLess(plan["memory_budget"]["required_bytes"], 4 * 1024 ** 3)
        dependency = plan["preflight_dependency"]
        self.assertEqual(dependency["commit"], "af585a6")
        self.assertEqual(
            dependency["path"],
            "reinforced/validation/tie2d_refinement/preflight.py",
        )
        self.assertTrue(dependency["required_at_execution"])
        self.assertNotIn("results", plan)
        self.assertEqual(plan["criteria"]["formulation"], na.FORMULATION)
        self.assertEqual(plan["criteria"]["bar_y_m"], 0.00317)
        self.assertEqual(plan["criteria"]["right_disp_m"], 40e-6)
        output = subprocess.run(
            [sys.executable, "-I", str(HERE / "nonaffine.py"), "--dry-run"],
            cwd=str(na.REPO_ROOT), capture_output=True, text=True, timeout=60,
            check=False, env={**os.environ, "TMPDIR": tempfile.gettempdir()},
        )
        self.assertEqual(output.returncode, 0, output.stderr)
        parsed = json.loads(output.stdout)
        self.assertEqual(parsed["cases"], plan["cases"])

    # ---- mutations ----
    def test_schema_and_nonfinite_mutations_rejected(self):
        base = copy.deepcopy(self.payloads[("trapezoid", 0)])
        mutations = []

        def drop_key(payload):
            del payload["steps"][1]["nodes"][0]["ux_m"]

        def nan_value(payload):
            payload["steps"][1]["nodes"][0]["ux_m"] = float("nan")

        def inf_value(payload):
            payload["steps"][1]["concrete"][0]["sxx_Pa"] = float("inf")

        def bool_value(payload):
            payload["steps"][1]["nodes"][0]["ux_m"] = True

        def wrong_step_order(payload):
            payload["steps"][1]["step"] = 0

        def wrong_free_dofs(payload):
            payload["steps"][1]["free_dofs"] = 1

        def wrong_regime_type(payload):
            payload["steps"][1]["steel"][0]["steel_regime"] = 5

        mutations = [drop_key, nan_value, inf_value, bool_value,
                     wrong_step_order, wrong_free_dofs, wrong_regime_type]
        for mutate in mutations:
            payload = copy.deepcopy(base)
            mutate(payload)
            report = na.evaluate_case("trapezoid", 0, payload)
            self.assertFalse(report["passed"], mutate.__name__)
            self.assertIn("schema", _failure_categories(report),
                          mutate.__name__)

    def test_geometry_mutations_rejected(self):
        mesh = na.get_meshes("trapezoid")[0]
        # Missing triangle (also breaks count and area).
        bad = dataclasses.replace(mesh, triangles=mesh.triangles[:-1])
        report = na.geometry_report("trapezoid", 0, mesh=bad)
        self.assertFalse(report["passed"])
        self.assertIn("geometry", _failure_categories(report))
        # Move a node onto the bar line: vertex coincides with bar.
        nodes = list(mesh.nodes)
        nodes[0] = (nodes[0][0], na.BAR_Y)
        bad = dataclasses.replace(mesh, nodes=tuple(nodes))
        report = na.geometry_report("trapezoid", 0, mesh=bad)
        self.assertFalse(report["passed"])
        self.assertIn("geometry", _failure_categories(report))
        # Duplicate node coordinate.
        nodes = list(mesh.nodes)
        nodes[1] = nodes[0]
        bad = dataclasses.replace(mesh, nodes=tuple(nodes))
        report = na.geometry_report("trapezoid", 0, mesh=bad)
        self.assertFalse(report["passed"])
        self.assertIn("geometry", _failure_categories(report))
        # Flip one triangle orientation.
        triangles = list(mesh.triangles)
        a, b, c = triangles[0]
        triangles[0] = (a, c, b)
        bad = dataclasses.replace(mesh, triangles=tuple(triangles))
        report = na.geometry_report("trapezoid", 0, mesh=bad)
        self.assertFalse(report["passed"])
        self.assertIn("geometry", _failure_categories(report))
        # Move a node outside the domain.
        nodes = list(mesh.nodes)
        x, y = nodes[-1]
        nodes[-1] = (x, y + 1.0)
        bad = dataclasses.replace(mesh, nodes=tuple(nodes))
        report = na.geometry_report("trapezoid", 0, mesh=bad)
        self.assertFalse(report["passed"])
        self.assertIn("geometry", _failure_categories(report))

    def test_partition_mutations_rejected(self):
        segments = list(na.get_segments("trapezoid", 0))
        # Gap/overlap by moving one segment start.
        bad = list(segments)
        bad[1] = dataclasses.replace(
            segments[1], px=segments[1].px + 1e-4,
            qx=segments[1].qx + 1e-4,
        )
        report = na.partition_report("trapezoid", 0, segments=bad)
        self.assertFalse(report["passed"])
        self.assertIn("partition", _failure_categories(report))
        # Wrong bar ordinate.
        bad = list(segments)
        bad[0] = dataclasses.replace(
            segments[0], py=na.BAR_Y + 1e-3, qy=na.BAR_Y + 1e-3
        )
        report = na.partition_report("trapezoid", 0, segments=bad)
        self.assertFalse(report["passed"])
        self.assertIn("partition", _failure_categories(report))
        # Wrong length claim.
        bad = list(segments)
        bad[0] = dataclasses.replace(
            segments[0], length=segments[0].length * 1.1
        )
        report = na.partition_report("trapezoid", 0, segments=bad)
        self.assertFalse(report["passed"])
        self.assertIn("partition", _failure_categories(report))

    def test_affine_control_mutations_rejected(self):
        base = copy.deepcopy(self.payloads[("rectangle", 0)])
        payload = copy.deepcopy(base)
        payload["steps"][1]["nodes"][1]["ux_m"] += 1e-9
        report = na.evaluate_case("rectangle", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("affine", _failure_categories(report))
        payload = copy.deepcopy(base)
        payload["steps"][1]["nodes"][2]["uy_m"] += 1e-9
        report = na.evaluate_case("rectangle", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("affine", _failure_categories(report))
        # A non-affine field inside the rectangle control is rejected.
        payload = copy.deepcopy(base)
        for row in payload["steps"][1]["nodes"]:
            if row["node"] in (1, 2):
                row["uy_m"] += 1e-4
        report = na.evaluate_case("rectangle", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("affine", _failure_categories(report))

    def test_nonaffinity_mutation_rejected(self):
        base = copy.deepcopy(self.payloads[("trapezoid", 0)])
        payload = copy.deepcopy(base)
        # Replace loaded nodal field by a constant-strain affine field.
        mesh = na.get_meshes("trapezoid")[0]
        eps = na.LOADS[1] / na.L
        for row in payload["steps"][1]["nodes"]:
            x, y = mesh.nodes[row["node"]]
            row["ux_m"] = eps * x
            row["uy_m"] = 0.0
        report = na.evaluate_case("trapezoid", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("nonaffinity", _failure_categories(report))

    def test_equilibrium_force_and_reaction_mutations_rejected(self):
        base = copy.deepcopy(self.payloads[("trapezoid", 0)])
        # Non-equilibrium free displacement (fields left consistent enough
        # to reach the independent residual check).
        payload = copy.deepcopy(base)
        payload["steps"][1]["nodes"][3]["uy_m"] += 1e-6
        report = na.evaluate_case("trapezoid", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("equilibrium", _failure_categories(report))
        # Falsified free residual.
        payload = copy.deepcopy(base)
        payload["steps"][1]["residual_max_N"] += 1e-3
        report = na.evaluate_case("trapezoid", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("equilibrium", _failure_categories(report))
        # Falsified reaction sum.
        payload = copy.deepcopy(base)
        payload["steps"][1]["reaction_driven_x_N"] += 1.0
        report = na.evaluate_case("trapezoid", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("equilibrium", _failure_categories(report))
        # Falsified nodal force.
        payload = copy.deepcopy(base)
        payload["steps"][1]["nodes"][1]["fx_concrete_N"] += 1e-3
        payload["steps"][1]["nodes"][1]["fx_total_N"] += 1e-3
        report = na.evaluate_case("trapezoid", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("force", _failure_categories(report))
        # Falsified concrete stress.
        payload = copy.deepcopy(base)
        payload["steps"][1]["concrete"][0]["sxx_Pa"] *= 1.001
        report = na.evaluate_case("trapezoid", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("force", _failure_categories(report))

    def test_work_energy_and_plasticity_mutations_rejected(self):
        base = copy.deepcopy(self.payloads[("trapezoid", 0)])
        # Global energy mismatch.
        payload = copy.deepcopy(base)
        payload["steps"][1]["energy_total_J"] *= 1.01
        report = na.evaluate_case("trapezoid", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("energy", _failure_categories(report))
        # Concrete stored energy mismatch.
        payload = copy.deepcopy(base)
        payload["steps"][1]["concrete"][2]["stored_energy_J"] *= 1.01
        report = na.evaluate_case("trapezoid", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("energy", _failure_categories(report))
        # Steel energy mismatch.
        payload = copy.deepcopy(base)
        payload["steps"][1]["steel"][3]["segment_energy_J"] *= 1.01
        report = na.evaluate_case("trapezoid", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("energy", _failure_categories(report))
        # Concrete damage/kappa nonzero.
        payload = copy.deepcopy(base)
        payload["steps"][1]["concrete"][0]["damage"] = 1e-6
        report = na.evaluate_case("trapezoid", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("plasticity", _failure_categories(report))
        payload = copy.deepcopy(base)
        payload["steps"][1]["concrete"][0]["kappa"] = 1e-6
        report = na.evaluate_case("trapezoid", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("plasticity", _failure_categories(report))
        # Steel elastic regime, plastic strain, alpha, dissipation.
        for key, value in (
            ("steel_regime", "plastic"),
            ("steel_plastic_strain", 1e-6),
            ("steel_alpha", 1e-6),
            ("steel_dissipation_J_m3", 1e-2),
        ):
            payload = copy.deepcopy(base)
            payload["steps"][1]["steel"][2][key] = value
            report = na.evaluate_case("trapezoid", 0, payload)
            self.assertFalse(report["passed"], key)
            self.assertIn("plasticity", _failure_categories(report), key)
        # Non-zero global dissipation.
        payload = copy.deepcopy(base)
        payload["steps"][1]["dissipation_total_step_J"] = 1e-6
        report = na.evaluate_case("trapezoid", 0, payload)
        self.assertFalse(report["passed"])
        self.assertIn("plasticity", _failure_categories(report))
        # Work inequality: rebuild from a non-equilibrium displacement.
        mesh, segments, rows = _assemble_stiffness("trapezoid", 0)
        u_steps = [
            _solve_step(rows, mesh, target) for target in na.LOADS
        ]
        u_steps[1][3] += 1e-4
        bad_payload = _payload_from_displacements(
            "trapezoid", 0, u_steps
        )
        report = na.evaluate_case("trapezoid", 0, bad_payload)
        self.assertFalse(report["passed"])
        categories = _failure_categories(report)
        self.assertTrue("equilibrium" in categories or "work" in categories)

    def test_energy_monotonic_and_identity_mutations_rejected(self):
        def reports():
            return [
                copy.deepcopy(self.case_reports[(domain, level)])
                for domain in na.DOMAINS for level in na.LEVELS
            ]

        # Energy increase from coarse to fine.
        items = reports()
        for report in items:
            if report["key"] == "trapezoid|L2":
                report["stored_energy_J"] = (
                    next(r["stored_energy_J"] for r in items
                         if r["key"] == "trapezoid|L1") * 1.001
                )
        study = na.evaluate_study(items)
        self.assertFalse(study["passed"])
        self.assertTrue(any(
            "trapezoid.L2_le_L1" in str(failure.get("field"))
            for failure in study["failures"]
        ))

        # Identity mismatch by falsifying energy without changing strains.
        items = reports()
        for report in items:
            if report["key"] == "trapezoid|L1":
                report["stored_energy_J"] += 1e-5
        study = na.evaluate_study(items)
        self.assertFalse(study["passed"])
        self.assertTrue(any(
            "identity" in str(failure.get("field"))
            for failure in study["failures"]
        ))

        # Identity mismatch by altering the fine displacement field.
        items = reports()
        for report in items:
            if report["key"] == "trapezoid|L2":
                report["final_displacements"] = [
                    value * 1.02 for value in report["final_displacements"]
                ]
        study = na.evaluate_study(items)
        self.assertFalse(study["passed"])
        self.assertTrue(any(
            "identity" in str(failure.get("field"))
            for failure in study["failures"]
        ))

        # Rectangular control levels must share the same affine energy.
        items = reports()
        for report in items:
            if report["key"] == "rectangle|L2":
                report["stored_energy_J"] *= 1.01
        study = na.evaluate_study(items)
        self.assertFalse(study["passed"])
        self.assertTrue(any(
            "rectangle" in str(failure.get("field"))
            for failure in study["failures"]
        ))

        # Missing case and failed case are rejected.
        items = [r for r in reports() if r["key"] != "rectangle|L2"]
        study = na.evaluate_study(items)
        self.assertFalse(study["passed"])
        items = reports()
        for report in items:
            if report["key"] == "trapezoid|L1":
                report["passed"] = False
        study = na.evaluate_study(items)
        self.assertFalse(study["passed"])

    # ---- fake binary / fake lock execution ----
    def test_fake_binary_run_case_and_criterion_failure(self):
        domain, level = "rectangle", 0
        mesh, segments, rows = _assemble_stiffness(domain, level)
        u_steps = _affine_rectangle_displacements(level)
        payload = _payload_from_displacements(domain, level, u_steps)
        text = _raw_coupled_stdout(domain, level, payload, mesh, segments,
                                   rows)
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            binary = _write_fake_binary(temp, text)
            case = {"key": na.case_key(domain, level), "domain": domain,
                    "level": level}
            report = na.run_case(case, binary, 30.0)
            self.assertTrue(report["passed"], report["failures"][:3])
            self.assertEqual(report["solver_returncode"], 0)
            self.assertEqual(report["stdout"], text)
            self.assertEqual(
                report["stdout_sha256"],
                hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
            self.assertEqual(
                report["input_sha256"],
                hashlib.sha256(
                    na.pilot.format_coupled_model(
                        na.get_model_bundle(domain, level)[0], na.LOADS
                    ).encode("utf-8")
                ).hexdigest(),
            )
            # Mutate raw concrete stress: pilot parser catches solver output
            # and preserves stdout/stderr evidence.
            lines = text.splitlines()
            changed = False
            for i, line in enumerate(lines):
                fields = line.split()
                if len(fields) == 18 and fields[0] == "concrete" \
                        and fields[1] == "1" and fields[2] == "0":
                    fields[9] = _fmt(float(fields[9]) * 1.05)
                    lines[i] = " ".join(fields)
                    changed = True
                    break
            self.assertTrue(changed)
            bad_text = "\n".join(lines) + "\n"
            bad_binary = _write_fake_binary(temp, bad_text)
            with self.assertRaises(na.RunError) as caught:
                na.run_case(case, bad_binary, 30.0)
            self.assertIn("# reinforced coupled T3 concrete", caught.exception.stdout)
            self.assertEqual(caught.exception.returncode, 0)
            self.assertEqual(
                caught.exception.stdout_sha256,
                hashlib.sha256(
                    caught.exception.stdout.encode("utf-8")
                ).hexdigest(),
            )
            self.assertEqual(
                caught.exception.input_sha256,
                report["input_sha256"],
            )

    def test_fake_binary_failure_and_timeout_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            binary = _write_fake_binary(
                temp, "", fail=True, partial="partial stdout\n",
                error_text="simulated failure\n",
            )
            case = {"key": "trapezoid|L0", "domain": "trapezoid", "level": 0}
            with self.assertRaises(na.RunError) as caught:
                na.run_case(case, binary, 30.0)
            self.assertEqual(caught.exception.returncode, 1)
            self.assertIn("partial stdout", caught.exception.stdout)
            self.assertIn("simulated failure", caught.exception.stderr)

    def test_execute_plan_fake_lock_preflight_reservation_and_study(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            lock_path = temp / "fake-heavy.lock"
            plan = na.build_plan()
            estimate_calls = []
            override = plan["memory_budget"]["required_bytes"] + 12345
            guards = _fake_guards(
                lock_path, estimate_calls=estimate_calls,
                required_override=override,
            )
            calls = []
            runner_calls = []

            def fake_preflight(required_bytes, *, min_available_bytes):
                calls.append((required_bytes, min_available_bytes))
                return {"required_bytes": required_bytes,
                        "min_available_bytes": min_available_bytes,
                        "margin_ok": True}

            def fake_runner(case, binary, timeout):
                runner_calls.append(case["key"])
                report = copy.deepcopy(
                    self.case_reports[(case["domain"], case["level"])]
                )
                report["solver_returncode"] = 0
                return report

            binary = _write_fake_binary(temp, "# unused\n")
            out_path = temp / "report.json"
            report = na.execute_plan(
                plan, binary, 30.0, out_path, guards=guards,
                runner=fake_runner, lock_path=lock_path,
                preflight_fn=fake_preflight,
            )
            self.assertTrue(report["complete"])
            self.assertTrue(report["passed"], report.get("study", {}).get("failures", [])[:3])
            self.assertEqual(len(estimate_calls), 1)
            self.assertEqual(report["memory_budget"]["required_bytes"], override)
            self.assertEqual(len(calls), 6)
            self.assertTrue(all(call[0] == override for call in calls))
            self.assertTrue(all(call[1] == 4 * 1024 ** 3 for call in calls))
            self.assertEqual(len(runner_calls), 6)
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved, report)
            self.assertEqual(
                report["binary_sha256"],
                hashlib.sha256(binary.read_bytes()).hexdigest(),
            )
            provenance = report["provenance"]
            self.assertEqual(len(provenance["pilot_sha256"]), 64)
            self.assertEqual(len(provenance["nonaffine_sha256"]), 64)
            self.assertIn("git_state", provenance)
            self.assertEqual(
                provenance["preflight_expected_sha256"],
                na.GUARD_PREFLIGHT_SHA256,
            )
            self.assertTrue(report["binary_verified_under_lock"])

    def test_execute_plan_refusals_and_preflight_block_preserves_first_case(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            lock_path = temp / "fake-heavy.lock"
            guards = _fake_guards(lock_path)
            binary = _write_fake_binary(temp, "# unused\n")
            plan = na.build_plan()
            calls = []

            def fake_preflight(required_bytes, *, min_available_bytes):
                calls.append(1)
                return {"margin_ok": True}

            # Missing out, missing parent, existing output, missing binary.
            with self.assertRaises(FakePreflightError):
                na.execute_plan(plan, binary, 30.0, None, guards=guards,
                                runner=lambda *a: None, lock_path=lock_path,
                                preflight_fn=fake_preflight)
            with self.assertRaises(FakePreflightError):
                na.execute_plan(plan, binary, 30.0, temp / "missing" / "r.json",
                                guards=guards, runner=lambda *a: None,
                                lock_path=lock_path,
                                preflight_fn=fake_preflight)
            existing = temp / "existing.json"
            existing.write_text("keep me", encoding="utf-8")
            with self.assertRaises(FakePreflightError):
                na.execute_plan(plan, binary, 30.0, existing, guards=guards,
                                runner=lambda *a: None, lock_path=lock_path,
                                preflight_fn=fake_preflight)
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep me")
            with self.assertRaises(FakePreflightError):
                na.execute_plan(plan, temp / "absent-binary", 30.0,
                                temp / "new.json", guards=guards,
                                runner=lambda *a: None, lock_path=lock_path,
                                preflight_fn=fake_preflight)
            self.assertEqual(calls, [])

            # Second case blocked by preflight; first case preserved.
            runner_calls = []

            def fake_runner(case, binary_path, timeout):
                runner_calls.append(case["key"])
                report = copy.deepcopy(
                    self.case_reports[(case["domain"], case["level"])]
                )
                report["solver_returncode"] = 0
                return report

            def blocking_preflight(required_bytes, *, min_available_bytes):
                calls.append(1)
                if len(calls) == 2:
                    raise FakePreflightError("simulated memory refusal")
                return {"margin_ok": True}

            out_path = temp / "blocked.json"
            blocked_report = na.execute_plan(
                plan, binary, 30.0, out_path, guards=guards,
                runner=fake_runner, lock_path=lock_path,
                preflight_fn=blocking_preflight,
            )
            self.assertEqual(runner_calls, ["trapezoid|L0"])
            self.assertFalse(blocked_report["complete"])
            self.assertFalse(blocked_report["passed"])
            self.assertEqual(len(blocked_report["cases"]), 2)
            self.assertTrue(blocked_report["cases"][0]["passed"])
            self.assertEqual(blocked_report["cases"][1]["failures"][0]["category"],
                             "preflight")
            self.assertEqual(blocked_report["stopped"]["case"],
                             "trapezoid|L1")
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved, blocked_report)

    def _raw_rectangle_fixture(self):
        domain, level = "rectangle", 0
        mesh, segments, rows = _assemble_stiffness(domain, level)
        payload = _payload_from_displacements(
            domain, level, _affine_rectangle_displacements(level)
        )
        text = _raw_coupled_stdout(domain, level, payload, mesh, segments,
                                   rows)
        model = na.get_model_bundle(domain, level)[0]
        return domain, level, mesh, segments, payload, text, model

    @staticmethod
    def _mutate_raw_line(text, predicate, changes):
        lines = text.splitlines()
        for i, line in enumerate(lines):
            fields = line.split()
            if predicate(fields):
                for index, transform in changes.items():
                    fields[index] = _fmt(transform(float(fields[index])))
                lines[i] = " ".join(fields)
                return "\n".join(lines) + "\n"
        raise AssertionError("raw line not found")

    def test_raw_stdout_mutations_between_thresholds_rejected(self):
        (domain, level, _mesh, segments, payload, text,
         model) = self._raw_rectangle_fixture()
        loads = tuple(na.LOADS)
        na.pilot._parse_coupled_output(text, model, loads, segments)
        case = {"key": na.case_key(domain, level), "domain": domain,
                "level": level}
        concrete = (lambda f: len(f) == 18 and f[0] == "concrete"
                    and f[1] == "1" and f[2] == "0")
        steel = (lambda f: len(f) == 17 and f[0] == "steel"
                 and f[1] == "1" and f[2] == "0")
        glob = (lambda f: len(f) == 25 and f[0] == "global"
                and f[1] == "1")
        nodes_step = payload["steps"][1]["nodes"]
        force_node = max(
            range(len(nodes_step)),
            key=lambda i: abs(nodes_step[i]["fx_total_N"]),
        )
        node = (lambda f: len(f) == 11 and f[0] == "node"
                and f[1] == "1" and f[2] == str(force_node))
        factor = lambda value: value * (1.0 + 5e-9)
        mutations = (
            ("concrete_sxx", "force", concrete, {9: factor}),
            ("concrete_energy_density", "energy", concrete, {16: factor}),
            ("steel_stress", "force", steel, {5: factor}),
            ("global_energy_concrete", "energy", glob, {10: factor}),
            ("global_energy_steel", "energy", glob, {11: factor}),
            ("global_energy_total", "energy", glob, {12: factor}),
            ("global_reaction_driven", "equilibrium", glob, {20: factor}),
            ("global_residual_max", "equilibrium", glob,
             {6: lambda v: v + 5e-8}),
            ("node_force", "force", node, {5: factor, 9: factor}),
        )
        for label, category, predicate, changes in mutations:
            with self.subTest(mutation=label):
                mutated = self._mutate_raw_line(
                    text, predicate, changes
                )
                # The mutation stays within pilot._parse_coupled_output's
                # looser 1e-8/1e-7 tolerances but exceeds our strict criteria.
                na.pilot._parse_coupled_output(
                    mutated, model, loads, segments
                )
                with tempfile.TemporaryDirectory() as temporary:
                    binary = _write_fake_binary(Path(temporary), mutated)
                    report = na.run_case(case, binary, 30.0)
                self.assertFalse(report["passed"])
                self.assertIn(category, _failure_categories(report))
                self.assertEqual(report["stdout"], mutated)
                self.assertEqual(
                    report["stdout_sha256"],
                    hashlib.sha256(mutated.encode("utf-8")).hexdigest(),
                )
                self.assertEqual(
                    report["input_sha256"],
                    hashlib.sha256(
                        na.pilot.format_coupled_model(model, na.LOADS)
                        .encode("utf-8")
                    ).hexdigest(),
                )

    def test_raw_stdout_nonfinite_rejected_with_raw_evidence(self):
        (domain, level, _mesh, _segments, _payload, text,
         _model) = self._raw_rectangle_fixture()
        concrete = (lambda f: len(f) == 18 and f[0] == "concrete"
                    and f[1] == "1" and f[2] == "0")
        mutated = self._mutate_raw_line(
            text, concrete, {9: lambda _v: float("nan")}
        )
        with tempfile.TemporaryDirectory() as temporary:
            binary = _write_fake_binary(Path(temporary), mutated)
            case = {"key": na.case_key(domain, level), "domain": domain,
                    "level": level}
            with self.assertRaises(na.RunError) as caught:
                na.run_case(case, binary, 30.0)
        exc = caught.exception
        self.assertEqual(exc.stdout, mutated)
        self.assertEqual(
            exc.stdout_sha256,
            hashlib.sha256(mutated.encode("utf-8")).hexdigest(),
        )
        self.assertIsNotNone(exc.input_sha256)

    def test_prepare_before_preflight_immediately_before_popen(self):
        (domain, level, _mesh, _segments, _payload, text,
         model) = self._raw_rectangle_fixture()
        case = {"key": na.case_key(domain, level), "domain": domain,
                "level": level}
        events = []
        original_format = na.pilot.format_coupled_model
        original_popen = na.subprocess.Popen

        def format_wrapper(*args, **kwargs):
            events.append("prepare")
            return original_format(*args, **kwargs)

        def preflight_check():
            events.append("preflight")
            return {"margin_ok": True}

        def popen_wrapper(*args, **kwargs):
            events.append("popen")
            return original_popen(*args, **kwargs)

        with tempfile.TemporaryDirectory() as temporary:
            binary = _write_fake_binary(Path(temporary), text)
            na.pilot.format_coupled_model = format_wrapper
            na.subprocess.Popen = popen_wrapper
            try:
                report = na.run_case(
                    case, binary, 30.0,
                    preflight_check=preflight_check,
                )
            finally:
                na.pilot.format_coupled_model = original_format
                na.subprocess.Popen = original_popen
        self.assertTrue(report["passed"], report["failures"][:3])
        self.assertEqual(events, ["prepare", "preflight", "popen"])
        self.assertEqual(report["stdout"], text)
        self.assertEqual(
            report["stdout_sha256"],
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )

    def test_timeout_kills_group_descendants_and_reports_partial(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            binary, pidf, childf, _marker = _write_descendant_blocker(
                temp, prefix="partial timeout output\n"
            )
            case = {"key": "rectangle|L0", "domain": "rectangle", "level": 0}
            started = time.monotonic()
            with self.assertRaises(na.RunError) as caught:
                na.run_case(case, binary, 1.0)
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 6.0)
            exc = caught.exception
            self.assertTrue(exc.timed_out)
            self.assertIn("partial timeout output", exc.stdout)
            self.assertEqual(
                exc.stdout_sha256,
                hashlib.sha256(exc.stdout.encode("utf-8")).hexdigest(),
            )
            self.assertIsNotNone(exc.input_sha256)
            self.assertTrue(pidf.is_file())
            self.assertTrue(childf.is_file())
            for path in (pidf, childf):
                pid = int(path.read_text(encoding="utf-8"))
                self.assertTrue(_wait_pid_gone(pid), (path, pid))

    def test_signal_before_popen_return_stops_campaign_and_writes_partial(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            binary, pidf, childf, marker = _write_descendant_blocker(
                temp, prefix="partial signal output\n"
            )
            lock_path = temp / "fake-heavy.lock"
            guards = _fake_guards(lock_path)
            plan = na.build_plan()
            out_path = temp / "report.json"
            calls = []
            original_popen = na.subprocess.Popen

            def preflight(required_bytes, *, min_available_bytes):
                calls.append(required_bytes)
                return {"margin_ok": True, "required_bytes": required_bytes}

            def popen_proxy(*args, **kwargs):
                proc = original_popen(*args, **kwargs)
                command = args[0] if args else kwargs.get("args")
                executable = (
                    command[0] if isinstance(command, (list, tuple))
                    else command
                )
                if str(executable) == str(binary):
                    self.assertTrue(_wait_for_file(marker, 3.0))
                    self.assertTrue(_wait_for_file(childf, 3.0))
                    state = na._ACTIVE_SIGNAL_STATE
                    self.assertIsNotNone(state)
                    state.handle(signal.SIGTERM)
                return proc

            na.subprocess.Popen = popen_proxy
            try:
                report = na.execute_plan(
                    plan, binary, 30.0, out_path, guards=guards,
                    lock_path=lock_path, preflight_fn=preflight,
                )
            finally:
                na.subprocess.Popen = original_popen
            self.assertFalse(report["complete"])
            self.assertFalse(report["passed"])
            self.assertEqual(len(report["cases"]), 1)
            self.assertEqual(report["stopped"]["reason"], "signal")
            case_report = report["cases"][0]
            failure = case_report["failures"][0]
            self.assertEqual(failure["category"], "signal")
            self.assertEqual(failure["signum"], signal.SIGTERM)
            self.assertIn("partial signal output", failure["stdout"])
            self.assertEqual(
                failure["stdout_sha256"],
                hashlib.sha256(
                    failure["stdout"].encode("utf-8")
                ).hexdigest(),
            )
            self.assertIsNotNone(failure["input_sha256"])
            self.assertEqual(len(report["preflights"]), 1)
            self.assertEqual(calls, [report["memory_budget"]["required_bytes"]])
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved, report)
            for path in (pidf, childf):
                pid = int(path.read_text(encoding="utf-8"))
                self.assertTrue(_wait_pid_gone(pid), (path, pid))
            with FakeHeavyLock(lock_path):
                pass

    def test_double_signal_during_cleanup_is_recorded_and_completed(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            binary, pidf, childf, _marker = _write_descendant_blocker(
                temp, prefix="double signal partial\n"
            )
            original = na._terminate_and_drain
            triggered = []

            def wrapped(*args, **kwargs):
                state = na._ACTIVE_SIGNAL_STATE
                if state is not None and not triggered:
                    triggered.append(True)
                    state.handle(signal.SIGINT)
                    state.handle(signal.SIGTERM)
                return original(*args, **kwargs)

            na._terminate_and_drain = wrapped
            try:
                with self.assertRaises(na.RunError) as caught:
                    na.run_case(
                        {"key": "rectangle|L0", "domain": "rectangle",
                         "level": 0},
                        binary, 1.0,
                    )
            finally:
                na._terminate_and_drain = original
            exc = caught.exception
            self.assertTrue(exc.timed_out)
            self.assertEqual(exc.signum, signal.SIGINT)
            self.assertIn(signal.SIGTERM, exc.additional_signals)
            self.assertIn("double signal partial", exc.stdout)
            for path in (pidf, childf):
                pid = int(path.read_text(encoding="utf-8"))
                self.assertTrue(_wait_pid_gone(pid), (path, pid))

    def test_signal_outside_solver_stops_with_partial_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            binary = _write_python_script(
                temp, "never_run.py",
                "#!/usr/bin/env python3\n"
                f"open({str(temp / 'launched')!r}, 'w').write('ran')\n",
            )
            lock_path = temp / "fake-heavy.lock"
            guards = _fake_guards(lock_path)
            plan = na.build_plan()
            out_path = temp / "report.json"

            def preflight(required_bytes, *, min_available_bytes):
                state = na._ACTIVE_SIGNAL_STATE
                self.assertIsNotNone(state)
                state.handle(signal.SIGTERM)
                return {"margin_ok": True, "required_bytes": required_bytes}

            report = na.execute_plan(
                plan, binary, 30.0, out_path, guards=guards,
                lock_path=lock_path, preflight_fn=preflight,
            )
            self.assertFalse((temp / "launched").exists())
            self.assertFalse(report["complete"])
            self.assertEqual(len(report["cases"]), 1)
            self.assertEqual(report["stopped"]["reason"], "signal")
            case_report = report["cases"][0]
            failure = case_report["failures"][0]
            self.assertEqual(failure["category"], "signal")
            self.assertEqual(failure["signum"], signal.SIGTERM)
            self.assertIsNotNone(failure["input_sha256"])
            self.assertEqual(len(report["preflights"]), 1)
            self.assertIn("report", report["preflights"][0])
            with FakeHeavyLock(lock_path):
                pass

            # Signal delivered outside the solver by a custom runner also stops
            # immediately and keeps the current case raw output in the report.
            out_path2 = temp / "report2.json"
            calls = []

            def signal_runner(case, binary_path, timeout):
                calls.append(case["key"])
                state = na._ACTIVE_SIGNAL_STATE
                state.handle(signal.SIGINT)
                current = copy.deepcopy(
                    self.case_reports[(case["domain"], case["level"])]
                )
                current["solver_returncode"] = 0
                current["stdout"] = "current raw stdout\n"
                current["stdout_sha256"] = hashlib.sha256(
                    b"current raw stdout\n"
                ).hexdigest()
                current["input_sha256"] = "a" * 64
                current["input_size_bytes"] = 12
                return current

            report2 = na.execute_plan(
                plan, binary, 30.0, out_path2, guards=guards,
                runner=signal_runner, lock_path=lock_path,
                preflight_fn=lambda required_bytes, *, min_available_bytes: {
                    "margin_ok": True, "required_bytes": required_bytes,
                },
            )
            self.assertEqual(calls, ["trapezoid|L0"])
            self.assertFalse(report2["complete"])
            self.assertEqual(len(report2["cases"]), 1)
            self.assertEqual(report2["stopped"]["reason"], "signal")
            failure2 = report2["cases"][0]["failures"][0]
            self.assertEqual(failure2["category"], "signal")
            self.assertEqual(failure2["signum"], signal.SIGINT)
            self.assertEqual(failure2["stdout"], "current raw stdout\n")
            saved2 = json.loads(out_path2.read_text(encoding="utf-8"))
            self.assertEqual(saved2, report2)
            with FakeHeavyLock(lock_path):
                pass

    def test_simulated_group_survival_keeps_lock_held(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            lock_path = temp / "fake-heavy.lock"
            guards = _fake_guards(lock_path)
            plan = na.build_plan()
            binary = _write_fake_binary(temp, "survivor evidence\n")
            out_path = temp / "report.json"
            original_alive = na._group_alive
            original_timeout = na.CHILD_REAP_TIMEOUT_S
            na._group_alive = lambda pgid: True
            na.CHILD_REAP_TIMEOUT_S = 0.05
            try:
                with self.assertRaises(na.ProcessGroupSurvivalError) as caught:
                    na.execute_plan(
                        plan, binary, 30.0, out_path, guards=guards,
                        lock_path=lock_path,
                        preflight_fn=lambda required_bytes, *,
                        min_available_bytes: {
                            "margin_ok": True,
                            "required_bytes": required_bytes,
                        },
                    )
            finally:
                na._group_alive = original_alive
                na.CHILD_REAP_TIMEOUT_S = original_timeout
            self.assertIn("survived SIGKILL", str(caught.exception))
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(saved["complete"])
            self.assertFalse(saved["passed"])
            self.assertEqual(saved["stopped"]["reason"], "cleanup")
            failure = saved["cases"][0]["failures"][0]
            self.assertEqual(failure["category"], "cleanup")
            self.assertIn("survivor evidence", failure.get("stdout", ""))
            self.assertEqual(
                failure["stdout_sha256"],
                hashlib.sha256(b"survivor evidence\n").hexdigest(),
            )
            self.assertEqual(len(saved["preflights"]), 1)
            with self.assertRaises(FakePreflightError):
                with FakeHeavyLock(lock_path):
                    pass

    def test_real_preflight_adjacent_in_no_git_clone_from_af585a6(self):
        adjacent_preflight = Path(na.GUARD_PATH)
        self.assertTrue(adjacent_preflight.is_file())
        preflight_bytes = adjacent_preflight.read_bytes()
        self.assertEqual(
            hashlib.sha256(preflight_bytes).hexdigest(),
            na.GUARD_PREFLIGHT_SHA256,
        )
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            clone = temp / "clone"
            (clone / "reinforced" / "validation" /
             "tie2d_refinement").mkdir(parents=True)
            (clone / "reinforced" / "validation" /
             "tie2d_nonaffine").mkdir(parents=True)
            preflight_path = (
                clone / "reinforced" / "validation" /
                "tie2d_refinement" / "preflight.py"
            )
            preflight_path.write_bytes(preflight_bytes)
            shutil.copyfile(
                Path(na.__file__),
                clone / "reinforced" / "validation" /
                "tie2d_nonaffine" / "nonaffine.py",
            )
            shutil.copyfile(
                Path(na.pilot.__file__),
                clone / "reinforced" / "pilot.py",
            )
            self.assertFalse((clone / ".git").exists())
            module_name = "cloned_nonaffine_for_preflight_test"
            spec = importlib.util.spec_from_file_location(
                module_name,
                clone / "reinforced" / "validation" /
                "tie2d_nonaffine" / "nonaffine.py",
            )
            module = importlib.util.module_from_spec(spec)
            previous_module = sys.modules.get(spec.name)
            sys.modules[spec.name] = module
            try:
                spec.loader.exec_module(module)
            finally:
                if previous_module is None:
                    sys.modules.pop(spec.name, None)
                else:
                    sys.modules[spec.name] = previous_module
            self.assertEqual(module.GUARD_PATH, preflight_path)
            self.assertEqual(module.GUARD_COMMIT, "af585a6")
            guards = module._load_guards()
            self.assertEqual(
                guards._loaded_sha256, module.GUARD_PREFLIGHT_SHA256
            )
            plan = na.build_plan()
            budget = guards.estimate_required_bytes(
                plan["memory_budget"]["max_free_dofs"],
                plan["memory_budget"]["max_elements"],
                plan["memory_budget"]["max_output_records"],
            )
            self.assertEqual(
                budget["required_bytes"],
                plan["memory_budget"]["required_bytes"],
            )
            out_path = temp / "report.json"
            lock_path = temp / "private-test.lock"
            calls = []

            def preflight(required_bytes, *, min_available_bytes):
                calls.append((required_bytes, min_available_bytes))
                return {"margin_ok": True,
                        "required_bytes": required_bytes}

            def fake_runner(case, binary, timeout):
                report = copy.deepcopy(
                    self.case_reports[(case["domain"], case["level"])]
                )
                report["solver_returncode"] = 0
                return report

            binary = _write_fake_binary(temp, "# unused\n")
            old_ceiling = os.environ.get("GIT_CEILING_DIRECTORIES")
            os.environ["GIT_CEILING_DIRECTORIES"] = str(temp)
            try:
                report = module.execute_plan(
                    plan, binary, 30.0, out_path, guards=guards,
                    runner=fake_runner, lock_path=lock_path,
                    preflight_fn=preflight,
                )
            finally:
                if old_ceiling is None:
                    os.environ.pop("GIT_CEILING_DIRECTORIES", None)
                else:
                    os.environ["GIT_CEILING_DIRECTORIES"] = old_ceiling
            self.assertTrue(report["complete"])
            self.assertTrue(report["passed"])
            self.assertEqual(len(calls), 6)
            self.assertTrue(all(
                call[0] == budget["required_bytes"] for call in calls
            ))
            self.assertEqual(
                report["provenance"]["preflight_loaded_sha256"],
                module.GUARD_PREFLIGHT_SHA256,
            )
            self.assertEqual(
                report["provenance"]["git_state"]["commit"], "unknown"
            )
            preflight_path.write_bytes(preflight_bytes + b"\n# tampered\n")
            with self.assertRaises(module.DependencyError) as caught:
                module._load_guards()
            self.assertIn("SHA-256 mismatch", str(caught.exception))

    def test_execute_plan_stops_on_first_criterion_failure(self):
        domain, level = "trapezoid", 0
        mesh, segments, rows = _assemble_stiffness(domain, level)
        base_text = _raw_coupled_stdout(
            domain, level, self.payloads[(domain, level)],
            mesh, segments, rows,
        )
        glob = (lambda f: len(f) == 25 and f[0] == "global"
                and f[1] == "1")
        mutated = self._mutate_raw_line(
            base_text, glob,
            {10: lambda value: value * (1.0 + 5e-9)},
        )
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            counter = temp / "runs.txt"
            binary = _write_python_script(
                temp, "counting.py",
                "#!/usr/bin/env python3\n"
                "import sys\n"
                f"open({str(counter)!r}, 'a').write('run\\n')\n"
                f"sys.stdout.write({mutated!r})\n",
            )
            lock_path = temp / "fake-heavy.lock"
            guards = _fake_guards(lock_path)
            plan = na.build_plan()
            out_path = temp / "report.json"
            calls = []
            report = na.execute_plan(
                plan, binary, 30.0, out_path, guards=guards,
                lock_path=lock_path,
                preflight_fn=lambda required_bytes, *, min_available_bytes: (
                    calls.append(required_bytes) or {
                        "margin_ok": True,
                        "required_bytes": required_bytes,
                    }
                ),
            )
            self.assertEqual(counter.read_text(encoding="utf-8"), "run\n")
            self.assertEqual(len(calls), 1)
            self.assertFalse(report["complete"])
            self.assertFalse(report["passed"])
            self.assertEqual(len(report["cases"]), 1)
            self.assertEqual(report["stopped"]["reason"], "criterion")
            case_report = report["cases"][0]
            failure = case_report["failures"][0]
            self.assertEqual(failure["category"], "energy")
            self.assertEqual(case_report["stdout"], mutated)
            self.assertEqual(
                case_report["stdout_sha256"],
                hashlib.sha256(mutated.encode("utf-8")).hexdigest(),
            )
            self.assertEqual(len(report["preflights"]), 1)
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved, report)
            with FakeHeavyLock(lock_path):
                pass

    def test_execute_plan_evaluation_error_keeps_raw_stdout_and_partial_report(self):
        domain, level = "trapezoid", 0
        mesh, segments, rows = _assemble_stiffness(domain, level)
        text = _raw_coupled_stdout(
            domain, level, self.payloads[(domain, level)],
            mesh, segments, rows,
        )
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            binary = _write_fake_binary(temp, text)
            lock_path = temp / "fake-heavy.lock"
            guards = _fake_guards(lock_path)
            plan = na.build_plan()
            out_path = temp / "report.json"
            original_evaluate = na.evaluate_case

            def broken_evaluate(domain_name, level_value, payload):
                raise RuntimeError("simulated evaluator/oracle failure")

            na.evaluate_case = broken_evaluate
            try:
                report = na.execute_plan(
                    plan, binary, 30.0, out_path, guards=guards,
                    lock_path=lock_path,
                    preflight_fn=lambda required_bytes, *,
                    min_available_bytes: {
                        "margin_ok": True,
                        "required_bytes": required_bytes,
                    },
                )
            finally:
                na.evaluate_case = original_evaluate
            self.assertFalse(report["complete"])
            self.assertFalse(report["passed"])
            self.assertEqual(len(report["cases"]), 1)
            self.assertEqual(report["stopped"]["reason"], "validation")
            case_report = report["cases"][0]
            failure = case_report["failures"][0]
            self.assertEqual(failure["category"], "validation")
            self.assertEqual(failure["stdout"], text)
            self.assertEqual(
                failure["stdout_sha256"],
                hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
            self.assertIsNotNone(failure["input_sha256"])
            self.assertEqual(len(report["preflights"]), 1)
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved, report)
            with FakeHeavyLock(lock_path):
                pass

    def test_lock_fd_passed_to_solver_survives_forced_pilot_death(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                with self.subTest(signal=signum):
                    scenario = temp / f"signal-{int(signum)}"
                    scenario.mkdir()
                    marker = scenario / "solver.started"
                    lock_path = scenario / "private.lock"
                    out_path = scenario / "report.json"
                    solver = _write_python_script(
                        scenario, "fake_solver.py",
                        "#!/usr/bin/env python3\n"
                        "import time\n"
                        f"open({str(marker)!r}, 'w').write('started')\n"
                        "time.sleep(4.0)\n",
                    )
                    pilot = _write_fake_pilot_script(scenario)
                    plan_path = scenario / "plan.json"
                    plan_path.write_text(
                        json.dumps(_minimal_plan()), encoding="utf-8"
                    )
                    proc = subprocess.Popen(
                        [sys.executable, str(pilot), str(plan_path),
                         str(out_path), str(lock_path), str(solver)],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        text=True, env=env,
                    )
                    try:
                        self.assertTrue(_wait_for_file(marker, 5.0))
                        self.assertIsNone(proc.poll())
                        # The independent process is refused while the lock is
                        # held by the fake pilot and its solver child.
                        self.assertFalse(_probe_private_lock(lock_path))
                        proc.send_signal(signum)
                        stdout, stderr = proc.communicate(timeout=10.0)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            proc.communicate(timeout=5.0)
                    self.assertEqual(
                        proc.returncode, 0,
                        (signum, stdout, stderr),
                    )
                    report = json.loads(
                        out_path.read_text(encoding="utf-8")
                    )
                    self.assertFalse(report["complete"])
                    self.assertEqual(report["stopped"]["reason"], "signal")
                    failure = report["cases"][0]["failures"][0]
                    self.assertEqual(failure["category"], "signal")
                    self.assertEqual(failure["signum"], signum)
                    # Last holder (killed solver group) is gone: the private
                    # flock is now acquirable by an independent process.
                    self.assertTrue(_probe_private_lock(lock_path))

            scenario = temp / "forced-death"
            scenario.mkdir()
            marker = scenario / "solver.started"
            lock_path = scenario / "private.lock"
            out_path = scenario / "report.json"
            solver = _write_python_script(
                scenario, "short_solver.py",
                "#!/usr/bin/env python3\n"
                "import time\n"
                f"open({str(marker)!r}, 'w').write('started')\n"
                "time.sleep(1.5)\n",
            )
            pilot = _write_fake_pilot_script(scenario)
            plan_path = scenario / "plan.json"
            plan_path.write_text(
                json.dumps(_minimal_plan()), encoding="utf-8"
            )
            proc = subprocess.Popen(
                [sys.executable, str(pilot), str(plan_path),
                 str(out_path), str(lock_path), str(solver)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, env=env,
            )
            try:
                self.assertTrue(_wait_for_file(marker, 5.0))
                self.assertIsNone(proc.poll())
                self.assertFalse(_probe_private_lock(lock_path))
                # Force-kill only the fake pilot process handle, not its group.
                proc.kill()
                proc.communicate(timeout=5.0)
                self.assertIsNotNone(proc.returncode)
                # The short autonomous fake solver inherited the flock FD and
                # is still alive: the independent flock remains refused.
                self.assertFalse(_probe_private_lock(lock_path))
                deadline = time.monotonic() + 5.0
                acquired = False
                while time.monotonic() < deadline:
                    if _probe_private_lock(lock_path):
                        acquired = True
                        break
                    time.sleep(0.05)
                self.assertTrue(acquired)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate(timeout=5.0)

    def test_child_inherits_unblocked_mask_and_receives_term_before_kill(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            mask_file = temp / "mask.txt"
            term_file = temp / "term.txt"
            binary = _write_python_script(
                temp, "term_child.py",
                "#!/usr/bin/env python3\n"
                "import signal, sys, time\n"
                "mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())\n"
                "blocked = sorted(s for s in\n"
                "                 (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)\n"
                "                 if s in mask)\n"
                f"open({str(mask_file)!r}, 'w').write(','.join(map(str, blocked)))\n"
                "def on_term(signum, frame):\n"
                f"    open({str(term_file)!r}, 'w').write(str(signum))\n"
                "    sys.exit(0)\n"
                "signal.signal(signal.SIGTERM, on_term)\n"
                "sys.stdout.write('before term\\n')\n"
                "sys.stdout.flush()\n"
                "time.sleep(30)\n",
            )
            with self.assertRaises(na.RunError) as caught:
                na.run_case(
                    {"key": "rectangle|L0", "domain": "rectangle",
                     "level": 0},
                    binary, 1.0,
                )
            self.assertTrue(caught.exception.timed_out)
            self.assertEqual(mask_file.read_text(encoding="utf-8"), "")
            self.assertEqual(
                term_file.read_text(encoding="utf-8"), str(signal.SIGTERM)
            )
            self.assertIn("before term", caught.exception.stdout)

    def test_inherited_blocked_mask_refuses_to_launch(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            marker = temp / "launched"
            binary = _write_python_script(
                temp, "must_not_run.py",
                "#!/usr/bin/env python3\n"
                f"open({str(marker)!r}, 'w').write('ran')\n",
            )
            old_mask = signal.pthread_sigmask(
                signal.SIG_BLOCK, {signal.SIGTERM}
            )
            try:
                with self.assertRaises(na.RunError) as caught:
                    na.run_case(
                        {"key": "rectangle|L0", "domain": "rectangle",
                         "level": 0},
                        binary, 5.0,
                    )
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
            self.assertFalse(marker.exists())
            self.assertIn(
                "inherited signal mask blocks launch signals",
                str(caught.exception),
            )
            self.assertIsNotNone(caught.exception.input_sha256)

    def test_no_killpg_after_reaped_leader_with_empty_group(self):
        (domain, level, mesh, segments, payload, text,
         _model) = self._raw_rectangle_fixture()
        calls = []
        original_killpg = na.os.killpg

        def recording_killpg(pgid, signum):
            calls.append((pgid, signum))
            return original_killpg(pgid, signum)

        na.os.killpg = recording_killpg
        try:
            with tempfile.TemporaryDirectory() as temporary:
                binary = _write_fake_binary(Path(temporary), text)
                report = na.run_case(
                    {"key": na.case_key(domain, level), "domain": domain,
                     "level": level},
                    binary, 30.0,
                )
        finally:
            na.os.killpg = original_killpg
        self.assertTrue(report["passed"], report["failures"][:3])
        self.assertTrue(calls)
        self.assertNotIn(signal.SIGKILL, [signum for _pgid, signum in calls])

    def test_unreapable_fake_leader_raises_survival_with_raw_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            lock_path = temp / "fake-heavy.lock"
            guards = _fake_guards(lock_path)
            plan = _minimal_plan()
            out_path = temp / "report.json"
            binary = _write_fake_binary(temp, "# unused\n")
            read_out, write_out = os.pipe()
            os.write(write_out, b"unreapable leader raw\n")
            os.close(write_out)
            read_err, write_err = os.pipe()
            os.close(write_err)
            stdout_stream = os.fdopen(read_out, "rb")
            stderr_stream = os.fdopen(read_err, "rb")

            class UnreapableLeader:
                pid = 999999999

                def __init__(self):
                    self.stdout = stdout_stream
                    self.stderr = stderr_stream
                    self.returncode = None
                    self.wait_calls = 0
                    self.kill_calls = 0

                def wait(self, timeout=None):
                    self.wait_calls += 1
                    if timeout is None or timeout <= 0:
                        raise AssertionError(
                            f"wait timeout must be finite positive: {timeout!r}"
                        )
                    raise subprocess.TimeoutExpired("fake-leader", timeout)

                def poll(self):
                    return None

                def kill(self):
                    self.kill_calls += 1

            fake = UnreapableLeader()
            original_popen = na.subprocess.Popen
            original_killpg = na.os.killpg
            original_reap = na.CHILD_REAP_TIMEOUT_S
            original_grace = na.SIGNAL_GRACE_S
            original_drain = na.DRAIN_TIMEOUT_S

            def no_killpg(pgid, signum):
                raise ProcessLookupError()

            def fake_popen(*args, **kwargs):
                command = args[0] if args else kwargs.get("args")
                executable = (
                    command[0] if isinstance(command, (list, tuple))
                    else command
                )
                if str(executable) == str(binary):
                    return fake
                return original_popen(*args, **kwargs)

            na.subprocess.Popen = fake_popen
            na.os.killpg = no_killpg
            na.CHILD_REAP_TIMEOUT_S = 0.05
            na.SIGNAL_GRACE_S = 0.02
            na.DRAIN_TIMEOUT_S = 0.05
            started = time.monotonic()
            try:
                with self.assertRaises(
                    na.ProcessGroupSurvivalError
                ) as caught:
                    na.execute_plan(
                        plan, binary, 0.05, out_path, guards=guards,
                        lock_path=lock_path,
                        preflight_fn=lambda required_bytes, *,
                        min_available_bytes: {
                            "margin_ok": True,
                            "required_bytes": required_bytes,
                        },
                    )
            finally:
                na.subprocess.Popen = original_popen
                na.os.killpg = original_killpg
                na.CHILD_REAP_TIMEOUT_S = original_reap
                na.SIGNAL_GRACE_S = original_grace
                na.DRAIN_TIMEOUT_S = original_drain
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 3.0)
            self.assertIn("not reapable", str(caught.exception))
            self.assertGreaterEqual(fake.wait_calls, 2)
            self.assertGreaterEqual(fake.kill_calls, 1)
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(saved["complete"])
            self.assertFalse(saved["passed"])
            self.assertEqual(saved["stopped"]["reason"], "cleanup")
            failure = saved["cases"][0]["failures"][0]
            self.assertEqual(failure["category"], "cleanup")
            self.assertEqual(failure["stdout"], "unreapable leader raw\n")
            self.assertEqual(
                failure["stdout_sha256"],
                hashlib.sha256(b"unreapable leader raw\n").hexdigest(),
            )
            self.assertIsNotNone(failure["input_sha256"])
            self.assertEqual(len(saved["preflights"]), 1)
            with self.assertRaises(FakePreflightError):
                with FakeHeavyLock(lock_path):
                    pass

    def test_fake_lock_is_exclusive_and_dependency_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fake.lock"
            with FakeHeavyLock(path):
                with self.assertRaises(FakePreflightError):
                    with FakeHeavyLock(path):
                        pass
            with FakeHeavyLock(path):
                pass
        original_path = na.GUARD_PATH
        try:
            na.GUARD_PATH = Path(tempfile.gettempdir()) / "missing-preflight.py"
            with self.assertRaises(na.DependencyError) as caught:
                na._load_guards()
            self.assertIn("af585a6", str(caught.exception))
            self.assertIn("tie2d_refinement/preflight.py",
                          str(caught.exception))
        finally:
            na.GUARD_PATH = original_path


if __name__ == "__main__":
    unittest.main()
