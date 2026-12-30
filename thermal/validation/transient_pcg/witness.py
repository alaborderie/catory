"""Source-free Kuhn cube and independent Backward Euler history checks."""

import itertools
import math
import re
from io import StringIO

MODES = {"single": ((1, 1, 1, 100.0),),
         "multi": ((1, 1, 1, 100.0), (1, 2, 1, 40.0), (2, 1, 3, 25.0))}
ENERGY = ("source_W", "boundary_flux_W", "reaction_W", "storage_W", "imbalance_W")


class VerificationError(ValueError):
    """Malformed history or failed physical check."""


def _check(condition, message):
    if not condition:
        raise VerificationError(message)


def _temperature(x, y, z, L, k, cv, t_ref, amp, modes, decay):
    if any(v in (0, L) for v in (x, y, z)):
        return t_ref
    rate = math.pi**2 * k / (cv * L**2)
    return t_ref + math.fsum(
        a * decay(rate * (i*i + j*j + l*l)) * math.sin(i*math.pi*x/L)
        * math.sin(j*math.pi*y/L) * math.sin(l*math.pi*z/L)
        for i, j, l, a in (modes if modes is not None else ((1, 1, 1, amp),)))


def exact_temperature(x, y, z, t, L=1.0, k=1.0, cv=1.0, t_ref=300.0, amp=100.0,
                      modes=None) -> float:
    return _temperature(x, y, z, L, k, cv, t_ref, amp, modes, lambda rate: math.exp(-rate*t))


def semidiscrete_be_temperature(x, y, z, step, dt, L=1.0, k=1.0, cv=1.0,
                                t_ref=300.0, amp=100.0, modes=None) -> float:
    return _temperature(x, y, z, L, k, cv, t_ref, amp, modes,
                        lambda rate: (1 + rate*dt)**(-step))


def generate_cube_model(n, dt=0.005, steps=8, L=1.0, k=1.0, cv=1.0,
                        t_ref=300.0, amp=100.0, modes=None):
    _check(type(n) is int and n >= 2 and type(steps) is int and 1 <= steps <= 100000,
           "expected n >= 2 and 1..100000 steps")
    _check(all(math.isfinite(v) and v > 0 for v in (dt, L, k, cv))
           and all(map(math.isfinite, (t_ref, amp, dt*steps))), "invalid cube parameters")
    modes = tuple(modes) if modes is not None else ((1, 1, 1, amp),)
    _check(modes and all(all(type(i) is int and i > 0 for i in (a, b, c))
                         and math.isfinite(w) for a, b, c, w in modes), "invalid modes")
    nodes, elements, fixed, initial = [], [], {}, []
    lines = ["dimension 3", f"conductivity {k!r}"]
    for z, y, x in itertools.product(range(n+1), repeat=3):
        p = tuple(L if i == n else L*i/n for i in (x, y, z))
        idx = len(nodes)
        nodes.append(p)
        if any(i in (0, n) for i in (x, y, z)):
            fixed[idx] = t_ref
        initial.append(exact_temperature(*p, 0, L, k, cv, t_ref, amp, modes))
        lines.append(f"node {idx+1} " + " ".join(map(repr, p)))
    side = n+1
    for z, y, x in itertools.product(range(n), repeat=3):
        start = x + side*(y + side*z)
        for a, b, c in itertools.permutations((1, side, side**2)):
            e = (start, start+a, start+a+b, start+a+b+c)
            elements.append(e)
            lines.append(f"element {len(elements)} " + " ".join(str(i+1) for i in e))
    lines.extend(f"temperature {i+1} {v!r}" for i, v in fixed.items())
    lines.extend((f"capacity {cv!r}", f"transient {dt!r} {steps}"))
    lines.extend(f"initial_temperature {i} {v!r}" for i, v in enumerate(initial, 1))
    return "\n".join(lines)+"\n", dict(n=n, L=L, k=k, cv=cv, t_ref=t_ref, amp=amp,
        modes=modes, dt=dt, steps=steps, nodes=nodes, elements=elements,
        fixed=fixed, initial=initial)


_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _number(token):
    if not _DECIMAL.fullmatch(token) or not math.isfinite(float(token)):
        raise VerificationError(f"invalid finite number {token!r}")
    return float(token)


def _count(token):
    _check(token.isascii() and token.isdecimal() and len(token) <= 20, "invalid count")
    return int(token)


def parse_transient_output(text, expected_nodes, expected_elements, expected_steps, expected_dt):
    """Strict 3D, no-convection output grammar for the cube."""
    stream = StringIO(text)

    def row(prefix, extra=0):
        fields = stream.readline().split()
        if len(fields) != len(prefix)+extra or fields[:len(prefix)] != prefix:
            raise VerificationError(f"expected {prefix}, got {fields[:12]}")
        return fields

    n = expected_nodes
    row(["#", "catory", "thermal:", "dimension", "3", "nodes", str(n),
         "elements", str(expected_elements), "parts", "1"])
    free = _count(row(["#", "dofs", "total", str(n), "free"], 1)[-1])
    _check(free <= n, "invalid free count")
    h = row(["#", "transient", "scheme", "backward_euler", "dt"], 3)
    _check(_number(h[5]) == expected_dt and h[6:] == ["steps", str(expected_steps)],
           "wrong dt or steps")
    history = []
    coords = []
    for step in range(1, expected_steps+1):
        stamp = _number(row(["#", "step", str(step), "time_s"], 1)[-1])
        _check(stamp == step*expected_dt, "wrong timestamp")
        s = stream.readline().split()
        _check(s[:4] == ["#", "solver", "cg", "jacobi"] and len(s) == 8
               or s[:4] == ["#", "solver", "ldlt", "rcm"] and len(s) == 10
               and s[8] == "factor_bytes" and _count(s[9]) > 0, "invalid solver")
        _check(s[4:8:2] == ["iterations", "relative_residual"] and _number(s[7]) >= 0,
               "invalid solver fields")
        iterations = _count(s[5])
        p = row(["#", "energy"], 10)
        _check(tuple(p[2::2]) == ENERGY, "invalid energy fields")
        energy = dict(zip(ENERGY, map(_number, p[3::2])))
        row("# node id x_m y_m z_m T reaction_W".split())
        temps, reactions, flux = [], [], []
        for i in range(n):
            line = row(["node", str(i+1)], 5)
            point = tuple(map(_number, line[2:5]))
            if step == 1:
                coords.append(point)
            else:
                _check(point == coords[i], "coordinates changed")
            temps.append(_number(line[5]))
            reactions.append(_number(line[6]))
        row("# element id qx_W_m2 qy_W_m2 qz_W_m2".split())
        for i in range(expected_elements):
            flux.append(tuple(map(_number, row(["element", str(i+1)], 3)[2:])))
        history.append(dict(time_s=stamp, solver=s[2], iterations=iterations,
                            reported_residual=_number(s[7]), energy=energy,
                            temperature=temps, reaction=reactions, flux=flux))
    _check(stream.readline() == "", "extra output")
    return dict(free=free, nodes=coords, steps=history)


def _assemble(meta, old, current, printed):
    # On a Kuhn path each edge spans one distinct coordinate. Along that
    # axis the only nonzero shape derivatives are -1/h and +1/h.
    nodes = meta["nodes"]
    side = meta["n"]+1
    axes = {1: 0, side: 1, side**2: 2}
    residual = [0.0]*len(nodes)
    rhs = [0.0]*len(nodes)
    delta = [v-u for u, v in zip(old, current)]
    storage = []
    flux_err = 0.0
    for e, observed in zip(meta["elements"], printed):
        volume = math.prod(b-a for a, b in zip(nodes[e[0]], nodes[e[3]]))/6
        off = meta["cv"]*volume/(20*meta["dt"])
        change = sum(delta[i] for i in e)
        storage.append(5*off*change)
        for i in e:
            residual[i] += off*(change+delta[i])
        q = [0.0]*3
        for i, j in zip(e, e[1:]):
            axis = axes[j-i]
            h = nodes[j][axis]-nodes[i][axis]
            q[axis] = -meta["k"]*(current[j]-current[i])/h
            conduction = volume*q[axis]/h
            residual[i] += conduction
            residual[j] -= conduction
            load = meta["k"]*volume*(old[j]-old[i])/(h*h)
            rhs[i] += load
            rhs[j] -= load
        flux_err = max(flux_err, math.dist(q, observed)/max(1.0, math.hypot(*q)))
    return residual, rhs, math.fsum(storage), flux_err


def _errors(values, target, base):
    errors = [abs(v-t) for v, t in zip(values, target)]
    norm = math.sqrt(math.fsum(e*e for e in errors))
    signal = math.sqrt(math.fsum((t-base)**2 for t in target))
    return dict(max_abs_err_K=max(errors), l2_err_K=norm/math.sqrt(len(values)),
                rel_l2_err=norm/max(signal, 1e-30))


def _gap(a, b):
    return max(abs(x-y) for x, y in zip(a, b))


def verify_transient_result(parsed, meta, reference_parsed=None, residual_tol=1e-8,
                            energy_tol=1e-8, flux_tol=1e-8, mt_tol_k=1e-10):
    nodes, fixed = meta["nodes"], meta["fixed"]
    free = [i for i in range(len(nodes)) if i not in fixed]
    for result in (parsed, reference_parsed):
        if result is None:
            continue
        _check(result["nodes"] == nodes and result["free"] == len(free)
               and len(result["steps"]) == meta["steps"], "wrong mesh or history")
        for step, block in enumerate(result["steps"], 1):
            _check(block["time_s"] == step*meta["dt"]
                   and len(block["temperature"]) == len(block["reaction"]) == len(nodes)
                   and len(block["flux"]) == len(meta["elements"]), "wrong step dimensions")

    metrics = dict(true_residual_rel=0.0, max_energy_err=0.0, max_flux_err=0.0,
                   max_reaction_err=0.0, steps=[])
    if reference_parsed is not None:
        metrics.update(max_abs_T_diff_K=0.0, max_abs_flux_diff=0.0,
                       max_abs_reaction_diff=0.0, max_energy_diff=0.0, steps_matched=0)
    old = meta["initial"]
    base = meta["t_ref"]
    params = {name: meta[name] for name in ("L", "k", "cv", "t_ref", "amp", "modes")}
    for step, block in enumerate(parsed["steps"], 1):
        current = block["temperature"]
        energy = block["energy"]
        if reference_parsed is not None:
            ref = reference_parsed["steps"][step-1]
            gaps = dict(max_abs_T_diff_K=_gap(current, ref["temperature"]),
                        max_abs_flux_diff=max(map(_gap, block["flux"], ref["flux"])),
                        max_abs_reaction_diff=_gap(block["reaction"], ref["reaction"]),
                        max_energy_diff=max(abs(energy[key]-ref["energy"][key]) for key in ENERGY))
            for key, value in gaps.items():
                metrics[key] = max(metrics[key], value)
            _check(gaps["max_abs_T_diff_K"] <= mt_tol_k, f"step {step}: MT temperature gap")
            metrics["steps_matched"] += 1
        _check(all(abs(current[i]-v) <= 1e-11*max(1, abs(base)) for i, v in fixed.items()),
               f"step {step}: Dirichlet mismatch")
        r, rhs, storage, flux_err = _assemble(meta, old, current, block["flux"])
        rnorm = math.sqrt(math.fsum(r[i]*r[i] for i in free))
        load = math.sqrt(math.fsum(rhs[i]*rhs[i] for i in free))
        relative = rnorm/max(load, 1e-30)
        _check(relative <= residual_tol, f"step {step}: true residual {relative}")
        _check(flux_err <= flux_tol, f"step {step}: flux error {flux_err}")
        reaction_err = max(abs(v-w)/max(1, abs(v)) for v, w in zip(r, block["reaction"]))
        _check(reaction_err <= residual_tol, f"step {step}: reaction error {reaction_err}")
        held = math.fsum(r[i] for i in fixed)
        source, boundary, reaction, stored, imbalance = (energy[key] for key in ENERGY)
        scale = max(1, abs(storage), abs(held))
        closure = math.fsum((source, boundary, reaction, -stored, -imbalance))
        energy_err = max(abs(source), abs(boundary), abs(held-reaction), abs(storage-stored),
                         abs(held-storage), abs(held-storage-imbalance),
                         abs(imbalance), abs(closure))/scale
        _check(energy_err <= energy_tol, f"step {step}: energy error {energy_err}")
        stamp = block["time_s"]
        exact = [exact_temperature(*p, stamp, **params) for p in nodes]
        be = [semidiscrete_be_temperature(*p, step, meta["dt"], **params) for p in nodes]
        checks = dict(true_residual_rel=relative, max_flux_err=flux_err,
                      max_reaction_err=reaction_err, max_energy_err=energy_err)
        for key, value in checks.items():
            metrics[key] = max(metrics[key], value)
        metrics["steps"].append(dict(step=step, time_s=stamp, **checks,
            **_errors(current, exact, base), spatial=_errors(current, be, base)))
        old = current
    metrics["iterations"] = sum(b["iterations"] for b in parsed["steps"])
    metrics["final_max_discretization_err_K"] = metrics["steps"][-1]["max_abs_err_K"]
    return metrics
