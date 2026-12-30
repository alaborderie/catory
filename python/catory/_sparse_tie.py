"""Linear coupled output verification without a global tangent allocation."""
from __future__ import annotations

import math

from . import _reinforced_pilot as p

HEADER = ("# solver sparse_elastic_direct: explicit opt-in elastic concrete "
          "+ elastic steel sparse LDLt (factor_limit_bytes 67108864)")


def require(ok, label):
    if not ok:
        raise p.PilotError(label)


def close(x, y, label, scale=0.0, tol=1e-8, rounding=0.0):
    require(math.isfinite(x) and math.isfinite(y) and math.isfinite(scale)
            and math.isfinite(rounding) and abs(x-y) <= rounding + tol * max(abs(x), abs(y), scale), label)


def check_work(target, stiffness, driven, ec, es, total):
    """Check both reconstructed and reported work for nonzero elastic loads."""
    predicted = stiffness*target*target
    require(stiffness >= 0 and (not stiffness or predicted > 0), "sparse stiffness")
    require(min(ec, es, total) >= 0, "negative elastic energy")
    close(total, ec+es, "energy sum")
    close(predicted, target*driven, "reaction work")
    close(predicted, 2*(ec+es), "energy work")


def parse(text, model, loads, segments, sections):
    lines = iter(text.splitlines())
    n, m, s = len(model.nodes), len(model.triangles), len(segments)
    headers = [next(lines, "") for _ in range(8+n+m+s)]
    p._parse_coupled_headers(headers, model, segments)
    require(next(lines, "") == HEADER, "sparse provenance")
    areas, thickness = sections
    fixed, driven = [{2*i+a for i, a in pairs} for pairs in (model.fixed, model.driven)]
    free = sorted(set(range(2*n)) - fixed - driven)
    steps = []
    tangent = None
    prescribed = fixed | driven
    for step, target in enumerate(loads):
        def row(name, index, count):
            tokens = next(lines, "").split()
            prefix = [name, str(step)]
            if index is not None:
                prefix.append(str(index))
            require(tokens[:len(prefix)] == prefix and len(tokens) == count,
                    f"invalid {name} row at step {step}")
            if name == "global":
                require(all(x.isascii() and x.isdecimal() for x in tokens[3:6]),
                        "sparse step counters")
            if name == "steel":
                require(tokens[13] == "elastic", "nonelastic sparse steel")
                tokens.pop(13)
            return [p._num(x, name) for x in tokens[len(prefix):]]

        concrete = [p.CoupledConcreteElementStep(step, i, *row("concrete", i, 18))
                    for i in range(m)]
        steel = []
        for i in range(s):
            vals = row("steel", i, 17)
            steel.append(p.CoupledSteelSegmentStep(step, i, *vals[:10], "elastic", *vals[10:]))
        nodes = [p.CoupledNodeStep(step, i, *row("node", i, 11)) for i in range(n)]
        u = [x for node in nodes for x in (node.ux, node.uy)]
        fc, fs = [0.0]*(2*n), [0.0]*(2*n)
        from_stress = [0.]*(2*n)
        stress_terms = [0.]*(2*n)
        for i, tri in enumerate(model.triangles):
            gx, gy, area = p._coupled_triangle_geometry(model.nodes, tri)
            vol = areas[i]*thickness[i]
            xx = sum(g*u[2*j] for g, j in zip(gx, tri))
            yy = sum(g*u[2*j+1] for g, j in zip(gy, tri))
            xy = sum(g*u[2*j]+h*u[2*j+1] for g, h, j in zip(gy, gx, tri))
            response = p._elastic_plane_response(model.concrete, xx, yy, xy)
            sx, sy, shear = response["stress"]
            E = model.concrete.Ec
            e = concrete[i]
            reported = p._elastic_plane_response(model.concrete, e.exx, e.eyy, e.gxy)
            energy = reported["energy"]
            expected = (area, thickness[i], vol, xx, yy, xy, sx, sy, shear,
                        0., 0., E, E, energy, vol*energy)
            # Cancellation in a gradient or Poisson response can turn an
            # analytical zero into a few ulps of the contributing terms.
            magnitude = math.fsum((abs(a)+abs(b))*(abs(u[2*j])+abs(u[2*j+1]))
                                  for j,a,b in zip(tri,gx,gy))
            de = 16*math.ulp(magnitude)
            ds = E*de/(1-abs(model.concrete.nu))
            for k, (name, value) in enumerate(zip(tuple(e.__dataclass_fields__)[2:], expected)):
                rounding = de if 3 <= k <= 5 else ds if 6 <= k <= 8 else 0.
                close(getattr(e, name), value, f"triangle {i} {name}", rounding=rounding)
            for j, a, b in zip(tri, gx, gy):
                fc[2*j] += vol*(a*sx+b*shear)
                fc[2*j+1] += vol*(b*sy+a*shear)
                # Reconstruct a second time from the reported stress. Use
                # only contributions to this DOF as the cancellation scale.
                for dof, x, y in ((2*j, a*e.sxx, b*e.sxy),
                                  (2*j+1, b*e.syy, a*e.sxy)):
                    from_stress[dof] += e.volume*(x+y)
                    stress_terms[dof] += e.volume*(abs(x)+abs(y))
        assembled = [0.]*(2*n)
        variation = [0.]*(2*n)
        additions = [0]*(2*n)
        for i, seg in enumerate(segments):
            bar = p.Rebar(model.rebar.As, seg.px, seg.py, seg.qx, seg.qy)
            coeff = p._bar_geometry(seg.triangle, bar)["b"]
            ids = [2*j+k for j in seg.nodes for k in (0, 1)]
            terms = [u[j]*g for j,g in zip(ids,coeff)]
            kinematic = math.fsum(terms)
            # Directional cancellation affects B.u only. Check material
            # consistency against the printed strain without an absolute floor.
            strain = steel[i].strain
            close(strain, kinematic, f"segment {i} strain",
                  rounding=16*math.ulp(math.fsum(map(abs,terms))))
            independent = p._steel_ref_step(model.steel, (0., 0., 0.), kinematic)
            require(independent["regime"] == "elastic", "yielded sparse steel")
            ref = p._steel_ref_step(model.steel, (0., 0., 0.), strain)
            require(ref["regime"] == "elastic", "yielded sparse steel")
            axial = bar.As*ref["stress"]
            expected = (seg.length, strain, ref["stress"], ref["yield"], 0., 0.,
                        model.steel.Es, 0., 0., ref["energy"], "elastic", axial,
                        seg.length*bar.As*ref["energy"], 0.)
            for name, value in zip(tuple(steel[i].__dataclass_fields__)[2:], expected):
                if name != "steel_regime":
                    close(getattr(steel[i], name), value, f"segment {i} {name}")
            for j, g in zip(ids, coeff):
                contribution = steel[i].axial_force*seg.length*g
                assembled[j] += contribution
                variation[j] += abs(contribution)
                additions[j] += int(contribution != 0.)
                fs[j] += bar.As*independent["stress"]*seg.length*g
        force = [x+y for x, y in zip(fc, fs)]
        scale = max(1., *(abs(force[j]) for j in fixed | driven))
        for i, node in enumerate(nodes):
            for j, c, a, total in ((2*i, node.fx_concrete, node.fx_steel, node.fx_total),
                                    (2*i+1, node.fy_concrete, node.fy_steel, node.fy_total)):
                close(c, fc[j], "concrete force", scale)
                close(c, from_stress[j], "concrete force from stresses", stress_terms[j])
                close(a, fs[j], "steel force", scale)
                close(a, assembled[j], "steel force from segments", variation[j])
                close(total, c+a, "force sum", max(abs(c), abs(a)), 1e-12)
                if j not in prescribed:
                    require(abs(total) <= 1e-10*scale, "reported free force")
        vals = row("global", None, 25)
        load, count, it, predictor, res, rx, ry, stiffness = vals[:8]
        close(load, target, "load", tol=1e-14)
        require(count == len(free) and it in range(1, 6) and predictor == 0,
                "sparse iteration data")
        require(0 <= min(rx, ry) and max(rx, ry) == res <= 1e-12*scale, "residual")
        for a in range(2):
            peak = max((abs(force[j]) for j in free if j%2 == a), default=0.)
            require(peak <= 1e-10*scale, "free equilibrium")
            # Blood adds steel contributions directly to the concrete force.
            # Printed totals add the two accumulated subtotals instead. Bound
            # this regrouping locally before taking the maximum per axis.
            lo = hi = 0.
            for j in free:
                if j%2 != a:
                    continue
                node = nodes[j//2]
                base = node.fy_concrete if a else node.fx_concrete
                total = abs(node.fy_total if a else node.fx_total)
                count = additions[j]
                magnitude = abs(base) + variation[j]
                require(math.isfinite(magnitude), "force variation")
                slack = 0. if count < 2 else 4*(count+1)*math.ulp(magnitude)
                lo = max(lo, total-slack)
                hi = max(hi, total+slack)
            require(lo <= (rx, ry)[a] <= hi, "reported residual")
        ec = math.fsum(e.stored_energy for e in concrete)
        es = math.fsum(e.segment_energy for e in steel)
        reactions = [math.fsum(force[j] for j in group if j%2 == a)
                     for a in range(2) for group in (fixed, driven)]
        reaction_scales = [
            max(1., math.fsum(
                abs(nodes[j//2].fy_concrete if a else nodes[j//2].fx_concrete)
                + variation[j] for j in group if j%2 == a))
            for a in range(2) for group in (fixed, driven)
        ]
        vc = math.fsum(e.volume for e in concrete)
        vs = model.rebar.As*math.fsum(e.length for e in steel)
        for i, want in enumerate([ec, es, ec+es]+[0.]*6+reactions+[vc, vs]):
            close(vals[8+i], want, "global balance",
                  reaction_scales[i-9] if 9 <= i < 13 else 0.)
        if target:
            check_work(target, stiffness, reactions[1]+reactions[3], ec, es, vals[10])
            check_work(target, stiffness, vals[18]+vals[20], vals[8], vals[9], vals[10])
            tangent = stiffness
        else:
            require(not any(u), "nonzero displacement at prescribed zero load")
        # Blood accumulates steel into the concrete force before summing
        # reactions. Output rows add separately accumulated subtotals.
        for axis in (0, 1):
            for group_index, group in enumerate((fixed, driven)):
                dofs = [j for j in group if j%2 == axis]
                subtotal = math.fsum(nodes[j//2].fy_total if axis else nodes[j//2].fx_total
                                     for j in dofs)
                magnitude = math.fsum(
                    abs(nodes[j//2].fy_concrete if axis else nodes[j//2].fx_concrete)
                    + variation[j] for j in dofs)
                close(vals[17+2*axis+group_index], subtotal, "reaction sum", magnitude, 1e-12)
        steps.append(p.CoupledStepRecord(step, load, len(free), int(it), False,
                     *vals[4:], tuple(concrete), tuple(steel), tuple(nodes)))
    require(next(lines, None) is None and tangent is not None, "incomplete sparse history")
    for record in steps:
        close(record.tangent_condensed, tangent, "inconsistent sparse tangent")
    return tuple(steps)
