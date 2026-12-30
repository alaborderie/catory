"""Exact plane-stress reaction bounds from two integer witness vectors."""

import argparse
import fcntl
import hashlib
import json
import time
from collections import defaultdict
from contextlib import ExitStack
from fractions import Fraction as F
from math import comb, lcm
from pathlib import Path

L, H, T_gross, As = F(4, 5), F(3, 20), F(1, 10), F(3, 10000)
Ec, nu, Es, U = 30_000_000_000, F(1, 5), 210_000_000_000, F(1, 25000)
t_net = T_gross - As / H
b, a, h = L / H, F(1, 10) / H, F(3, 40) / H
F_SCALE = Ec * t_net * H * U / L
STEEL_RATIO = Es * As / (Ec * t_net * H)
SCALE = 10**10
DATA = Path(__file__).with_name("data")
FIXTURES = {
    "lower": (245, "961ee6b87e489d05f210d8a3dfd4916cb7e4df49dacd8041e98641f77a6c6993"),
    "upper": (408, "716245a6ad1574b5f651440a0d09a6526d08741dfe0f98e6a6ee216e0133c688"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_model_conformity():
    require((L, H, T_gross, As, t_net) == (F("0.8"), F("0.15"), F("0.1"),
                                          F("0.0003"), F(49, 500)), "geometry")
    require((Ec, nu, Es, U) == (30 * 10**9, F("0.2"), 210 * 10**9, F("0.00004")),
            "materials or loading")
    require((b, a, h, F_SCALE, STEEL_RATIO) == (F(16, 3), F(2, 3), F(1, 2),
                                               22050, F(1, 7)), "normalization")
    return dict(b=b, a=a, h=h, t_net=t_net, F_SCALE=F_SCALE, STEEL_RATIO=STEEL_RATIO)


def read_fixture(kind):
    size, expected = FIXTURES[kind]
    raw = (DATA / (kind + ".json")).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == expected, kind + " SHA-256")
    values = json.loads(raw)
    require(isinstance(values, list) and len(values) == size
            and all(type(x) is int for x in values), kind + " coefficient vector")
    return values, digest


def accumulate(poly, key, value):
    total = poly.get(key, 0) + value
    if total:
        poly[key] = total
    else:
        poly.pop(key, None)


def add_scaled(poly, other, weight):
    for key, value in other.items():
        accumulate(poly, key, weight * value)
    return poly


# A vertical shape is a canonical tuple of (knot, degree, multiplier).
# Horizontal factors use ordinary powers and are stored as (degree, multiplier).
def shape(*terms):
    out = {}
    for c, j, weight in terms:
        accumulate(out, (F(c), j), F(weight))
    return tuple((c, j, out[c, j]) for c, j in sorted(out))


def spline(c, w, degree, order, scale):
    return shape(*((c + i*w, degree, scale * (-1)**i * comb(order, i))
                   for i in range(order + 1)))


def bubble(c, w, degree):
    # t^d (1-t)^d on [0,1], t=(s-c)/w. The quartic carries an extra w.
    return shape(*((c + end*w, degree + i,
                    (-1)**(i if not end else degree + 1) * comb(degree, i)
                    / w**(i + 1))
                   for end in (0, 1) for i in range(degree + 1)))


def terms(kind):
    powers = (2, 3, 5, 9, 16, 30, 60)
    if kind == "upper":
        yield ((1, 1),), shape((0, 0, 1)), 0
        for m in (1, *powers):
            for d in range(1, 5):
                left = [(0, j, comb(d, j) * (-1)**j * a**(d-j)) for j in range(d+1)]
                yield ((m, 1),), shape(*left, (a, d, -(-1)**d)), 0
        grid = [(0, j) for j in range(5)]
        grid.extend((c, j) for c in (h, a) for j in range(1, 4))
        for m in (0, 1, *powers):
            for c, j in grid:
                vertical = shape((c, j, 1))
                if m >= 2:
                    yield ((1, -1), (m, 1)), vertical, 0
                if m or j:
                    yield ((m, 1),), vertical, 1
    else:
        constant = ((0, 1),)
        yield constant, shape((a, 2, F(3, 2))), 2
        for d in range(3, 6):
            yield constant, shape((a, d, F(3**(d-1), d)), (a, 2, F(-3, 2))), 2
        grid = [(0, j) for j in range(2, 6)] + [(h, j) for j in range(1, 5)]
        for m in powers:
            for c, j in grid + [(a, 4), (a, 5)]:
                slope = j * (1-c)**(j-1)
                correction = 3*slope - 18*(1-c)**j
                vertical = shape((c, j, 1), (a, 2, F(3, 2)*(correction-slope)),
                                 (a, 3, -3*correction))
                yield ((0, 1), (m, -m-1), (m+1, m)), vertical, 2

    for level in range(8):
        w, n = F(1, 6 * 2**level), 32 * 2**level
        for m in (n//2, n, 2*n):
            if kind == "upper":
                single, paired = ((m, 1),), ((m, 1), (2*m, -1))
                yield single, spline(a-2*w, w, 1, 2, 1/w), 0
                yield single, spline(a-3*w, w, 2, 3, 1/w**2), 0
                if m == n:
                    for c in (a-w, a):
                        yield single, bubble(c, w, 1), 1
                        yield (single if c < a else paired), bubble(c, w, 1), 0
                for c in (a-2*w, a-w, a):
                    hat = spline(c, w, 1, 2, 1/w)
                    yield single, hat, 1
                    if c != a-2*w:
                        yield paired, hat, 0
            else:
                edge = ((m, m+1), (m+1, -m))
                interior = ((0, 1), (m, -m-1), (m+1, m))
                if level < 5 and m == n:
                    yield interior, shape((h, 1, 1), (h, 2, -2/w), (h, 3, 1/w**2),
                                          (h+w, 2, -1/w), (h+w, 3, -1/w**2)), 2
                    for c in (h-2*w, h-w):
                        yield interior, spline(c, w, 2, 3, 1/w), 2
                yield edge, bubble(a, w, 2), 2
                if level:
                    yield interior, bubble(a-w, w, 2), 2
                    yield edge, bubble(a+w, w, 2), 2
                    yield edge, spline(a, w, 2, 3, 1/w), 2
                for c in (a-2*w, a-w, a-3*w):
                    yield interior, spline(c, w, 2, 3, 1/w), 2


def basis(kind):
    ordered = list(dict.fromkeys(terms(kind)))
    require(len(ordered) == FIXTURES[kind][0], kind + " basis size")
    return ordered


def assemble(kind, coefficients):
    return expand_strips(kind, basis(kind), coefficients)


def expand_strips(kind, ordered, coefficients):
    require(len(ordered) == len(coefficients), kind + " dimension")
    knots = {F(0), h, a, F(1)}
    by_knot = defaultdict(dict)
    for (horizontal, vertical, mode), value in zip(ordered, coefficients):
        for c, degree, weight in vertical:
            knots.add(c)
            for p, factor in horizontal:
                accumulate(by_knot[c], (mode, p, degree), F(value, SCALE)*weight*factor)
    knots = sorted(knots)
    fields = []
    for start in knots[:-1]:
        components = ({}, {}, {})
        for c, contributions in by_knot.items():
            if c > start:
                continue
            for (mode, p, degree), coefficient in contributions.items():
                for q in range(degree + 1):
                    shift = comb(degree, q) * (start-c)**(degree-q)
                    accumulate(components[mode], (p, q), coefficient * shift)
        fields.append(components[:2] if kind == "upper" else components[2])
    return knots, fields

def diff_r(poly):
    return {(p-1, q): p*v for (p, q), v in poly.items() if p and v}


def diff_s(poly):
    return {(p, q-1): q*v for (p, q), v in poly.items() if q and v}


def eval_r(poly, value):
    out = {}
    for (p, q), coefficient in poly.items():
        accumulate(out, q, coefficient * value**p)
    return out


def eval_s(poly, value):
    out = {}
    for (p, q), coefficient in poly.items():
        accumulate(out, p, coefficient * value**q)
    return out


def integrate_strip_product(left, right, width):
    """Clear denominators once, then convolve with integer arithmetic."""
    if not left or not right:
        return F(0)
    width = F(width)
    denominator = lcm(*(x.denominator for field in (left, right) for x in field.values()))
    degree = sum(max(q for p, q in field) for field in (left, right))
    moments = [width**j / j for j in range(1, degree+2)]
    common = lcm(*(x.denominator for x in moments))
    weights = [int(x * common) for x in moments]
    rows = defaultdict(int)
    rhs = [(p, q, int(x*denominator)) for (p, q), x in right.items()]
    for (p, q), x in left.items():
        factor = int(x*denominator)
        for i, j, y in rhs:
            rows[p+i+1] += factor * y * weights[q+j]
    return sum((F(value, k) for k, value in rows.items()), F(0)) / (common*denominator**2)


def line_square(trace):
    line = {(p, 0): x for p, x in trace.items()}
    return integrate_strip_product(line, line, 1)


def strips(knots, fields):
    require(len(knots) == len(fields)+1 and knots[0] == 0 and knots[-1] == 1
            and h in knots and a in knots and all(isinstance(x, (int, F)) for x in knots),
            "partition")
    for start, end, field in zip(knots, knots[1:], fields):
        require(start < end, "strip width")
        require(all(type(p) is int and type(q) is int and min(p, q) >= 0
                    and type(x) in (int, F) for poly in field for (p, q), x in poly.items()),
                "exact polynomial required")
        yield start, F(end-start), field


def verify_upper_polys(knots, fields):
    energy = F(0)
    previous = None
    for start, width, (u, v) in strips(knots, fields):
        require(not eval_r(u, 0), "left displacement")
        if start >= a:
            require(eval_r(u, 1) == {0: 1}, "driven trace")
        e = diff_r(u)
        if previous is not None:
            require(previous[:2] == (eval_s(u, 0), eval_s(v, 0)), "displacement jump")
        if start == h:
            bar = eval_s(e, 0)
            require(previous[2] == bar, "bar strain jump")
            energy += STEEL_RATIO * line_square(bar)
        previous = eval_s(u, width), eval_s(v, width), eval_s(e, width)
        f = add_scaled({}, diff_s(v), b)
        g = add_scaled(diff_r(v), diff_s(u), b)
        energy += (integrate_strip_product(e, e, width)
                   + 2*nu*integrate_strip_product(e, f, width)
                   + integrate_strip_product(f, f, width)) / (1-nu**2)
        energy += integrate_strip_product(g, g, width) / (2*(1+nu))
    return F_SCALE * energy


def airy_stress(phi):
    return (diff_s(diff_s(phi)), add_scaled({}, diff_r(diff_r(phi)), 1/b**2),
            add_scaled({}, diff_r(diff_s(phi)), -1/b))


def bar_force(jump):
    force = {}
    for p, value in jump.items():
        moment = b * value / (p+1)
        accumulate(force, 0, moment)
        accumulate(force, p+1, -moment)
    return force


def verify_bar(force, jump):
    require(sum(force.values()) == 0, "bar end force")
    derivative = {p-1: p*x for p, x in force.items() if p and x}
    require(not add_scaled(derivative, jump, b), "bar equilibrium")


def verify_lower_polys(knots, stresses):
    energy = work = F(0)
    previous = None
    for start, width, (x, y, shear) in strips(knots, stresses):
        require(not add_scaled(diff_s(shear), diff_r(x), 1/b), "axial equilibrium")
        require(not add_scaled(diff_s(y), diff_r(shear), 1/b), "vertical equilibrium")
        require(not eval_r(shear, 0) and not eval_r(shear, 1), "end shear")
        right = eval_r(x, 1)
        if start < a:
            require(not right, "undriven traction")
        else:
            work += sum(v * width**(j+1) / (j+1) for j, v in right.items())
        normal, tangent = eval_s(y, 0), eval_s(shear, 0)
        if previous is None:
            require(not normal and not tangent, "bottom traction")
        else:
            require(normal == previous[0], "normal jump")
            if start == h:
                jump = add_scaled(tangent, previous[1], -1)
                force = bar_force(jump)
                verify_bar(force, jump)
                energy += line_square(force) / STEEL_RATIO
            else:
                require(tangent == previous[1], "shear jump")
        previous = eval_s(y, width), eval_s(shear, width)
        energy += (integrate_strip_product(x, x, width)
                   - 2*nu*integrate_strip_product(x, y, width)
                   + integrate_strip_product(y, y, width)
                   + 2*(1+nu)*integrate_strip_product(shear, shear, width))
    require(not any(previous), "top traction")
    require(work == 1, "unit normalization")
    require(energy > 0, "complementary energy")
    return F_SCALE / energy


def outward(value, up):
    cents = -((-value*100)//1) if up else (value*100)//1
    return f"{'-' if cents < 0 else ''}{abs(cents)//100}.{abs(cents)%100:02d}"


def compare_intervals(p, q, lower, upper, target_rel=F(1, 100)):
    inputs = p, q, lower, upper, target_rel
    require(all(type(x) in (int, F) for x in inputs), "exact intervals required")
    p, q, lower, upper, tol = map(F, inputs)
    require(p <= q and 0 < lower <= upper and 0 <= tol < 1, "invalid intervals")
    conformity = "contradiction" if q < lower else "undecided" if p < lower else "pass"
    if p >= (1-tol)*upper and q <= (1+tol)*lower:
        accuracy = "pass"
    elif q < (1-tol)*lower or p > (1+tol)*upper:
        accuracy = "fail"
    else:
        accuracy = "undecided"
    if conformity == "contradiction":
        verdict = "contradiction"
    elif accuracy == "fail":
        verdict = "fail"
    elif conformity == accuracy == "pass":
        verdict = "conditional_pass"
    else:
        verdict = "undecided"
    low = p / (upper if p >= 0 else lower) - 1
    high = q / (lower if q >= 0 else upper) - 1
    return dict(conformity=conformity, accuracy=accuracy, verdict=verdict,
                conformity_anomaly=conformity == "contradiction",
                relative_gap=(low, high),
                gap_percent=(outward(100*low, False), outward(100*high, True)))


def check_conforming_reaction(R_h, R_lower, R_upper, target_rel=F(1, 100)):
    return compare_intervals(R_h, R_h, R_lower, R_upper, target_rel)


def lot2_summary(path, lower, upper):
    report = json.loads(path.read_bytes(), parse_float=F)
    require(report["status"] == "complete" and report["dry_run"] is False
            and len(report["runs"]) == 3, "incomplete Lot 2 report")
    summary = {"scope": "Reported reactions only, without raw-displacement algebraic certification."}
    for key in ("standard_36x27", "flipped_36x27"):
        values = [run["solved"][key]["sparse"]["driven_x"] for run in report["runs"]]
        require(all(type(x) in (int, F) and x == values[0] and x > 0 for x in values),
                key + " inconsistent repeats")
        summary[key] = dict(reaction_N=values[0],
                            **check_conforming_reaction(values[0], lower, upper))
    return summary


def verify_bracket():
    report = {"model": verify_model_conformity()}
    for kind in ("lower", "upper"):
        coefficients, digest = read_fixture(kind)
        knots, fields = assemble(kind, coefficients)
        if kind == "lower":
            lower = verify_lower_polys(knots, [airy_stress(phi) for phi in fields])
            reaction = lower
        else:
            upper = verify_upper_polys(knots, fields)
            reaction = upper
        report[kind] = dict(sha256=digest, exact_N=reaction,
                            outward_N=outward(reaction, kind == "upper"))
    require(F("14605.65") <= lower <= upper <= F("14665.05"), "reaction bracket")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, help="shared campaign lock path")
    parser.add_argument("--min-mem-gib", type=F, default=F(4))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lot2-results", type=Path)
    args = parser.parse_args()
    with ExitStack() as stack:
        if args.lock:
            lock = stack.enter_context(args.lock.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(args.min_mem_gib >= 0, "negative memory threshold")
        if args.min_mem_gib:
            available = next((int(line.split()[1]) for line in
                              Path("/proc/meminfo").read_text().splitlines()
                              if line.startswith("MemAvailable:")), 0)
            require(available >= args.min_mem_gib * 2**20, "insufficient available memory")
        start = time.monotonic()
        report = verify_bracket()
        if args.lot2_results:
            report["lot2"] = lot2_summary(args.lot2_results, report["lower"]["exact_N"],
                                          report["upper"]["exact_N"])
        report["wall_seconds"] = time.monotonic() - start
        payload = json.dumps(report, default=str, indent=2) + "\n"
        if args.out:
            args.out.write_text(payload, encoding="utf-8")
        else:
            print(payload, end="")


if __name__ == "__main__":
    main()
