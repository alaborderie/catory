"""Exact algebraic bounds for the ideal plane-stress tie on regular T3 grids.

Displacements and forces use SI units and node order j * (n + 1) + i.
Work is u^T K u, twice the stored energy.
"""

import argparse
from fractions import Fraction
from math import ceil, isfinite, isqrt


L = Fraction(4, 5)
H = Fraction(3, 20)
T_GROSS = Fraction(1, 10)
AS = Fraction(3, 10000)
T = T_GROSS - AS / H
EC = Fraction(30_000_000_000)
NU = Fraction(1, 5)
ES = Fraction(210_000_000_000)
EA = ES * AS
FY = Fraction(500_000_000)
U = Fraction(1, 25000)
K0 = (EC * T * H + EA) / L
GRIDS = ((4, 3), (12, 9), (36, 27), (36, 9), (12, 27))
NOTE = (
    "Only the ideal discrete linear algebraic error for a supplied raw "
    "displacement field is covered. No published Lot 2/3 results are "
    "certified because raw displacements are not archived."
)


def _spacing(n, m):
    if type(n) is not int or type(m) is not int:
        raise TypeError("grid dimensions must be integers")
    if n < 1 or m < 3 or m % 3 or m % 2 == 0:
        raise ValueError("expected n >= 1 and m a positive odd multiple of 3")
    return L / n, H / m


def _scalar(x):
    if type(x) not in (int, Fraction, str, float):
        raise TypeError("expected an integer, fraction, string or finite float")
    if isinstance(x, float) and not isfinite(x):
        raise ValueError("nonfinite scalar")
    return Fraction(x)


def sqrt_upper(q: Fraction, digits: int = 12) -> Fraction:
    """Smallest multiple of 10**(-digits) whose nonnegative square covers q."""
    q = _scalar(q)
    if type(digits) is not int or digits < 0 or q < 0:
        raise ValueError("expected nonnegative radicand and integer precision")
    scale = 10**digits
    numerator = q.numerator * scale**2
    root = isqrt(numerator // q.denominator)
    if root**2 * q.denominator < numerator:
        root += 1
    return Fraction(root, scale)


def sensitivity_bounds(n, m):
    """Bound nodal displacements for work <= K0 and homogeneous supports."""
    dx, dy = _spacing(n, m)
    c = 2 * K0 / (EC * T * dx * dy)
    X = dx * sqrt_upper(n * c)
    V = dy * sqrt_upper(m * c)
    G = dx * sqrt_upper(2 * (1 + NU) * n * c / m)
    Y = 2 * V + G + 2 * L * X / H
    nodes = (n + 1) * (m + 1)
    free_x = nodes - (m + 1) - (m // 3 + 1)
    free_y = nodes - 1
    C = free_x * X + free_y * Y
    return dict(X=X, Y=Y, V=V, G=G, C=C, free_x=free_x, free_y=free_y)


def _field(n, m, flip, values):
    _spacing(n, m)
    if type(flip) is not bool:
        raise TypeError("flip must be boolean")
    if len(values) != (n + 1) * (m + 1):
        raise ValueError("wrong number of displacement pairs")
    field = []
    for pair in values:
        if isinstance(pair, (str, bytes)):
            raise TypeError("expected a displacement pair")
        u, v = pair
        field.append((_scalar(u), _scalar(v)))
    return field


def assemble_ideal(n, m, flip, values):
    """Assemble internal forces and work without imposing boundary conditions."""
    field = _field(n, m, flip, values)
    dx, dy = _spacing(n, m)
    volume = T * dx * dy / 2
    normal = volume * EC / (1 - NU**2)
    shear = volume * EC / (2 * (1 + NU))
    forces = [[Fraction(0), Fraction(0)] for _ in field]
    work = Fraction(0)
    for j in range(m):
        # The centered bar cuts each triangle of this strip over half a cell.
        steel = EA * dx / 2 if j == m // 2 else 0
        for i in range(n):
            a = j * (n + 1) + i
            b, c, d = a + 1, a + n + 1, a + n + 2
            # Each right triangle is specified by its directed horizontal
            # and vertical legs. Their differences give the two T3 derivatives.
            if flip:
                legs = ((a, b, a, c), (c, d, b, d))
            else:
                legs = ((a, b, b, d), (c, d, a, c))
            for left, right, bottom, top in legs:
                ex = (field[right][0] - field[left][0]) / dx
                ey = (field[top][1] - field[bottom][1]) / dy
                gamma = (field[top][0] - field[bottom][0]) / dy
                gamma += (field[right][1] - field[left][1]) / dx
                xx = normal * (ex + NU * ey) + steel * ex
                yy = normal * (ey + NU * ex)
                xy = shear * gamma
                work += xx * ex + yy * ey + xy * gamma
                for start, end, fx, fy in (
                    (left, right, xx / dx, xy / dx),
                    (bottom, top, xy / dy, yy / dy),
                ):
                    forces[start][0] -= fx
                    forces[start][1] -= fy
                    forces[end][0] += fx
                    forces[end][1] += fy

    nodal = sum(u * fx + v * fy for (u, v), (fx, fy) in zip(field, forces))
    if nodal != work:
        raise ArithmeticError("work mismatch")
    moment = sum(
        (k % (n + 1)) * dx * fy - (k // (n + 1)) * dy * fx
        for k, (fx, fy) in enumerate(forces)
    )
    if moment or any(sum(component) for component in zip(*forces)):
        raise ArithmeticError("unbalanced internal forces or moment")
    return forces, work


def enclosure(n, m, flip, values):
    """Intersect residual, energy and affine bounds on the signed reaction."""
    trial = _field(n, m, flip, values)
    driven = set()
    adjusted = False
    for k, (u, v) in enumerate(trial):
        j, i = divmod(k, n + 1)
        if (i == 0 and u) or (k == 0 and v):
            raise ValueError("shifted support")
        if i == n and 3 * j >= 2 * m:
            if u not in (U, Fraction(float(U))):
                raise ValueError("invalid prescribed drive")
            driven.add(k)
            adjusted |= u != U
            trial[k] = (U, v)

    forces, work = assemble_ideal(n, m, flip, trial)
    reaction = sum(forces[k][0] for k in driven)
    rx = [abs(fx) for k, (fx, _) in enumerate(forces)
          if k % (n + 1) and k not in driven]
    ry = [abs(fy) for _, fy in forces[1:]]
    bounds = sensitivity_bounds(n, m)
    D = bounds["X"] * sum(rx) + bounds["Y"] * sum(ry)
    lo = max(Fraction(0), reaction - D, (work - D**2 / K0) / U)
    hi = min(U * K0, reaction + D, work / U)
    if lo > hi:
        raise ArithmeticError("empty reaction enclosure")
    return dict(lo=lo, hi=hi, reaction=reaction, work=work,
                max_free_residual=max(rx + ry), D=D, C=bounds["C"],
                drive_adjusted=adjusted, note=NOTE)


def regular_steel_stress_bound(n, m, *, fy=FY):
    """Check both steel caps for the ideal regular-grid linear minimizer.

    This does not certify continuum stress concentrations or Blood's nonlinear
    or plastic response, which requires its own state checks. Stresses are in
    Pa unless marked MPa, where they are rounded upward to 0.001 MPa.
    """
    dx, dy = _spacing(n, m)
    ell = dx / 2
    # Each horizontal leg on the two interior bar rows belongs to two T3s.
    h = 2 * dy
    B = ell * (EA + EC * T * h)
    R_min_upper_third = EC * T * H * U / (3 * L)
    sigma_direct = ES * sqrt_upper(U * K0 * U / B)
    sigma_diff = ES * U / L + ES * sqrt_upper(U * (K0 * U - R_min_upper_third) / B)
    if max(sigma_direct, sigma_diff) >= _scalar(fy):
        raise ValueError("both steel bounds must be strictly below yield")
    return dict(B=B, R_min_upper_third=R_min_upper_third,
                sigma_direct=sigma_direct, sigma_diff=sigma_diff,
                sigma_direct_mpa=Fraction(ceil(sigma_direct / 1000), 1000),
                sigma_diff_mpa=Fraction(ceil(sigma_diff / 1000), 1000))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", required=True)
    parser.parse_args()
    print(NOTE)
    print("Regular grids, ideal linear minimizer only")
    print("grid  C (rounded up)  direct (MPa)  affine difference (MPa)")
    for n, m in GRIDS:
        stress = regular_steel_stress_bound(n, m)
        print(f"{n}x{m}", ceil(sensitivity_bounds(n, m)["C"]),
              f"{float(stress['sigma_direct_mpa']):.3f}",
              f"{float(stress['sigma_diff_mpa']):.3f}")


if __name__ == "__main__":
    main()
