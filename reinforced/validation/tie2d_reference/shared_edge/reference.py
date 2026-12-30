"""Exact plane-stress T3 reference for a bar on two shared mesh edges."""

import argparse
import json
from fractions import Fraction


L = Fraction(4, 5)
H = Fraction(3, 20)
NX, NY = 2, 6
DX, DY = L / NX, H / NY
T_GROSS = Fraction(1, 10)
AS = Fraction(3, 10_000)
T_NET = T_GROSS - AS / H
EC = 30_000_000_000
NU = Fraction(1, 5)
ES = 210_000_000_000
EA = ES * AS
U = Fraction(1, 25_000)
NODES = tuple((i * DX, j * DY) for j in range(NY + 1) for i in range(NX + 1))
NDOF = 2 * len(NODES)
BAR_EDGES = ((9, 10), (10, 11))

# Fixed before comparison with numerical results.
REACTION_REL_TOL = Fraction(1, 10**10)
BAR_UM_REL_TOL = Fraction(1, 10**10)
ENERGY_REL_TOL = Fraction(1, 10**10)
FREE_RESIDUAL_REL_TOL = Fraction(1, 10**11)
SUPPORT_DISP_REL_TOL = Fraction(1, 10**14)
TOLERANCES = {
    "reaction_rel": REACTION_REL_TOL,
    "bar_um_rel": BAR_UM_REL_TOL,
    "energy_rel": ENERGY_REL_TOL,
    "free_residual_rel": FREE_RESIDUAL_REL_TOL,
    "support_disp_rel": SUPPORT_DISP_REL_TOL,
}


def _triangles(flip):
    for j in range(NY):
        for i in range(NX):
            a = 3 * j + i
            b, c, d = a + 1, a + 3, a + 4
            if flip:
                yield a, b, c
                yield b, d, c
            else:
                yield a, b, d
                yield a, d, c


def _assemble(count, flip):
    stiffness = [[Fraction(0)] * NDOF for _ in range(NDOF)]
    twice_area = DX * DY
    volume = T_NET * twice_area / 2
    normal = EC / (1 - NU**2)
    shear = EC / (2 * (1 + NU))
    for triangle in _triangles(flip):
        # Columns of B in (epsilon_xx, epsilon_yy, gamma_xy) order.
        columns = []
        for k, node in enumerate(triangle):
            x1, y1 = NODES[triangle[(k + 1) % 3]]
            x2, y2 = NODES[triangle[(k + 2) % 3]]
            gx = (y1 - y2) / twice_area
            gy = (x2 - x1) / twice_area
            columns.append((2 * node, gx, 0, gy))
            columns.append((2 * node + 1, 0, gy, gx))
        for col, ex, ey, gamma in columns:
            sx = normal * (ex + NU * ey)
            sy = normal * (ey + NU * ex)
            tau = shear * gamma
            for row, bx, by, bs in columns:
                stiffness[row][col] += volume * (bx * sx + by * sy + bs * tau)

    axial = count * EA / DX
    for left, right in BAR_EDGES:
        p, q = 2 * left, 2 * right
        stiffness[p][p] += axial
        stiffness[q][q] += axial
        stiffness[p][q] -= axial
        stiffness[q][p] -= axial
    for r in range(NDOF):
        for c in range(r):
            if stiffness[r][c] != stiffness[c][r]:
                raise ArithmeticError(f"Asymmetric stiffness at ({r}, {c})")
    return stiffness


def _solve_spd(matrix, rhs):
    """Eliminate in place without row swaps so each pivot must be positive."""
    n = len(rhs)
    for k in range(n):
        pivot = matrix[k][k]
        if pivot <= 0:
            raise ArithmeticError(f"Nonpositive reduced stiffness pivot at {k}")
        for i in range(k + 1, n):
            if not matrix[i][k]:
                continue
            multiplier = matrix[i][k] / pivot
            for j in range(k + 1, n):
                matrix[i][j] -= multiplier * matrix[k][j]
            rhs[i] -= multiplier * rhs[k]
    for i in reversed(range(n)):
        upper = sum(matrix[i][j] * rhs[j] for j in range(i + 1, n))
        rhs[i] = (rhs[i] - upper) / matrix[i][i]
    return rhs


def solve_case(count: int, flip: bool, full: bool) -> dict:
    """Solve the fixed tie with one bar contribution per interval.

    count=0 and count=2 are witness-only stiffness mutations at unchanged net
    concrete volume to quantify omission and double-count separation. They
    are never valid physical solver inputs.
    """
    if not isinstance(count, int) or isinstance(count, bool):
        raise TypeError("count must be an integer")
    if count not in (0, 1, 2):
        raise ValueError("count must be 0, 1 or 2")
    if not isinstance(flip, bool) or not isinstance(full, bool):
        raise TypeError("flip and full must be booleans")

    stiffness = _assemble(count, flip)
    driven = tuple(2 * (3 * j + NX) for j in range(NY + 1) if full or 3 * j >= 2 * NY)
    fixed = {6 * j for j in range(NY + 1)} | {1}
    free = [k for k in range(NDOF) if k not in fixed and k not in driven]
    reduced = [[stiffness[i][j] for j in free] for i in free]
    rhs = [-U * sum(stiffness[i][j] for j in driven) for i in free]
    u = [Fraction(0)] * NDOF
    for k in driven:
        u[k] = U
    for k, displacement in zip(free, _solve_spd(reduced, rhs)):
        u[k] = displacement
    f = tuple(sum(a * b for a, b in zip(row, u)) for row in stiffness)
    right_N = tuple(f[k] for k in driven)
    reaction = sum(right_N)
    bar_um = tuple(10**6 * (u[2 * b] - u[2 * a]) for a, b in BAR_EDGES)

    if any(f[k] != 0 for k in free):
        raise ArithmeticError("Nonzero free residual")
    moment = sum(x * f[2 * i + 1] - y * f[2 * i] for i, (x, y) in enumerate(NODES))
    if sum(f[::2]) != 0 or sum(f[1::2]) != 0 or moment != 0:
        raise ArithmeticError("Global force or moment imbalance")
    if sum(a * b for a, b in zip(u, f)) != U * reaction:
        raise ArithmeticError("Work-energy identity failed")
    if full and (reaction != 22_050 + 3_150 * count or bar_um != (20, 20)):
        raise ArithmeticError("Uniform extension check failed")

    return {
        "count": count,
        "flip": flip,
        "full": full,
        "R": reaction,
        "R_float": float(round(reaction, 12)),
        "energy_total": U * reaction / 2,
        "bar_um": bar_um,
        "right_N": right_N,
        "u": tuple(u),
        "f": f,
    }


def reference_table():
    """Return twelve exact cases, with uniform loading first."""
    return [
        solve_case(count, flip, full)
        for full in (True, False)
        for flip in (False, True)
        for count in (0, 1, 2)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-table", action="store_true", help="print JSON case summaries")
    args = parser.parse_args()
    if args.print_table:
        summaries = [
            {key: value for key, value in case.items() if key not in ("u", "f")}
            for case in reference_table()
        ]
        print(json.dumps(summaries, default=lambda value: float(round(value, 12)), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
