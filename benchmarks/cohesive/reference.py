"""Exact checkpoints for a 1 m bar with a central cohesive interface."""
from fractions import Fraction as Q

# N, micrometres, microjoules. EA/L = 10 N/µm. K A = 100 N/µm.
# A=1e-4 m², E=1e11 Pa, K=1e12 Pa/m, ft=1e7 Pa, Gc=5000 J/m².
# (end translation, opening, force, damage, dissipated energy)
CHECKPOINTS = (
    (0, 0, 0, 0, 0),
    (55, 5, 500, 0, 0),
    (110, 10, 1000, 0, 0),
    (555, 505, 500, Q(100, 101), 250000),
    (Q(555, 2), Q(505, 2), 250, Q(100, 101), 250000),
    (0, 0, 0, Q(100, 101), 250000),
    (555, 505, 500, Q(100, 101), 250000),
    (1000, 1000, 0, 1, 500000),
    (1150, 1150, 0, 1, 500000),
    (0, 0, 0, 1, 500000),
    (55, 55, 0, 1, 500000),
)


def cycle(parts):
    """Subdivide linear segments exactly, including two nested unloadings."""
    if type(parts) is not int or parts < 1:
        raise ValueError("positive number of intervals required")
    # The envelope is the line from (110 µm, 1000 N) to (1000 µm, 0 N).
    # All unloading lines pass through the origin and the last maximum.
    anchors = ((0, 0), (110, 1000), (Q(665, 2), 750), (133, 300),
               (266, 600), (0, 0), (Q(665, 2), 750), (555, 500),
               (Q(111, 2), 50), (555, 500), (Q(1555, 2), 250),
               (311, 100), (Q(1555, 2), 250), (1000, 0),
               (1150, 0), (0, 0), (55, 0))
    work = damage = loss = Q(0)
    rows = [(0, 0, 0, 0, 0, 0)]
    for (a, f), (b, g) in zip(anchors, anchors[1:]):
        for i in range(1, parts + 1):
            t = Q(i, parts)
            d = a + t * (b - a)
            force = f + t * (g - f)
            opening = d - force / 10
            old = rows[-1]
            work += (d - old[0]) * (force + old[2]) / 2
            stored = force * d / 2
            next_damage = 1 - force / (100 * opening) if opening else damage
            next_loss = work - stored
            if not (damage <= next_damage <= 1 and loss <= next_loss <= 500000):
                raise ValueError("inconsistent irreversible response")
            if next_damage == damage and next_loss != loss:
                raise ValueError("dissipation on an elastic branch")
            damage, loss = next_damage, next_loss
            rows.append((d, opening, force, damage, loss, work))
    if work != 500000 or loss != work or damage != 1:
        raise ValueError("incorrect fracture energy")
    return rows

def paths():
    """Retain the same critical maxima but omit intermediate breakpoints."""
    fine = cycle(1)
    return {
        "jump_to_failure": [fine[i] for i in (0, 14, 15, 16)],
        "partial_reloads": [fine[i] for i in (0, 2, 3, 4, 5, 7, 8, 10, 11, 14, 16)],
        "midpoint": [(*row, Q(row[0] * row[2], 2) + row[4]) for row in CHECKPOINTS],
        **{f"subdivide_{n}": cycle(n) for n in (1, 2, 4, 8, 16, 32, 64)},
    }
