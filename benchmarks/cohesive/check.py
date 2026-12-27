"""Compare SI results of a central interface with the exact reference paths."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class State:
    force_n: float
    reaction_n: float
    opening_m: float
    damage: float
    stored_j: float
    dissipated_j: float
    work_j: float
    displacements_m: tuple


LIMITS = dict(force_n=1e-7, reaction_n=1e-7, opening_m=1e-13,
              damage=1e-10, stored_j=1e-10, dissipated_j=1e-10,
              work_j=1e-10, balance_j=1e-10, displacement_m=1e-13)


def check_path(reference, states, parts):
    """Each half contains parts uniform elements. The two interface nodes coincide initially."""
    if len(states) != len(reference) or not reference or parts < 1:
        raise ValueError("incomplete cohesive history or invalid mesh")
    maxima = dict.fromkeys(LIMITS, 0.)
    previous_damage = previous_loss = 0.
    for index, (row, state) in enumerate(zip(reference, states), 1):
        d, opening, force, damage, loss, work = map(float, row)
        u = state.displacements_m
        if len(u) != 2 * parts + 2 or not all(map(math.isfinite, u)):
            raise ValueError(f"step {index}: invalid nodal field")
        if not (previous_damage - LIMITS["damage"] <= state.damage <= 1
                and state.damage >= 0 and state.dissipated_j >= 0
                and state.dissipated_j >= previous_loss - LIMITS["dissipated_j"]):
            raise ValueError(f"step {index}: invalid damage or dissipation")
        previous_damage, previous_loss = state.damage, state.dissipated_j
        jump = opening * 1e-6
        extension = (d - opening) * 1e-6
        displacements = [extension * i / (2 * parts) for i in range(parts + 1)]
        displacements += [jump + extension * (parts + i) / (2 * parts)
                          for i in range(parts + 1)]
        errors = dict(
            force_n=abs(state.force_n - force), reaction_n=abs(state.reaction_n + force),
            opening_m=abs(state.opening_m - jump), damage=abs(state.damage - damage),
            stored_j=abs(state.stored_j - (work - loss) * 1e-6),
            dissipated_j=abs(state.dissipated_j - loss * 1e-6),
            work_j=abs(state.work_j - work * 1e-6),
            balance_j=abs(state.work_j - state.stored_j - state.dissipated_j),
            displacement_m=max(abs(a - b) for a, b in zip(u, displacements)))
        for key, error in errors.items():
            if not math.isfinite(error) or error > LIMITS[key]:
                raise ValueError(f"step {index}: {key} error {error} exceeds {LIMITS[key]}")
            maxima[key] = max(maxima[key], error)
    return maxima
