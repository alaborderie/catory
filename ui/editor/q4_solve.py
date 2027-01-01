"""Calcul Q4 de l'éditeur : solveur Python `catory.q4` et contrôles du résultat.

Le solveur Blood `plane` ne lit que des triangles T3. Un maillage Q4 passe par
`catory.solve_q4`, sous le même verrou et le même préflight que `plane`. Aucun
quadrangle n'est découpé en triangles. Le résultat nomme ce moteur
(`ENGINE catory.q4`).
"""

from fractions import Fraction
import math
from types import SimpleNamespace

from .model import AXIS_INDEX
from .solve import Q4_ENGINE, InputError, ResultError, SolveError, catory

# Mêmes ordres de grandeur que le contrôle mécanique T3 et que `catory.q4`.
SUPPORT_REL_TOL = 1e-12
BALANCE_REL_TOL = 1e-8
STRESS_REL_TOL = 1e-9
# Plancher d'arrondi, proportionnel aux grandeurs dont la différence est prise.
ROUNDOFF_REL = 1e-12


def check_q4_size(model):
    """Refuse avant le verrou un modèle au-delà de la limite dense du solveur."""
    free = 2 * len(model.nodes) - len(model.constraints)
    if free > catory.q4.DENSE_DOF_LIMIT:
        raise InputError(
            f"Q4 : {free} DDL libres, le solveur dense catory.q4 en accepte au "
            f"plus {catory.q4.DENSE_DOF_LIMIT}")


def _points_and_cells(model):
    points = tuple((node.x_m, node.y_m) for node in model.nodes)
    cells = tuple(tuple(node - 1 for node in quad.nodes) for quad in model.quads)
    return points, cells


def _applied_loads(forces):
    """Somme exacte des charges par DDL, indexé à partir de 0."""
    totals = {}
    for node, axis, value in forces:
        key = (node - 1, AXIS_INDEX[axis])
        totals[key] = totals.get(key, Fraction(0)) + Fraction(value)
    try:
        return {key: float(total) for key, total in totals.items()}
    except OverflowError:
        raise InputError("somme des charges hors plage f64") from None


def run_q4_solver(model, constraints, forces):
    """Résout avec `catory.solve_q4` et adapte le résultat au contrat éditeur."""
    points, cells = _points_and_cells(model)
    strain = model.hypothesis == "plane_strain"
    fixed = {(node - 1, AXIS_INDEX[axis]): value
             for node, axis, value in constraints}
    try:
        solved = catory.solve_q4(
            catory.MeshQ4(points, cells),
            young_Pa=model.material.E_Pa,
            poisson=model.material.nu,
            thickness_m=model.thickness_m,
            plane_strain=strain,
            fixed_dofs=fixed,
            nodal_forces=_applied_loads(forces),
        )
    except catory.ModelError as error:
        raise SolveError(
            f"modèle refusé par le solveur {Q4_ENGINE} : {error}") from error
    except catory.CatoryError as error:
        raise SolveError(f"échec du solveur {Q4_ENGINE} : {error}") from error
    stresses = solved.element_stresses_Pa
    result = SimpleNamespace(
        engine=Q4_ENGINE,
        hypothesis=model.hypothesis,
        # Factorisation directe : aucune itération.
        iterations=0,
        residual=solved.relative_residual,
        displacement=solved.displacements,
        reaction=solved.reactions,
        stress=[(sxx, syy, sxy) for sxx, syy, sxy, _ in stresses],
        von_mises=[row[3] for row in stresses],
    )
    if strain:
        # Même expression que `catory.q4`, qui ne renvoie pas szz.
        result.stress_zz = [
            model.material.nu * math.fsum((sxx, syy))
            for sxx, syy, _, _ in stresses]
    return result


def _noise_force(model, displacements):
    largest = max(
        (abs(value) for row in displacements for value in row), default=0.0)
    return ROUNDOFF_REL * model.material.E_Pa * model.thickness_m * largest


def check_q4_balance(model, constraints, forces, data):
    """Appuis, DDL libres et équilibre global, contre les charges du modèle.

    `data` est la sortie de `validate_result`. Avec `r = K u - f`, la somme
    `r + f` des efforts internes a une résultante et un moment nuls.
    """
    displacements = data["displacements"]
    reactions = data["reactions"]
    applied = _applied_loads(forces)
    fixed = {(node - 1, AXIS_INDEX[axis]): value
             for node, axis, value in constraints}
    largest_u = max(
        (abs(value) for row in displacements for value in row), default=0.0)
    for (node, axis), value in fixed.items():
        limit = SUPPORT_REL_TOL * max(abs(value), largest_u)
        if abs(displacements[node][axis] - value) > limit:
            raise ResultError(
                f"appui non respecté au nœud {node + 1}, axe {'xy'[axis]}")

    internal = [
        [reactions[node][axis] + applied.get((node, axis), 0.0)
         for axis in (0, 1)]
        for node in range(len(model.nodes))
    ]
    noise = _noise_force(model, displacements)
    magnitudes = [abs(value) for row in internal for value in row]
    magnitudes += [abs(value) for value in applied.values()]
    limit = BALANCE_REL_TOL * max(magnitudes, default=0.0) + noise
    for node, row in enumerate(reactions):
        for axis in (0, 1):
            if (node, axis) not in fixed and abs(row[axis]) > limit:
                raise ResultError(
                    f"équilibre non vérifié au DDL libre du nœud {node + 1}, "
                    f"axe {'xy'[axis]} : {row[axis]!r} N")

    for axis in (0, 1):
        total = math.fsum(row[axis] for row in internal)
        scale = math.fsum(abs(row[axis]) for row in internal)
        if abs(total) > BALANCE_REL_TOL * scale + noise:
            raise ResultError(
                f"équilibre global non vérifié en {'xy'[axis]} : {total!r} N")
    # Moment au centre du maillage : sans effet si la résultante est nulle.
    center_x = math.fsum(node.x_m for node in model.nodes) / len(model.nodes)
    center_y = math.fsum(node.y_m for node in model.nodes) / len(model.nodes)
    terms = []
    length = 0.0
    for node, (fx, fy) in zip(model.nodes, internal):
        dx, dy = node.x_m - center_x, node.y_m - center_y
        terms += [dx * fy, -dy * fx]
        length = max(length, abs(dx), abs(dy))
    moment = math.fsum(terms)
    scale = max(
        math.fsum(map(abs, terms)),
        length * math.fsum(abs(value) for row in internal for value in row))
    if abs(moment) > BALANCE_REL_TOL * scale + noise * length:
        raise ResultError(
            f"équilibre global non vérifié en moment : {moment!r} N·m")


def check_q4_mechanics(model, constraints, forces, data):
    """Contrôle complet sans résolution : équilibre, `K u - f` et contraintes.

    Les raideurs élémentaires et les gradients sont ceux de `catory.q4`.
    """
    engine = catory.q4
    if data["iterations"] != 0 or data["residual"] > engine._RESIDUAL_LIMIT:
        raise ResultError(
            "ligne SOLVE incompatible avec le solveur direct catory.q4 : "
            f"{data['iterations']} itérations, résidu {data['residual']!r}")
    check_q4_balance(model, constraints, forces, data)
    points, cells = _points_and_cells(model)
    displacements = data["displacements"]
    strain = model.hypothesis == "plane_strain"
    young, nu = model.material.E_Pa, model.material.nu
    c11, c12, c33 = engine._elastic_matrix_unit(nu, strain)
    terms = [[[], []] for _ in model.nodes]
    for index, cell in enumerate(cells):
        ke = engine._element_stiffness(
            points, cell, c11, c12, c33, model.thickness_m, index, young=young)
        local = [displacements[node][axis] for node in cell for axis in (0, 1)]
        for row, stiffness in enumerate(ke):
            terms[cell[row // 2]][row % 2] += [
                k * u for k, u in zip(stiffness, local)]

        dndx, dndy, _ = engine._reference_gradients(points, cell, 0.0, 0.0, index)
        ux = [displacements[node][0] for node in cell]
        uy = [displacements[node][1] for node in cell]
        exx_terms = [d * u for d, u in zip(dndx, ux)]
        eyy_terms = [d * u for d, u in zip(dndy, uy)]
        gamma_terms = ([d * u for d, u in zip(dndy, ux)]
                       + [d * u for d, u in zip(dndx, uy)])
        exx, eyy = math.fsum(exx_terms), math.fsum(eyy_terms)
        sxx = young * math.fsum((c11 * exx, c12 * eyy))
        syy = young * math.fsum((c12 * exx, c11 * eyy))
        sxy = young * (c33 * math.fsum(gamma_terms))
        expected = [sxx, syy, sxy]
        actual = list(data["stresses"][index])
        if strain:
            expected.append(nu * math.fsum((sxx, syy)))
            actual.append(data["stress_zz"][index])
        magnitude = math.fsum(map(abs, exx_terms + eyy_terms + gamma_terms))
        limit = (STRESS_REL_TOL * max(map(abs, expected))
                 + ROUNDOFF_REL * young * max(c11, c12, c33) * magnitude)
        if any(abs(a - b) > limit for a, b in zip(actual, expected)):
            raise ResultError(
                f"contraintes du quadrangle {index + 1} incohérentes avec les "
                "déplacements")

    applied = _applied_loads(forces)
    internal = [[math.fsum(row[0]), math.fsum(row[1])] for row in terms]
    scale = max(
        [abs(value) for row in internal for value in row]
        + [abs(value) for value in applied.values()], default=0.0)
    for node, row in enumerate(terms):
        for axis in (0, 1):
            expected = internal[node][axis] - applied.get((node, axis), 0.0)
            limit = (BALANCE_REL_TOL * scale
                     + ROUNDOFF_REL * math.fsum(map(abs, row[axis])))
            if abs(data["reactions"][node][axis] - expected) > limit:
                raise ResultError(
                    f"réaction incohérente au nœud {node + 1}, "
                    f"axe {'xy'[axis]}")
