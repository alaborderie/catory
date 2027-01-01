"""Provenance locale des calculs de l'éditeur, sans authentification."""

from hashlib import sha256
import importlib
from io import BytesIO
import json
import math
from pathlib import Path
import stat
from types import SimpleNamespace

from . import solve
from .model import (
    EditorModel, ModelError, OutputError, _atomic_write, _atomic_write_many,
    _loads_strict_json,
)
from .solve import (
    MAX_MODEL_BYTES, MAX_RESULT_BYTES, Q4_ENGINE, RESULT_HEADER,
    RESULT_HEADER_V2, RESULT_HEADER_V3, RESULT_HEADER_V4, SolveError, _refuse_path_collision, load_model, parse_factor,
)

PROVENANCE_FORMAT = "catory-editor-provenance"
PROVENANCE_VERSION = 1
PROVENANCE_VERSION_V2 = 2
PROVENANCE_VERSION_V3 = 3
PROVENANCE_VERSION_V4 = 4
PROVENANCE_INTEGRITY = "unauthenticated-sha256"
PROVENANCE_ROLES = ("A", "B", "single")
MAX_BUNDLE_BYTES = 128 * 1024 * 1024

_KEYS = {
    "format", "version", "integrity", "role", "factor", "model_sha256",
    "result_format", "result_sha256", "binding_sha256", "model",
}


class ProvenanceError(SolveError):
    """Paquet invalide ou incompatible avec les entrées attendues."""


def _result_bytes(text, version=PROVENANCE_VERSION):
    if (not isinstance(text, str) or len(text) > MAX_RESULT_BYTES
            or not text.isascii()):
        raise ProvenanceError(f"résultat V{version} non ASCII ou trop volumineux")
    return text.encode("ascii")


def parse_result_v1(text, expected_model):
    if expected_model.hypothesis != "plane_stress":
        raise ProvenanceError("résultat V1 incompatible avec les déformations planes")
    if expected_model.quads:
        raise ProvenanceError("résultat V1 incompatible avec un maillage Q4")
    return parse_result(text, expected_model)


def parse_result(text, expected_model):
    """Relit les champs et exige la sérialisation canonique du solveur."""
    strain = expected_model.hypothesis == "plane_strain"
    axisymmetric = expected_model.hypothesis == "axisymmetric"
    version, header, _ = _contract(expected_model)
    _result_bytes(text, version)
    label = f"V{version}"
    cursor = 0

    def line():
        nonlocal cursor
        end = text.find("\n", cursor)
        if end < 0:
            raise ProvenanceError(f"résultat {label} tronqué ou LF final absent")
        value = text[cursor:end]
        cursor = end + 1
        return value

    def expect(value):
        if line() != value:
            raise ProvenanceError(f"résultat {label} incompatible, attendu {value!r}")

    def numbers(width):
        fields = line().split(" ", width)
        if len(fields) != width:
            raise ProvenanceError(f"ligne numérique {label} invalide")
        return [float(field) for field in fields]

    expect(header)
    quad = bool(expected_model.quads)
    if quad:
        expect(f"ENGINE {Q4_ENGINE}")
        expect(f"HYPOTHESIS {expected_model.hypothesis}")
    elif strain:
        expect("HYPOTHESIS plane_strain")
    elif axisymmetric:
        expect("HYPOTHESIS axisymmetric")
    nodes = len(expected_model.nodes)
    cells = len(expected_model.cells)
    expect(f"NODES {nodes}")
    for node in expected_model.nodes:
        expect(f"{solve._number_text(node.x_m)} {solve._number_text(node.y_m)}")
    expect(f"CELLS {cells}")
    for cell in expected_model.cells:
        expect(" ".join(str(node - 1) for node in cell.nodes))
    try:
        tag, iterations, residual = line().split(" ", 2)
        if tag != "SOLVE" or not iterations.isdecimal():
            raise ProvenanceError("ligne SOLVE invalide")
        result = SimpleNamespace(iterations=int(iterations), residual=float(residual))
        if quad:
            result.engine = Q4_ENGINE
            result.hypothesis = expected_model.hypothesis
        elif strain:
            result.hypothesis = "plane_strain"
            tag, energy = line().split(" ", 1)
            if tag != "ENERGY":
                raise ProvenanceError("ligne ENERGY invalide")
            result.elastic_energy = float(energy)
        elif axisymmetric:
            result.hypothesis = "axisymmetric"
        expect(f"DISPLACEMENTS {nodes}")
        result.displacement = [numbers(2) for _ in range(nodes)]
        expect(f"REACTIONS {nodes}")
        result.reaction = [numbers(2) for _ in range(nodes)]
        expect(f"STRESSES {cells}")
        rows = [numbers(5 if (strain or axisymmetric) else 4)
                for _ in range(cells)]
        if strain:
            result.stress_zz = [row[2] for row in rows]
            result.stress = [(row[0], row[1], row[3]) for row in rows]
        elif axisymmetric:
            result.stress_tt = [row[2] for row in rows]
            result.stress = [(row[0], row[1], row[3]) for row in rows]
        else:
            result.stress = [row[:3] for row in rows]
        result.von_mises = [row[-1] for row in rows]
        expect("END")
        # format_result appelle validate_result (finis, signes et von Mises).
        if cursor != len(text) or solve.format_result(expected_model, result) != text:
            raise ProvenanceError(f"résultat {label} non canonique ou contenu après END")
    except (ValueError, OverflowError, solve.ResultError) as error:
        raise ProvenanceError(f"résultat {label} invalide : {error}") from None
    return result


def _contract(model):
    if model.quads:
        return PROVENANCE_VERSION_V4, RESULT_HEADER_V4, "result_v4"
    if model.hypothesis == "plane_strain":
        return PROVENANCE_VERSION_V2, RESULT_HEADER_V2, "result_v2"
    if model.hypothesis == "axisymmetric":
        return PROVENANCE_VERSION_V3, RESULT_HEADER_V3, "result_v3"
    return PROVENANCE_VERSION, RESULT_HEADER, "result_v1"


def compute_binding_sha256(role, factor_hex, model_sha256, result_sha256,
                           version=PROVENANCE_VERSION, result_format=RESULT_HEADER):
    if type(version) is not int or (version, result_format) not in (
            (PROVENANCE_VERSION, RESULT_HEADER),
            (PROVENANCE_VERSION_V2, RESULT_HEADER_V2),
            (PROVENANCE_VERSION_V3, RESULT_HEADER_V3),
            (PROVENANCE_VERSION_V4, RESULT_HEADER_V4)):
        raise ProvenanceError("version et format du résultat incompatibles")
    binding = (f"{PROVENANCE_FORMAT}\n{version}\n{role}\n{factor_hex}\n"
               f"{model_sha256}\n{result_format}\n{result_sha256}\n")
    return sha256(binding.encode("utf-8")).hexdigest()


def _model_digest(model):
    try:
        model.validate_ready_for_solve()
        payload = model.to_json().encode("utf-8")
    except (ModelError, ValueError, OverflowError) as error:
        raise ProvenanceError(f"modèle invalide : {error}") from None
    if len(payload) > MAX_MODEL_BYTES:
        raise ProvenanceError("modèle canonique trop volumineux")
    return sha256(payload).hexdigest()


def _factor(text, value):
    try:
        parsed = parse_factor(text)
    except solve.InputError as error:
        raise ProvenanceError(f"facteur invalide : {error}") from None
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or parsed != value or parsed.hex() != float(value).hex()):
        raise ProvenanceError("valeur du facteur incohérente")
    return parsed


def build_bundle(model, factor_text, factor_value, role, result_text):
    if role not in PROVENANCE_ROLES:
        raise ProvenanceError("rôle de provenance invalide")
    model_hash = _model_digest(model)
    value = _factor(factor_text, factor_value)
    version, header, key = _contract(model)
    parse_result(result_text, model)
    result_hash = sha256(_result_bytes(result_text, version)).hexdigest()
    return {
        "format": PROVENANCE_FORMAT,
        "version": version,
        "integrity": PROVENANCE_INTEGRITY,
        "role": role,
        "factor": {"input": factor_text, "value": value, "hex": value.hex()},
        "model_sha256": model_hash,
        "result_format": header,
        "result_sha256": result_hash,
        "binding_sha256": compute_binding_sha256(
            role, value.hex(), model_hash, result_hash, version, header),
        "model": model.to_dict(),
        key: result_text,
    }


def build_bundle_bytes(model, factor_text, factor_value, role, result_text) -> bytes:
    data = build_bundle(model, factor_text, factor_value, role, result_text)
    payload = (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
               + "\n").encode("utf-8")
    if len(payload) > MAX_BUNDLE_BYTES:
        raise ProvenanceError("paquet de provenance trop volumineux")
    return payload


def _read(path, limit, label):
    path = Path(path)
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ProvenanceError(f"{label} : fichier régulier attendu")
        if info.st_size > limit:
            raise ProvenanceError(f"{label} trop volumineux")
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
    except (OSError, ValueError) as error:
        raise ProvenanceError(f"lecture de {label} impossible : {error}") from None
    if len(raw) > limit:
        raise ProvenanceError(f"{label} trop volumineux")
    return raw


def load_bundle(path):
    raw = _read(path, MAX_BUNDLE_BYTES, "paquet")
    try:
        data = _loads_strict_json(raw.decode("utf-8"))
        if not isinstance(data, dict) or not _KEYS.issubset(data):
            raise ProvenanceError("en-tête ou clés du paquet invalides")
        model = EditorModel.from_dict(data["model"])
        version, header, key = _contract(model)
        if (set(data) != _KEYS | {key}
                or data["format"] != PROVENANCE_FORMAT
                or type(data["version"]) is not int
                or data["version"] != version
                or data["integrity"] != PROVENANCE_INTEGRITY
                or data["role"] not in PROVENANCE_ROLES
                or data["result_format"] != header):
            raise ProvenanceError("en-tête ou clés du paquet invalides")
    except (ModelError, ValueError, OverflowError, RecursionError) as error:
        raise ProvenanceError(f"paquet invalide : {error}") from None
    model_hash = _model_digest(model)
    if data["model_sha256"] != model_hash:
        raise ProvenanceError("empreinte du modèle altérée")
    factor = data["factor"]
    if not isinstance(factor, dict) or set(factor) != {"input", "value", "hex"}:
        raise ProvenanceError("clés du facteur invalides")
    value = _factor(factor["input"], factor["value"])
    if factor["hex"] != value.hex():
        raise ProvenanceError("hexadécimal du facteur incohérent")
    result = _result_bytes(data[key], version)
    result_hash = sha256(result).hexdigest()
    if data["result_sha256"] != result_hash:
        raise ProvenanceError("empreinte du résultat altérée")
    parse_result(data[key], model)
    binding = compute_binding_sha256(
        data["role"], value.hex(), model_hash, result_hash, version, header)
    if data["binding_sha256"] != binding:
        raise ProvenanceError("empreinte de liaison altérée")
    return {
        "model": model, "model_sha256": model_hash,
        "factor_value": value, "factor_hex": value.hex(),
        "factor_input": factor["input"], "role": data["role"],
        key: data[key], "result_bytes": result,
        "result_text": data[key], "result_format": header,
        "result_sha256": result_hash, "binding_sha256": binding,
        "integrity": data["integrity"],
    }


def _check_outputs(outputs, inputs):
    seen = list(inputs)
    for path in outputs:
        if path is None:
            continue
        try:
            solve._check_paths(seen[0], path)
            target = Path(path)
            try:
                mode = target.stat().st_mode
            except FileNotFoundError:
                # Les répertoires manquants seront créés par l'écriture atomique.
                pass
            else:
                if not stat.S_ISREG(mode):
                    raise OutputError(f"cible non régulière : {path}")
        except (OSError, ValueError) as error:
            raise OutputError(f"chemin de sortie invalide : {error}") from None
        for source in seen[1:]:
            if source is not None:
                _refuse_path_collision("sortie", path, "autre fichier", source)
        seen.append(path)


def _differences(expected, actual):
    fields = {
        "maillage": (expected.nodes != actual.nodes
                     or expected.cells != actual.cells),
        "hypothèse": expected.hypothesis != actual.hypothesis,
        "matériau E_Pa": expected.material.E_Pa != actual.material.E_Pa,
        "matériau nu": expected.material.nu != actual.material.nu,
        "matériaux par groupe": (
            expected.material_assignments != actual.material_assignments),
        "épaisseur": expected.thickness_m != actual.thickness_m,
        "appuis": expected.constraints != actual.constraints,
        "charges": expected.forces != actual.forces,
        "pressions": expected.pressures != actual.pressures,
        "forces volumiques": expected.body_forces != actual.body_forces,
        "chargement thermique": expected.thermal_load != actual.thermal_load,
        "groupes": expected.groups != actual.groups,
    }
    changes = [label for label, changed in fields.items() if changed]
    return ", ".join(changes) or "données canoniques"


def _check_bundle_mechanics(bundle):
    try:
        balance = importlib.import_module("catory._linear_balance")
        verify_plane_linear = getattr(balance, "verify_plane_linear")
    except (ImportError, AttributeError) as error:
        raise ProvenanceError(
            f"vérification mécanique indisponible : {error}") from error

    model = bundle["model"]
    if model.hypothesis == "axisymmetric":
        raise ProvenanceError(
            "vérification mécanique indisponible en axisymétrique")
    factor = bundle["factor_value"]
    if model.quads:
        from . import q4_solve

        try:
            constraints, forces = solve.scaled_loads(model, factor)
            data = solve.validate_result(
                model, parse_result(bundle["result_text"], model))
            q4_solve.check_q4_mechanics(model, constraints, forces, data)
        except (solve.catory.CatoryError, solve.InputError,
                solve.ResultError, ValueError) as error:
            raise ProvenanceError(
                f"vérification mécanique échouée : {error}") from error
        return
    try:
        constraints, forces = solve.scaled_loads(model, factor)
        plane_model = solve.build_plane_model(model, constraints, forces)

        parsed = parse_result(bundle["result_text"], model)
        # Aucun des deux formats ne sérialise l'historique ou le bilan global.
        parsed.fraction_history = ()
        parsed.equilibrium = {"sum_fx_N": 0.0, "sum_fy_N": 0.0, "sum_mz_Nm": 0.0}
        verify_plane_linear(plane_model, parsed)
    except (solve.catory.CatoryError, solve.InputError, ValueError) as error:
        raise ProvenanceError(
            f"vérification mécanique échouée : {error}") from error


def verify_bundle(bundle_path, *, model_path, factor_text, expected_role=None,
                  result_path=None, extract_path=None, check_mechanics=False):
    if not isinstance(check_mechanics, bool):
        raise solve.InputError("check_mechanics doit être un booléen")
    _check_outputs([extract_path], [model_path, bundle_path, result_path])
    model = load_model(model_path)
    expected_hash = _model_digest(model)
    factor = parse_factor(factor_text)
    bundle = load_bundle(bundle_path)
    if expected_role is not None and bundle["role"] != expected_role:
        raise ProvenanceError(
            f"rôle attendu {expected_role!r}, trouvé {bundle['role']!r}")
    if expected_hash != bundle["model_sha256"]:
        diff = _differences(model, bundle["model"])
        raise ProvenanceError(f"modèle différent : {diff}")
    if factor.hex() != bundle["factor_hex"]:
        raise ProvenanceError(
            f"facteur attendu {factor!r}, trouvé {bundle['factor_value']!r}")
    if result_path is not None:
        raw = _read(result_path, MAX_RESULT_BYTES, "résultat")
        if sha256(raw).hexdigest() != bundle["result_sha256"]:
            labels = {RESULT_HEADER_V2: "V2", RESULT_HEADER_V3: "V3",
                      RESULT_HEADER_V4: "V4"}
            label = labels.get(bundle["result_format"], "V1")
            raise ProvenanceError(f"résultat {label} périmé ou altéré")
    if check_mechanics:
        _check_bundle_mechanics(bundle)
    if extract_path is not None:
        _atomic_write(extract_path, bundle["result_bytes"], OutputError)
    return bundle


def _match_exact_mesh(first, second):
    noun = first.cell_noun
    if (first.cell_noun != second.cell_noun
            or len(first.nodes) != len(second.nodes)
            or len(first.cells) != len(second.cells)):
        raise ProvenanceError(
            f"correspondance exacte impossible : effectifs de nœuds ou {noun}s différents")

    def index_nodes(nodes, role):
        index = {}
        for node in nodes:
            key = (0.0 if node.x_m == 0.0 else node.x_m,
                   0.0 if node.y_m == 0.0 else node.y_m)
            if key in index:
                raise ProvenanceError(
                    "correspondance exacte impossible : coordonnées coïncidentes "
                    f"dans le modèle {role}")
            index[key] = node.id
        return index

    nodes_a = index_nodes(first.nodes, "A")
    nodes_b = index_nodes(second.nodes, "B")
    node_a_to_b = {}
    for key, id_a in nodes_a.items():
        if key not in nodes_b:
            raise ProvenanceError(
                f"correspondance exacte impossible : nœud {id_a} "
                "sans homologue exact en coordonnées SI")
        node_a_to_b[id_a] = nodes_b[key]
    del nodes_a, nodes_b

    # Un jeu de sommets désigne une seule cellule convexe directe.
    cells_b = {}
    for cell in second.cells:
        key = frozenset(cell.nodes)
        if key in cells_b:
            raise ProvenanceError(
                f"correspondance exacte impossible : {noun} en double dans le modèle B")
        cells_b[key] = cell.id

    cell_pairs = []
    for cell in first.cells:
        key = frozenset(node_a_to_b[node] for node in cell.nodes)
        id_b = cells_b.pop(key, None)
        if id_b is None:
            raise ProvenanceError(
                f"correspondance exacte impossible : {noun} {cell.id} "
                "sans homologue exact (diagonale ou connectivité différente)")
        cell_pairs.append((cell.id, id_b))
    return list(node_a_to_b.items()), cell_pairs


def _comparison_csv(a, b, *, match_exact=False):
    first, second = a["model"], b["model"]
    if first.hypothesis != second.hypothesis:
        raise ProvenanceError(
            "comparaison impossible : hypothèses 2D différentes (plane_stress vs plane_strain)")
    pairs = None
    if match_exact:
        pairs = _match_exact_mesh(first, second)
    elif first.nodes != second.nodes or first.cells != second.cells:
        raise ProvenanceError("comparaison impossible : maillages ou numérotations différents")
    left = parse_result(a["result_text"], first)
    right = parse_result(b["result_text"], second)
    return _field_csv(left, right, a["factor_value"], b["factor_value"], pairs=pairs)


def _field_csv(left, right, factor_a, factor_b, *, pairs=None):
    stream = BytesIO()

    def write(line):
        if stream.tell() + len(line) > solve.MAX_RESULT_BYTES:
            raise OutputError("CSV de comparaison trop volumineux")
        stream.write(line)

    def emit(entity, index, field, unit, a, b):
        delta = b - a
        values = (factor_a, factor_b, a, b, delta)
        if not all(map(math.isfinite, values)):
            raise ProvenanceError(
                f"écart non représentable pour {entity} {index}, champ {field}")
        numbers = ",".join(map(solve._number_text, values))
        write(f"{entity},{index},{field},{unit},{numbers}\n".encode("ascii"))

    if pairs is None:
        write(b"entity,id,field,unit,factor_a,factor_b,a,b,delta_b_minus_a\n")
        node_pairs = ((i, i) for i in range(1, len(left.displacement) + 1))
        cell_pairs = ((i, i) for i in range(1, len(left.stress) + 1))
    else:
        write(b"entity,id_a,id_b,field,unit,factor_a,factor_b,a,b,delta_b_minus_a\n")
        node_pairs, cell_pairs = pairs

    for id_a, id_b in node_pairs:
        index = id_a if pairs is None else f"{id_a},{id_b}"
        ia, ib = id_a - 1, id_b - 1
        for j, axis in enumerate("xy"):
            emit("node", index, "u" + axis, "m",
                 left.displacement[ia][j], right.displacement[ib][j])
            emit("node", index, "r" + axis, "N",
                 left.reaction[ia][j], right.reaction[ib][j])
    for id_a, id_b in cell_pairs:
        index = id_a if pairs is None else f"{id_a},{id_b}"
        ia, ib = id_a - 1, id_b - 1
        for j, field in enumerate(("sxx", "syy", "sxy")):
            if field == "sxy" and hasattr(left, "stress_zz"):
                emit("cell", index, "szz", "Pa", left.stress_zz[ia], right.stress_zz[ib])
            emit("cell", index, field, "Pa", left.stress[ia][j], right.stress[ib][j])
        emit("cell", index, "von_mises", "Pa",
             left.von_mises[ia], right.von_mises[ib])
    return stream.getvalue()


def verify_ab(model_a_path, factor_a_text, bundle_a_path,
              model_b_path, factor_b_text, bundle_b_path, *,
              result_a_path=None, result_b_path=None,
              extract_a_path=None, extract_b_path=None,
              comparison_path=None, match_exact=False, check_mechanics=False):
    if not isinstance(check_mechanics, bool):
        raise solve.InputError("check_mechanics doit être un booléen")
    if not isinstance(match_exact, bool):
        raise solve.InputError("match_exact doit être un booléen")
    if match_exact and comparison_path is None:
        raise solve.InputError("match_exact exige comparison_path")
    _refuse_path_collision("paquet A", bundle_a_path, "paquet B", bundle_b_path)
    _check_outputs(
        [extract_a_path, extract_b_path, comparison_path],
        [model_a_path, model_b_path, bundle_a_path, bundle_b_path,
         result_a_path, result_b_path])
    a = verify_bundle(bundle_a_path, model_path=model_a_path,
                      factor_text=factor_a_text, expected_role="A",
                      result_path=result_a_path, check_mechanics=check_mechanics)
    b = verify_bundle(bundle_b_path, model_path=model_b_path,
                      factor_text=factor_b_text, expected_role="B",
                      result_path=result_b_path, check_mechanics=check_mechanics)
    if a["model"].hypothesis != b["model"].hypothesis:
        raise ProvenanceError(
            "comparaison impossible : hypothèses 2D différentes "
            "(plane_stress vs plane_strain)")
    items = [(path, bundle["result_bytes"]) for path, bundle in
             ((extract_a_path, a), (extract_b_path, b)) if path is not None]
    if comparison_path is not None:
        items.append((comparison_path, _comparison_csv(a, b, match_exact=match_exact)))
    if items:
        _atomic_write_many(items, OutputError)
    return {"A": a, "B": b}
