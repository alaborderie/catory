#!/usr/bin/env python3
"""Prépare deux copies isolées publiques : référence et mutant first2.

Le témoin injecté est le bloc exact du commit
c2242838f0b03f11943cd336cff30a5c55bf067d. La copie `mutated` reçoit en plus
la mutation ponctuelle de la ligne 1162 de plane/src/at2_spectral.blood.

Ce script public est autonome, sans Git et sans aucune dépendance privée.
Il ne lance aucun Blood, aucun solveur, aucun build, aucun verrou,
aucun sous-processus de calcul et ne supprime jamais aucun fichier. La racine
de sortie est fournie explicitement par l'utilisateur : elle doit être neuve
et est créée exclusivement, sans écrasement. Le dossier source est seulement
lu, sans découverte hors de son arborescence.

L'intégrité des sources plane/fem/workspace reprend exactement la liste et la
formule d'empreinte de plane/validation/bending.py. La préparation travaille sur
la génération épinglée plane_strain (a5ae2b19) : en mémoire, chaque source
modifiée depuis est remplacée par sa fixture de history/a5ae2b19/, les sources
ajoutées depuis sont retirées, et l'arbre obtenu doit avoir exactement
l'empreinte épinglée. Les deux copies contiennent cette génération, pas les
sources actuelles. La chaîne plane_strain -> j2 -> historical est ensuite
vérifiée à partir des sept fixtures de history/c4380be4/.
La vue J2 rétablit cinq fichiers et retire les deux sources ajoutées,
plane_strain.blood et plane_strain_tests.blood. La vue historique rétablit
ensuite nonlinear.blood et plastic_tests.blood.

Chaque archive lue par --source doit fournir ses fixtures des deux dossiers,
intactes et sans surplus. Les deux copies conservent les sources plane_strain et excluent
les fixtures. Pour un inventaire de sources seul, la planification peut
utiliser les fixtures publiques du script.
`validate_source_snapshot` reste strictement historique. Les tests purs en
mémoire sont dans test_prepare_witness_copies.py.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
from pathlib import Path, PurePosixPath

# Empreintes attendues, vérifiées par empreinte après préparation.
# Toutes les constantes historiques restent inchangées.
BASE_TESTS_SHA = "7074eac6ee5d7b0d3f049ed3c8ef4b1730ed14f2cf2ec24ee5cc2f35c748aa12"
FINAL_TESTS_SHA = "d44f41858553e6da242ee65168ea5a4506136de6da5d3884563c5f7108fc019b"
SPECTRAL_SHA = "095d1a8ec8178b04d07d63f255f16a85372fabf080d06bccd52f06da2b9bdf1a"
MUTATED_SPECTRAL_SHA = "d8cab25a053021ad8c45252214458981fc6250198d164faa8de16ea74809b83c"
WITNESS_BYTES_SHA = "818879b4937b462fc9b0caa23d4e246b7705aef44593058b0613f504bec1a1f3"
BASE_SOURCES_SHA = "c4380be4a5dc42bba34312e5e03b50e3b4e65d96869681d05cb44966a7962777"
REFERENCE_SOURCES_SHA = "2c3e3451870428feb0803218a7ea298c43d6f495b08204b4e8dcc4d9bcc6baf3"
MUTATED_SOURCES_SHA = "82f81f0d6148870fe76d56f515b47b26a5e46fcfb1560189102c994de8332827"

J2_SOURCES_SHA = "55fed97d6ec05722ccea1dca3efb6b1a609ff8ce3568ab1cdf427db5b2fca1c1"
J2_REFERENCE_SOURCES_SHA = "9abfa419d6e78e5726ca63b108d557172fe0ed33c4950a374d2384934e0ec7ea"
J2_MUTATED_SOURCES_SHA = "8348d2b2b347a37a0669449a517dbc4cf4f0df5481cd71dd544ff57a013d37ad"
PLANE_STRAIN_SOURCES_SHA = "a5ae2b19745a2a3b8aac4e397843529c78ed90b020a8727875674de84dd61497"
PLANE_STRAIN_REFERENCE_SOURCES_SHA = "e7e2e94b5939e8baa69ff451fac76b677fe133e4ebb5eae8be4ffb9d38509d94"
PLANE_STRAIN_MUTATED_SOURCES_SHA = "df0f8408b4e91210cbdccc0f80f7829f2578a80ac7d0f0151eff287d62e11f77"

HISTORY_TAG = "c4380be4"
HISTORY_ARCHIVE_ROOT = "plane/tests/first2/history"
HISTORY_ARCHIVE_PREFIX = f"{HISTORY_ARCHIVE_ROOT}/{HISTORY_TAG}"
J2_REPLACED_SOURCES = (
    "plane/src/nonlinear.blood",
    "plane/src/plastic_tests.blood",
)
PLANE_STRAIN_REPLACED_SOURCES = (
    "plane/src/coupling.blood",
    "plane/src/element.blood",
    "plane/src/input.blood",
    "plane/src/main.blood",
    "plane/src/model.blood",
)
PLANE_STRAIN_ADDED_SOURCES = (
    "plane/src/plane_strain.blood",
    "plane/src/plane_strain_tests.blood",
)
REPLACED_SOURCES = J2_REPLACED_SOURCES + PLANE_STRAIN_REPLACED_SOURCES
# Évolutions postérieures à la génération épinglée plane_strain (a5ae2b19).
# Une évolution d'une source déjà listée ne demande rien ; la première évolution
# d'une autre source demande sa fixture ici, un nouvel ajout sa mention.
PINNED_TAG = "a5ae2b19"
PINNED_ARCHIVE_PREFIX = f"{HISTORY_ARCHIVE_ROOT}/{PINNED_TAG}"
LATER_REPLACED_SOURCES = (
    "fem/parallel.blood",
    "fem/solve.blood",
    "fem/sparse.blood",
    "fem/wide.blood",
    "plane/src/at2_spectral.blood",
    "plane/src/at2_spectral_tests.blood",
    "plane/src/input.blood",
    "plane/src/main.blood",
    "plane/src/mechanism.blood",
    "plane/src/model.blood",
    "plane/src/nonlinear.blood",
    "plane/src/plastic_tests.blood",
)
LATER_ADDED_SOURCES = (
    "fem/solve_tests.blood",
    "plane/src/at2_stability.blood",
    "plane/src/axisymmetric.blood",
    "plane/src/axisymmetric_tests.blood",
)
PINNED_FIXTURE_PATHS = tuple(
    f"{PINNED_ARCHIVE_PREFIX}/{name}" for name in LATER_REPLACED_SOURCES
)
HISTORY_FIXTURE_PATHS = tuple(
    f"{HISTORY_ARCHIVE_PREFIX}/{name}" for name in REPLACED_SOURCES
)
HISTORICAL_REPLACED_SHA256 = {
    "plane/src/nonlinear.blood": (
        "a4048a79976acb0d7b4b3e29e22d941563cf57ec5be1e3269761654112d84844"
    ),
    "plane/src/plastic_tests.blood": (
        "4872f75ec15d0f69533cde900dc63093641f0143268040c86d9704608036170f"
    ),
    "plane/src/coupling.blood": (
        "b071c1f3360905520ad7be270932cc83c510f8a6fcc045121bb4616faf7a1fc0"
    ),
    "plane/src/element.blood": (
        "6e53109b36061c98d8127c4f2e6fb566488cd05b90fd383ec4b9278d06731ccc"
    ),
    "plane/src/input.blood": (
        "ea644e50722fdc05396b1bfd953c43fbf614b59cf9044374c2ef91d7a5e57f1a"
    ),
    "plane/src/main.blood": (
        "709b90f3e9ee48b10e9325f02b1e2ec3dccc1fd74b66fba14bc80732b69ec1ee"
    ),
    "plane/src/model.blood": (
        "424e747441566e055827c177b722e9be5e6f484bb7f9c70a6a6eedc5b5b11829"
    ),
}
J2_REPLACED_SHA256 = {
    "plane/src/nonlinear.blood": (
        "5b9c4e4fcb81d5ee9fbe144570878ef16c922a1d98c5a5f67a38529bf5c5c55b"
    ),
    "plane/src/plastic_tests.blood": (
        "75bdb3276eb209161ead076975de38723b7d24f05f44fa06ece6fd1b495294ac"
    ),
}
PLANE_STRAIN_REPLACED_SHA256 = {
    "plane/src/coupling.blood": (
        "b802464f6213b8bca28a62c911a1b87d630e70af86ba9261e7d1bac92652eb36"
    ),
    "plane/src/element.blood": (
        "bfeede9fdd2e5e538b65c46d0ecc2e39ef6d4f2213cd8b1023e38d8e1ec2c834"
    ),
    "plane/src/input.blood": (
        "3c90bb07401be0c0f829e6ec8e02e1b71861e76dce6ce3aee9c74f3a0ce8ff3b"
    ),
    "plane/src/main.blood": (
        "5c7c1ea8a49b8584381c17c6b53798f4614057f3c1e4ea87c209ce2410ad591c"
    ),
    "plane/src/model.blood": (
        "aa462cebb6b9f557fc76c58eb4a8f4da1da5a2a63d7384d9cc30e1cf47ec965f"
    ),
}
PLANE_STRAIN_ADDED_SHA256 = {
    "plane/src/plane_strain.blood": (
        "a573202f4f028ce4699a7d6395cebb0cf4eee5a5d9b160a17d3ff23acd205a64"
    ),
    "plane/src/plane_strain_tests.blood": (
        "9508f19ce000443b27c4edc4735ac627a270ecfd9b2da570eebd6362ff8ee987"
    ),
}
CURRENT_REPLACED_SHA256 = {**J2_REPLACED_SHA256, **PLANE_STRAIN_REPLACED_SHA256}
PINNED_SHA256 = {
    "fem/parallel.blood": (
        "00750f919b75f577d3099e09c227f681ff35c3711b1e52afaf8c6398e473d26a"
    ),
    "fem/solve.blood": (
        "13bba37d333b04cd705df34ff1d83df98a01d3418bae9a88b404aebf81690eb7"
    ),
    "fem/sparse.blood": (
        "409f31cf83c8f778152cc9ba1adde5e8cbb8e36b655dd947b010c12a0583fbb5"
    ),
    "fem/wide.blood": (
        "404084adea2109cc846856e0f774010b457bbaedba287955e6a67dba22a31f75"
    ),
    "plane/src/at2_spectral.blood": (
        "095d1a8ec8178b04d07d63f255f16a85372fabf080d06bccd52f06da2b9bdf1a"
    ),
    "plane/src/at2_spectral_tests.blood": (
        "7074eac6ee5d7b0d3f049ed3c8ef4b1730ed14f2cf2ec24ee5cc2f35c748aa12"
    ),
    "plane/src/input.blood": PLANE_STRAIN_REPLACED_SHA256["plane/src/input.blood"],
    "plane/src/main.blood": PLANE_STRAIN_REPLACED_SHA256["plane/src/main.blood"],
    "plane/src/mechanism.blood": (
        "2e0a2cfd72941a01615628a87e1ae86c8fc86d999edac820de5f7ba624ab2ae9"
    ),
    "plane/src/model.blood": PLANE_STRAIN_REPLACED_SHA256["plane/src/model.blood"],
    "plane/src/nonlinear.blood": J2_REPLACED_SHA256["plane/src/nonlinear.blood"],
    "plane/src/plastic_tests.blood": J2_REPLACED_SHA256["plane/src/plastic_tests.blood"],
}
HISTORY_ROOT = Path(__file__).resolve().parent / "history" / HISTORY_TAG
PINNED_ROOT = Path(__file__).resolve().parent / "history" / PINNED_TAG


def _parent_dirs(names) -> frozenset[str]:
    return frozenset(
        parent.as_posix() for name in names
        for parent in PurePosixPath(name).parents if parent.parts
    )


WITNESS_COMMIT = "c2242838f0b03f11943cd336cff30a5c55bf067d"
WITNESS_TEST_NAME = "at2 spectral polish first2 mechanical witness 60 extras"
WITNESS_FILTER = f"plane.{WITNESS_TEST_NAME}"
WITNESS_MARKER = f'test "{WITNESS_TEST_NAME}"'

# Même liste et même ordre que SOURCES dans plane/validation/bending.py.
SOURCES = ("workspace.blood", "fem/*.blood", "plane/src/*.blood")
TESTS_PATH = "plane/src/at2_spectral_tests.blood"
SPECTRAL_PATH = "plane/src/at2_spectral.blood"

FIRST2_OLD = (
    "                let first2 = at2_spectral_polish_first_dir(cur.residual[d2])\n"
)
FIRST2_MUT = "                let first2 = 0u64\n"

WITNESS_TEST = r'''

test "at2 spectral polish first2 mechanical witness 60 extras" {
    provide { std.tasks.PoolTasks } {
        let (model, triangles, mean_g, fixed, base_u, external) =
            at2sp_polish_direction_case(60u64)?
        let u = base_u.clone()
        u[3] = at2_spectral_next_up(u[3])
        let before = u.clone()
        let dofs = before.len()
        let start = at2_spectral_evaluate(
            model, triangles.view_of(), mean_g.view_of(), u.view_of(),
            external.view_of(), fixed.view_of(),
        )?
        assert start.force_residual > AT2_SPECTRAL_MECHANICAL_TOL
        assert start.needs_correction_check && !start.unresolved_load
        let local = at2_spectral_polish_candidates(
            model, start, fixed.view_of(),
        )
        let ranked = at2_spectral_polish_ranked(
            local.view_of(), start.force_dofs.view_of(),
            start.needed_dofs.view_of(), start.residual.view_of(),
        )
        assert local.len() == 63u64
        assert ranked.len() == 63u64
        assert ranked[0] == 3u64
        assert ranked[1] == 4u64
        let polished = at2_spectral_roundoff_polish(
            model, triangles.view_of(), mean_g.view_of(), external.view_of(),
            fixed.view_of(), u.view_of(),
        )?
        let input_same = true
        for i in 0..dofs {
            if u[i] != before[i] { input_same = false }
        }
        assert input_same
        let got_some = match polished {
            .Some(_) => true,
            .None => false,
        }
        assert got_some == true
        let accepted = match polished {
            .Some(pair) => {
                let (ru, ev) = pair
                assert ev.force_residual <= AT2_SPECTRAL_MECHANICAL_TOL
                assert ev.worst <= AT2_SPECTRAL_MECHANICAL_TOL
                assert !ev.unresolved_load
                assert ru[3] == at2_spectral_next_down(before[3])
                assert ru[4] == at2_spectral_next_down(before[4])
                assert ru[5] == at2_spectral_next_down(before[5])
                let same = true
                for i in 0..dofs {
                    if i != 3u64 && i != 4u64 && i != 5u64
                        && ru[i] != before[i] {
                        same = false
                    }
                }
                same
            },
            .None => false,
        }
        assert accepted
    }
}
'''

EXPECTED_FAILURE_LINE = 1975
EXPECTED_FAILURE_ASSERTION = "assert got_some == true"
EXPECTED_FAILURE_ASSERTION_LINE = "        assert got_some == true"
EXPECTED_FAILURE_DETAIL = "false != true"
EXPECTED_REFERENCE_VERDICT = (
    "ok listed=0 picked=1 executed=1 passed=1 failed=0 skipped=0 refused=0"
)
EXPECTED_MUTATED_VERDICT = (
    "listed=0 picked=1 executed=1 passed=0 failed=1 skipped=0 refused=0"
)
EXPECTED_WITNESS_COUNTS = {
    "extras": 60,
    "candidates": 63,
    "pair_start_eval": 510,
    "reference_commit_eval": 512,
    "mutated_last_eval": 511,
}
WITNESS_COUNTS_SOURCE = "python_simulation"

# Mêmes exclusions que la préparation historique, sans suppression.
IGNORED_COMPONENTS = {".git", "build", "__pycache__", ".blood"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def append_witness_test(source: str) -> str:
    marker = 'test "at2 spectral polish pair direction uses residual sign before budget cutoff"'
    if source.count(marker) != 1:
        raise ValueError("test de référence introuvable ou ambigu")
    if source.count(WITNESS_MARKER) != 0:
        if source.count(WITNESS_MARKER) != 1 or not source.endswith(WITNESS_TEST):
            raise ValueError("test témoin déjà présent mais différent ou dupliqué")
        return source
    return source + WITNESS_TEST


def mutate_spectral(source: str) -> str:
    if source.count(FIRST2_OLD) != 1:
        raise ValueError("marqueur first2 introuvable ou ambigu")
    return source.replace(FIRST2_OLD, FIRST2_MUT, 1)


def changed_lines(reference: str, mutated: str) -> list[tuple[int, str, str]]:
    reference_lines = reference.splitlines()
    mutated_lines = mutated.splitlines()
    if len(reference_lines) != len(mutated_lines):
        raise ValueError("nombre de lignes modifié par la mutation")
    return [
        (index + 1, before, after)
        for index, (before, after) in enumerate(zip(reference_lines, mutated_lines))
        if before != after
    ]


def _segment_match(path: str, pattern: str) -> bool:
    path_parts = PurePosixPath(path).parts
    pattern_parts = PurePosixPath(pattern).parts
    return len(path_parts) == len(pattern_parts) and all(
        fnmatch.fnmatchcase(part, shape)
        for part, shape in zip(path_parts, pattern_parts)
    )


def bending_source_files(files: dict[str, bytes]) -> list[str]:
    """Liste ordonnée identique à bending.source_files(), en mémoire."""
    listed: list[str] = []
    for pattern in SOURCES:
        found = sorted(name for name in files if _segment_match(name, pattern))
        if not found:
            raise ValueError(f"aucune source ne correspond à {pattern}")
        listed.extend(found)
    return listed


def bending_sources_sha256(files: dict[str, bytes]) -> str:
    """Empreinte path\\0taille\\0contenu identique à bending.sources_sha256()."""
    digest = hashlib.sha256()
    for name in bending_source_files(files):
        content = files[name]
        digest.update(f"{name}\0{len(content)}\0".encode() + content)
    return digest.hexdigest()


def check_relative_path(name: str) -> None:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError(f"chemin relatif invalide: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError(f"chemin relatif invalide: {name!r}")


def source_generation(files: dict[str, bytes]) -> str:
    """Identifie les trois générations complètes et refuse tout mélange."""
    for name in REPLACED_SOURCES:
        if name not in files:
            raise ValueError(f"source requise absente: {name}")

    def classify(names: tuple[str, ...], previous: str, current: str) -> str:
        kinds = set()
        for name in names:
            sha = sha256_bytes(files[name])
            if sha == HISTORICAL_REPLACED_SHA256[name]:
                kinds.add(previous)
            elif sha == CURRENT_REPLACED_SHA256[name]:
                kinds.add(current)
            else:
                raise ValueError(f"source remplacée modifiée: {name}")
        if len(kinds) != 1:
            raise ValueError("génération mixte refusée")
        return kinds.pop()

    j2_kind = classify(J2_REPLACED_SOURCES, "historical", "j2")
    ps_kind = classify(PLANE_STRAIN_REPLACED_SOURCES, "pre_plane_strain", "plane_strain")
    missing_added = []
    for name in PLANE_STRAIN_ADDED_SOURCES:
        if name not in files:
            missing_added.append(name)
        elif sha256_bytes(files[name]) != PLANE_STRAIN_ADDED_SHA256[name]:
            raise ValueError(f"source ajoutée modifiée: {name}")
    if missing_added and len(missing_added) != len(PLANE_STRAIN_ADDED_SOURCES):
        raise ValueError(f"source ajoutée absente: {', '.join(missing_added)}")
    added_kind = "absent" if missing_added else "present"
    if ps_kind == "pre_plane_strain" and added_kind == "absent":
        return j2_kind
    if j2_kind == "j2" and ps_kind == "plane_strain" and added_kind == "present":
        return "plane_strain"
    raise ValueError("génération mixte refusée")


def _validate_fixtures(
    fixtures: dict[str, bytes], names: tuple[str, ...], digests: dict[str, str]
) -> dict[str, bytes]:
    if not isinstance(fixtures, dict):
        raise ValueError("fixtures historiques invalides")
    missing = sorted(set(names) - set(fixtures))
    surplus = sorted(set(fixtures) - set(names))
    if missing:
        raise ValueError(f"fixture historique manquante: {', '.join(missing)}")
    if surplus:
        raise ValueError(f"surplus de fixtures historiques: {', '.join(surplus)}")
    validated: dict[str, bytes] = {}
    for name in names:
        check_relative_path(name)
        data = fixtures[name]
        if not isinstance(data, (bytes, bytearray)):
            raise ValueError(f"fixture historique invalide: {name}")
        content = bytes(data)
        if sha256_bytes(content) != digests[name]:
            raise ValueError(f"fixture historique altérée: {name}")
        validated[name] = content
    return validated


def validate_history_fixtures(fixtures: dict[str, bytes]) -> dict[str, bytes]:
    """Valide les sept fichiers publiés sous history/c4380be4/."""
    return _validate_fixtures(fixtures, REPLACED_SOURCES, HISTORICAL_REPLACED_SHA256)


def validate_pinned_fixtures(fixtures: dict[str, bytes]) -> dict[str, bytes]:
    """Valide les fichiers publiés sous history/a5ae2b19/."""
    return _validate_fixtures(fixtures, LATER_REPLACED_SOURCES, PINNED_SHA256)


def validate_archive_history_fixtures(
    files: dict[str, bytes],
) -> tuple[dict[str, bytes], dict[str, bytes]]:
    """Exige les fixtures propres à l'archive source, sans altération ni surplus.

    Rend les fixtures c4380be4 puis les fixtures épinglées a5ae2b19.
    """
    prefix = HISTORY_ARCHIVE_ROOT + "/"
    present = {
        name: data for name, data in files.items()
        if name == HISTORY_ARCHIVE_ROOT or name.startswith(prefix)
    }
    expected = set(HISTORY_FIXTURE_PATHS + PINNED_FIXTURE_PATHS)
    missing = sorted(expected - set(present))
    surplus = sorted(set(present) - expected)
    if missing:
        raise ValueError(
            f"fixture historique absente de l'archive: {', '.join(missing)}"
        )
    if surplus:
        raise ValueError(
            f"surplus de fixtures historiques dans l'archive: {', '.join(surplus)}"
        )

    def take(names, paths, digests):
        validated: dict[str, bytes] = {}
        for name, path in zip(names, paths):
            data = present[path]
            if not isinstance(data, (bytes, bytearray)):
                raise ValueError(f"fixture historique d'archive invalide: {path}")
            content = bytes(data)
            if sha256_bytes(content) != digests[name]:
                raise ValueError(f"fixture historique d'archive altérée: {path}")
            validated[name] = content
        return validated

    return (
        take(REPLACED_SOURCES, HISTORY_FIXTURE_PATHS, HISTORICAL_REPLACED_SHA256),
        take(LATER_REPLACED_SOURCES, PINNED_FIXTURE_PATHS, PINNED_SHA256),
    )


def archive_has_history_fixtures(files: dict[str, bytes]) -> bool:
    prefix = HISTORY_ARCHIVE_ROOT + "/"
    return any(
        name == HISTORY_ARCHIVE_ROOT or name.startswith(prefix)
        for name in files
    )


def _read_fixture_tree(root: Path, names, walk, is_symlink, read_bytes) -> dict[str, bytes]:
    walk = os.walk if walk is None else walk
    is_symlink = (
        (lambda path: path.is_symlink()) if is_symlink is None else is_symlink
    )
    read_bytes = (
        (lambda path: path.read_bytes()) if read_bytes is None else read_bytes
    )
    for ancestor in (root.parent, root):
        if is_symlink(ancestor):
            raise ValueError(
                f"lien symbolique refusé dans les fixtures: {ancestor.name or ancestor}"
            )
    files: dict[str, bytes] = {}
    for directory, dirnames, filenames in walk(root, followlinks=False):
        dirnames[:] = sorted(dirnames)
        for dirname in dirnames:
            path = Path(directory) / dirname
            if is_symlink(path):
                raise ValueError(
                    f"lien symbolique refusé dans les fixtures: {dirname}"
                )
            rel_dir = path.relative_to(root).as_posix()
            check_relative_path(rel_dir)
            if rel_dir not in _parent_dirs(names):
                raise ValueError(f"surplus de fixtures historiques: {rel_dir}")
        for filename in sorted(filenames):
            path = Path(directory) / filename
            if is_symlink(path):
                raise ValueError(
                    f"lien symbolique refusé dans les fixtures: {filename}"
                )
            rel = path.relative_to(root).as_posix()
            check_relative_path(rel)
            files[rel] = read_bytes(path)
    return files


def read_history_fixtures(
    history_dir=None,
    *,
    walk=None,
    is_symlink=None,
    read_bytes=None,
) -> dict[str, bytes]:
    """Lit exclusivement les sept fixtures historiques, sans lien symbolique."""
    root = HISTORY_ROOT if history_dir is None else Path(history_dir)
    return validate_history_fixtures(
        _read_fixture_tree(root, REPLACED_SOURCES, walk, is_symlink, read_bytes)
    )


def read_pinned_fixtures(
    history_dir=None,
    *,
    walk=None,
    is_symlink=None,
    read_bytes=None,
) -> dict[str, bytes]:
    """Lit exclusivement les fixtures de la génération épinglée."""
    root = PINNED_ROOT if history_dir is None else Path(history_dir)
    return validate_pinned_fixtures(
        _read_fixture_tree(root, LATER_REPLACED_SOURCES, walk, is_symlink, read_bytes)
    )


def restore_pinned_view(
    files: dict[str, bytes], pinned: dict[str, bytes] | None = None
) -> dict[str, bytes]:
    """Ramène en mémoire les sources à la génération épinglée.

    Une source modifiée depuis est remplacée par sa fixture, quel que soit son
    contenu actuel, et les ajouts postérieurs connus sont retirés. Deux contenus
    connus restent en place pour que les contrôles suivants les jugent : les
    octets obsolètes c4380be4 et le fichier de tests avec le témoin intégré.
    """
    pinned = (
        read_pinned_fixtures() if pinned is None else validate_pinned_fixtures(pinned)
    )
    view = dict(files)
    for name in LATER_REPLACED_SOURCES:
        if name not in view:
            raise ValueError(f"source requise absente: {name}")
        digest = sha256_bytes(view[name])
        if digest == HISTORICAL_REPLACED_SHA256.get(name):
            continue
        if name == TESTS_PATH and digest == FINAL_TESTS_SHA:
            continue
        view[name] = pinned[name]
    for name in LATER_ADDED_SOURCES:
        view.pop(name, None)
    return view


def _restore_j2(files: dict[str, bytes], fixtures: dict[str, bytes]) -> dict[str, bytes]:
    view = dict(files)
    for name in PLANE_STRAIN_REPLACED_SOURCES:
        view[name] = fixtures[name]
    for name in PLANE_STRAIN_ADDED_SOURCES:
        del view[name]
    return view


def _restore_historical(
    j2_view: dict[str, bytes], fixtures: dict[str, bytes]
) -> dict[str, bytes]:
    view = dict(j2_view)
    for name in J2_REPLACED_SOURCES:
        view[name] = fixtures[name]
    return view


def _resolve_plane_strain_snapshot(
    files: dict[str, bytes],
    fixtures: dict[str, bytes] | None = None,
    pinned: dict[str, bytes] | None = None,
) -> tuple[dict[str, bytes], str, dict[str, bytes], dict[str, object],
           dict[str, bytes], dict[str, bytes]]:
    """Vérifie les trois identités successives sans modifier les sources."""
    files = restore_pinned_view(files, pinned)
    generation = source_generation(files)
    if generation == "historical":
        raise ValueError("génération historique refusée: sources plane_strain requises")
    if generation == "j2":
        raise ValueError("génération J2 obsolète refusée: sources plane_strain requises")
    active_fixtures = (
        read_history_fixtures()
        if fixtures is None
        else validate_history_fixtures(fixtures)
    )
    for required in (TESTS_PATH, SPECTRAL_PATH):
        if required not in files:
            raise ValueError(f"source requise absente: {required}")
    for name in files:
        check_relative_path(name)
    spectral_sha = sha256_bytes(files[SPECTRAL_PATH])
    if spectral_sha != SPECTRAL_SHA:
        raise ValueError(f"empreinte du solveur spectral inattendue: {spectral_sha}")
    inventory = bending_source_files(files)
    for name in REPLACED_SOURCES + PLANE_STRAIN_ADDED_SOURCES:
        if name not in inventory:
            raise ValueError(f"inventaire plane_strain incomplet: {name}")
    current_sha = bending_sources_sha256(files)
    tests_sha = sha256_bytes(files[TESTS_PATH])
    if tests_sha == BASE_TESTS_SHA:
        expected_current = PLANE_STRAIN_SOURCES_SHA
        expected_j2 = J2_SOURCES_SHA
    elif tests_sha == FINAL_TESTS_SHA:
        expected_current = PLANE_STRAIN_REFERENCE_SOURCES_SHA
        expected_j2 = J2_REFERENCE_SOURCES_SHA
    else:
        raise ValueError(f"empreinte du fichier de tests inattendue: {tests_sha}")
    if current_sha != expected_current:
        raise ValueError(f"intégrité des sources plane_strain inattendue: {current_sha}")

    j2_view = _restore_j2(files, active_fixtures)
    if source_generation(j2_view) != "j2":
        raise ValueError("génération J2 incohérente")
    j2_inventory = bending_source_files(j2_view)
    if j2_inventory != [n for n in inventory if n not in PLANE_STRAIN_ADDED_SOURCES]:
        raise ValueError("inventaire des sources J2 incohérent")
    j2_sha = bending_sources_sha256(j2_view)
    if j2_sha != expected_j2:
        raise ValueError(f"intégrité des sources J2 inattendue: {j2_sha}")

    historical = _restore_historical(j2_view, active_fixtures)
    snapshot = validate_source_snapshot(historical)
    if bending_source_files(historical) != j2_inventory:
        raise ValueError("inventaire des sources J2 différent de la vue historique")
    if bending_sources_sha256(historical) != snapshot["sources_sha"]:
        raise ValueError("empreinte historique incohérente")
    return j2_view, j2_sha, historical, snapshot, active_fixtures, files


def resolve_j2_view(
    files: dict[str, bytes],
    fixtures: dict[str, bytes] | None = None,
    pinned: dict[str, bytes] | None = None,
) -> dict[str, bytes]:
    """Retourne la vue J2 vérifiée en mémoire."""
    return _resolve_plane_strain_snapshot(files, fixtures, pinned)[0]


def resolve_historical_view(
    files: dict[str, bytes],
    fixtures: dict[str, bytes] | None = None,
    pinned: dict[str, bytes] | None = None,
) -> dict[str, bytes]:
    """Retourne la vue historique vérifiée en mémoire."""
    return _resolve_plane_strain_snapshot(files, fixtures, pinned)[2]


def validate_witness_layout(text: str) -> None:
    if text.count(WITNESS_MARKER) != 1:
        raise ValueError("test témoin absent ou dupliqué")
    if not text.endswith(WITNESS_TEST):
        raise ValueError("bloc témoin final différent du témoin exact")
    lines = text.splitlines()
    if len(lines) < EXPECTED_FAILURE_LINE:
        raise ValueError("ligne d'assertion attendue absente")
    if lines[EXPECTED_FAILURE_LINE - 1] != EXPECTED_FAILURE_ASSERTION_LINE:
        raise ValueError(
            f"ligne {EXPECTED_FAILURE_LINE} inattendue: "
            f"{lines[EXPECTED_FAILURE_LINE - 1]!r}"
        )
    if sha256_bytes(WITNESS_TEST.encode("utf-8")) != WITNESS_BYTES_SHA:
        raise ValueError("empreinte du témoin exact modifiée")
    if sha256_bytes(text.encode("utf-8")) != FINAL_TESTS_SHA:
        raise ValueError("empreinte finale du fichier de tests inattendue")


def validate_source_snapshot(files: dict[str, bytes]) -> dict[str, object]:
    for required in (TESTS_PATH, SPECTRAL_PATH):
        if required not in files:
            raise ValueError(f"source requise absente: {required}")
    for name in files:
        check_relative_path(name)
    spectral_sha = sha256_bytes(files[SPECTRAL_PATH])
    if spectral_sha != SPECTRAL_SHA:
        raise ValueError(f"empreinte du solveur spectral inattendue: {spectral_sha}")
    try:
        tests_text = files[TESTS_PATH].decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("fichier de tests non UTF-8") from error
    tests_sha = sha256_bytes(files[TESTS_PATH])
    if tests_sha == BASE_TESTS_SHA:
        baseline = True
        if WITNESS_MARKER in tests_text:
            raise ValueError("témoin présent dans la base historique")
        expected_sources = BASE_SOURCES_SHA
    elif tests_sha == FINAL_TESTS_SHA:
        baseline = False
        expected_sources = REFERENCE_SOURCES_SHA
    else:
        raise ValueError(f"empreinte du fichier de tests inattendue: {tests_sha}")
    final_tests = append_witness_test(tests_text)
    final_bytes = final_tests.encode("utf-8")
    if sha256_bytes(final_bytes) != FINAL_TESTS_SHA:
        raise ValueError("le témoin injecté ne donne pas l'empreinte finale attendue")
    validate_witness_layout(final_tests)
    sources_sha = bending_sources_sha256(files)
    if sources_sha != expected_sources:
        raise ValueError(
            f"intégrité des sources plane/fem/workspace inattendue: {sources_sha}"
        )
    return {
        "baseline": baseline,
        "tests_text": tests_text,
        "final_tests": final_tests,
        "tests_sha": tests_sha,
        "sources_sha": sources_sha,
    }


def verify_isolation(
    reference: dict[str, bytes], mutated: dict[str, bytes]
) -> list[str]:
    if set(reference) != set(mutated):
        raise ValueError("ensembles de fichiers différents entre copies")
    differing = [
        name for name in sorted(reference)
        if reference[name] != mutated[name]
    ]
    if differing != [SPECTRAL_PATH]:
        raise ValueError(f"mutation non isolée: {differing}")
    return differing


def plan_copies(
    files: dict[str, bytes],
    *,
    fixtures: dict[str, bytes] | None = None,
    pinned: dict[str, bytes] | None = None,
) -> dict[str, object]:
    """Construit les deux copies Blood sans les fichiers publiés sous history/.

    Un inventaire de sources seuls utilise les fixtures publiques du script.
    Si l'inventaire contient des chemins sous plane/tests/first2/history/, ce
    sont ses propres fixtures qui sont vérifiées et utilisées.
    """
    if archive_has_history_fixtures(files):
        own = validate_archive_history_fixtures(files)
        for given, expected, check in (
            (fixtures, own[0], validate_history_fixtures),
            (pinned, own[1], validate_pinned_fixtures),
        ):
            if given is not None and check(given) != expected:
                raise ValueError(
                    "fixtures fournies différentes des fixtures de l'archive"
                )
        fixtures, pinned = own
    elif fixtures is not None:
        fixtures = validate_history_fixtures(fixtures)
    _, j2_sha, _, snapshot, active_fixtures, view = _resolve_plane_strain_snapshot(
        files, fixtures, pinned
    )
    archive_sources_sha = bending_sources_sha256(files)
    final_tests = str(snapshot["final_tests"])
    reference_spectral = view[SPECTRAL_PATH].decode("utf-8")
    mutated_spectral = mutate_spectral(reference_spectral)
    changed = changed_lines(reference_spectral, mutated_spectral)
    if len(changed) != 1:
        raise ValueError(f"mutation non ponctuelle: {changed}")
    line_number, before, after = changed[0]
    if line_number != 1162:
        raise ValueError(f"mutation hors ligne 1162: ligne {line_number}")
    if before != FIRST2_OLD.rstrip("\n") or after != FIRST2_MUT.rstrip("\n"):
        raise ValueError(f"mutation inattendue: {changed[0]}")

    # Les fichiers publiés sous history/ peuvent être présents dans une
    # archive entière lue par read_source_files ; ils restent hors des deux
    # copies Blood, sans changer la vue historique rétablie dans plane/src.
    copy_files = {
        name: data for name, data in view.items()
        if name not in HISTORY_FIXTURE_PATHS + PINNED_FIXTURE_PATHS
    }
    reference_files = dict(copy_files)
    mutated_files = dict(copy_files)
    reference_files[TESTS_PATH] = final_tests.encode("utf-8")
    mutated_files[TESTS_PATH] = final_tests.encode("utf-8")
    mutated_files[SPECTRAL_PATH] = mutated_spectral.encode("utf-8")

    if sha256_bytes(reference_files[SPECTRAL_PATH]) != SPECTRAL_SHA:
        raise ValueError("copie référence du solveur altérée")
    if sha256_bytes(mutated_files[SPECTRAL_PATH]) != MUTATED_SPECTRAL_SHA:
        raise ValueError("empreinte du solveur mutant inattendue")
    if sha256_bytes(reference_files[TESTS_PATH]) != FINAL_TESTS_SHA:
        raise ValueError("empreinte des tests de référence inattendue")
    if reference_files[TESTS_PATH] != mutated_files[TESTS_PATH]:
        raise ValueError("fichiers de tests différents entre les copies")
    differing = verify_isolation(reference_files, mutated_files)
    reference_sources_sha = bending_sources_sha256(reference_files)
    mutated_sources_sha = bending_sources_sha256(mutated_files)
    for name in REPLACED_SOURCES + PLANE_STRAIN_ADDED_SOURCES:
        expected = (
            CURRENT_REPLACED_SHA256[name] if name in REPLACED_SOURCES
            else PLANE_STRAIN_ADDED_SHA256[name]
        )
        for copy in (reference_files, mutated_files):
            if copy[name] != view[name] or sha256_bytes(copy[name]) != expected:
                raise ValueError(f"source altérée dans une copie Blood: {name}")
    if reference_sources_sha != PLANE_STRAIN_REFERENCE_SOURCES_SHA:
        raise ValueError("empreinte plane_strain des sources de référence inattendue")
    if mutated_sources_sha != PLANE_STRAIN_MUTATED_SOURCES_SHA:
        raise ValueError("empreinte plane_strain des sources mutantes inattendue")

    for copy, expected_j2, expected_history, label in (
        (reference_files, J2_REFERENCE_SOURCES_SHA, REFERENCE_SOURCES_SHA, "de référence"),
        (mutated_files, J2_MUTATED_SOURCES_SHA, MUTATED_SOURCES_SHA, "mutantes"),
    ):
        j2_copy = _restore_j2(copy, active_fixtures)
        if bending_sources_sha256(j2_copy) != expected_j2:
            raise ValueError(f"empreinte J2 des sources {label} inattendue")
        historical_copy = _restore_historical(j2_copy, active_fixtures)
        if bending_sources_sha256(historical_copy) != expected_history:
            raise ValueError(f"empreinte historique des sources {label} inattendue")

    manifest = {
        "source_generation": "plane_strain",
        "restored_to_pinned_sources": [
            name for name in LATER_REPLACED_SOURCES if files[name] != view[name]
        ],
        "removed_later_sources": [
            name for name in LATER_ADDED_SOURCES if name in files
        ],
        "j2_sources_sha256": j2_sha,
        "historical_sources_sha256": str(snapshot["sources_sha"]),
        "witness_commit": WITNESS_COMMIT,
        "witness_test": WITNESS_TEST_NAME,
        "witness_bytes_sha256": WITNESS_BYTES_SHA,
        "witness_counts": EXPECTED_WITNESS_COUNTS,
        "witness_counts_source": WITNESS_COUNTS_SOURCE,
        "differing_files": differing,
        "spectral_line_changed": {
            "line": line_number,
            "reference": before,
            "mutated": after,
        },
        "sha256": {
            "source_tests": BASE_TESTS_SHA if snapshot["baseline"] else FINAL_TESTS_SHA,
            "source_solver": SPECTRAL_SHA,
            "source_archive_bending": archive_sources_sha,
            "reference": {
                TESTS_PATH: FINAL_TESTS_SHA,
                SPECTRAL_PATH: SPECTRAL_SHA,
            },
            "mutated": {
                TESTS_PATH: FINAL_TESTS_SHA,
                SPECTRAL_PATH: MUTATED_SPECTRAL_SHA,
            },
        },
        "solver_sources_sha256": {
            "reference": reference_sources_sha,
            "mutated": mutated_sources_sha,
        },
        "j2_solver_sources_sha256": {
            "reference": J2_REFERENCE_SOURCES_SHA,
            "mutated": J2_MUTATED_SOURCES_SHA,
        },
        "historical_solver_sources_sha256": {
            "reference": REFERENCE_SOURCES_SHA,
            "mutated": MUTATED_SOURCES_SHA,
        },
        "expected_blood": {
            "engine": "native",
            "version": "0.0.22",
            "filter": WITNESS_FILTER,
            "reference": {
                "check": {"exit_code": 0, "output": "ok: check"},
                "test": {"exit_code": 0, "output": EXPECTED_REFERENCE_VERDICT},
            },
            "mutated": {
                "check": {"exit_code": 0, "output": "ok: check"},
                "test": {
                    "exit_code": 1,
                    "file": "at2_spectral_tests.blood",
                    "line": EXPECTED_FAILURE_LINE,
                    "assertion": EXPECTED_FAILURE_ASSERTION,
                    "detail": EXPECTED_FAILURE_DETAIL,
                    "output": EXPECTED_MUTATED_VERDICT,
                },
            },
        },
    }
    return {
        "reference": reference_files,
        "mutated": mutated_files,
        "manifest": manifest,
    }


def validate_root_argument(
    root_text: str,
    source_text: str,
    *,
    lexists=lambda path: os.path.lexists(path),
    realpath=lambda path: os.path.realpath(path),
) -> Path:
    """Valide une racine neuve, absolue, hors de l'archive source résolue."""
    if not isinstance(root_text, str) or not root_text:
        raise ValueError("--root requis: dossier utilisateur neuf et explicite")
    root = Path(root_text)
    if not root.is_absolute():
        raise ValueError("--root doit être un chemin absolu")
    root = Path(os.path.normpath(root_text))
    if root == root.parent:
        raise ValueError("--root ne peut être la racine du système")
    source = Path(os.path.normpath(source_text))

    def refuse_inside(candidate: Path) -> None:
        if candidate == source or source in candidate.parents:
            raise ValueError("--root doit être hors de l'archive source")

    refuse_inside(root)
    resolved_parent = Path(os.path.normpath(realpath(str(root.parent))))
    resolved_root = resolved_parent / root.name
    refuse_inside(resolved_root)
    if lexists(str(root)) or lexists(str(resolved_root)):
        raise FileExistsError(
            f"racine déjà présente, choisir un dossier neuf: {root}"
        )
    return root


def read_source_files(
    source: Path,
    *,
    walk=None,
    is_symlink=None,
    read_bytes=None,
) -> dict[str, bytes]:
    """Lit uniquement l'arborescence source explicite, sans lien externe."""
    walk = os.walk if walk is None else walk
    is_symlink = (
        (lambda path: path.is_symlink()) if is_symlink is None else is_symlink
    )
    read_bytes = (
        (lambda path: path.read_bytes()) if read_bytes is None else read_bytes
    )
    files: dict[str, bytes] = {}
    for directory, dirnames, filenames in walk(source, followlinks=False):
        parent = Path(directory)
        history = source / HISTORY_ARCHIVE_ROOT
        if parent == history or history in parent.parents:
            for name in (*dirnames, *filenames):
                if is_symlink(parent / name):
                    raise ValueError(f"lien symbolique refusé dans les fixtures: {name}")
            for name in dirnames:
                rel_dir = (parent / name).relative_to(history).as_posix()
                if rel_dir not in _parent_dirs(
                    [f"{HISTORY_TAG}/{fixture}" for fixture in REPLACED_SOURCES]
                    + [f"{PINNED_TAG}/{fixture}" for fixture in LATER_REPLACED_SOURCES]
                ):
                    raise ValueError(f"surplus de fixtures historiques dans l'archive: {rel_dir}")
            for name in filenames:
                if (parent / name).relative_to(source).as_posix() not in (
                    HISTORY_FIXTURE_PATHS + PINNED_FIXTURE_PATHS
                ):
                    raise ValueError(f"surplus de fixtures historiques dans l'archive: {name}")
        dirnames[:] = sorted(
            name for name in dirnames if name not in IGNORED_COMPONENTS
        )
        for dirname in dirnames:
            if is_symlink(Path(directory) / dirname):
                raise ValueError(f"lien symbolique refusé dans l'archive: {dirname}")
        for filename in sorted(filenames):
            if filename in IGNORED_COMPONENTS:
                continue
            path = Path(directory) / filename
            if is_symlink(path):
                raise ValueError(f"lien symbolique refusé dans l'archive: {filename}")
            rel = path.relative_to(source).as_posix()
            check_relative_path(rel)
            files[rel] = read_bytes(path)
    return files


def write_prepared(
    root: Path,
    plan: dict[str, object],
    *,
    make_root=None,
    make_parents=None,
    open_exclusive=None,
) -> None:
    """Crée la racine exclusivement puis écrit sans écraser ni supprimer."""
    make_root = os.mkdir if make_root is None else make_root
    make_parents = (
        (lambda path: path.mkdir(parents=True, exist_ok=True))
        if make_parents is None else make_parents
    )
    open_exclusive = open if open_exclusive is None else open_exclusive
    make_root(root)
    manifest = plan["manifest"]
    for tree in ("reference", "mutated"):
        base = root / tree
        files = plan[tree]
        for name in sorted(files):
            destination = base / PurePosixPath(name)
            make_parents(destination.parent)
            with open_exclusive(destination, "xb") as stream:
                stream.write(files[name])
    manifest_path = root / "manifest.json"
    with open_exclusive(
        manifest_path, "x", encoding="utf-8", newline="\n"
    ) as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")


def plan_archive_copies(files: dict[str, bytes]) -> dict[str, object]:
    """Vérifie les fixtures propres à l'archive puis planifie ses copies."""
    fixtures, pinned = validate_archive_history_fixtures(files)
    return plan_copies(files, fixtures=fixtures, pinned=pinned)


def self_check(
    source: Path,
    *,
    walk=None,
    is_symlink=None,
    read_bytes=None,
) -> dict[str, object]:
    """Contrôles purs en lecture seule, sans création ni sous-processus."""
    files = read_source_files(
        source,
        walk=walk,
        is_symlink=is_symlink,
        read_bytes=read_bytes,
    )
    plan = plan_archive_copies(files)
    return plan["manifest"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default=".")
    parser.add_argument("--root")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    try:
        source = Path(args.source).resolve()
        if not source.is_dir():
            raise ValueError(f"archive source introuvable: {source}")
        if args.self_check:
            manifest = self_check(source)
            print(json.dumps(manifest, indent=2))
            return 0
        if not args.root:
            parser.error("--root requis hors --self-check")
        root = validate_root_argument(args.root, str(source))
        files = read_source_files(source)
        plan = plan_archive_copies(files)
        write_prepared(root, plan)
        print(json.dumps(plan["manifest"], indent=2))
        return 0
    except (ValueError, FileExistsError, OSError) as error:
        print(f"refus: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
