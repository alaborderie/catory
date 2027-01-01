"""Tests purs en mémoire de la préparation publique first2 et de ses refus.

Aucune écriture disque, aucun sous-processus, aucun Blood, aucun verrou, aucune
donnée d'hôte et aucun chemin privé : seuls les fichiers publics de ce dossier,
y compris les fixtures sous history/, et les sources publiques
plane/fem/workspace sont lus en mémoire.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent


def load_prepare():
    path = HERE / "prepare_witness_copies.py"
    spec = importlib.util.spec_from_file_location("prepare_witness_public", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def public_source_files(prepare):
    files = {}
    for pattern in prepare.SOURCES:
        for path in sorted(REPO.glob(pattern)):
            if path.is_file():
                files[path.relative_to(REPO).as_posix()] = path.read_bytes()
    return files


def simulated_archive_reader(root, files):
    """Simule read_source_files sur une archive distincte sans toucher au disque."""
    root_text = str(root)
    entries = {"": [[], []]}
    for name in files:
        parts = name.split("/")
        directory = ""
        for part in parts[:-1]:
            dirs, _ = entries.setdefault(directory, [[], []])
            if part not in dirs:
                dirs.append(part)
            directory = f"{directory}/{part}" if directory else part
            entries.setdefault(directory, [[], []])
        entries[directory][1].append(parts[-1])
    rows = []
    for directory in sorted(entries):
        dirs, names = entries[directory]
        full = root_text if not directory else f"{root_text}/{directory}"
        rows.append((full, sorted(dirs), sorted(names)))
    paths = {
        (root_text if not name else f"{root_text}/{name}"): data
        for name, data in files.items()
    }

    def walk(path, followlinks=False):
        return [
            (directory, list(dirs), list(names))
            for directory, dirs, names in rows
        ]

    return walk, (lambda path: False), (lambda path: paths[str(path)])


class PrepareWitnessCopiesPublicTests(unittest.TestCase):
    def setUp(self):
        self.prepare = load_prepare()

    def test_bending_source_integrity_and_refusals(self):
        prepare = self.prepare
        current = public_source_files(prepare)
        files = prepare.restore_pinned_view(current)
        original = dict(files)
        names = prepare.bending_source_files(files)
        self.assertEqual(names[0], "workspace.blood")
        self.assertEqual(
            names,
            ["workspace.blood"]
            + sorted(n for n in files if n.startswith("fem/"))
            + sorted(n for n in files if n.startswith("plane/src/")),
        )
        for name in prepare.REPLACED_SOURCES + prepare.PLANE_STRAIN_ADDED_SOURCES:
            self.assertIn(name, names)
        tests_sha = prepare.sha256_bytes(files[prepare.TESTS_PATH])
        self.assertIn(
            tests_sha,
            (prepare.BASE_TESTS_SHA, prepare.FINAL_TESTS_SHA),
        )
        current_sha = prepare.bending_sources_sha256(files)
        integrated = tests_sha == prepare.FINAL_TESTS_SHA
        self.assertEqual(prepare.source_generation(files), "plane_strain")
        self.assertEqual(
            current_sha,
            prepare.PLANE_STRAIN_REFERENCE_SOURCES_SHA if integrated
            else prepare.PLANE_STRAIN_SOURCES_SHA,
        )
        with self.assertRaisesRegex(ValueError, "intégrité des sources"):
            prepare.validate_source_snapshot(files)

        fixtures = prepare.read_history_fixtures()
        self.assertEqual(
            set(fixtures), set(prepare.REPLACED_SOURCES)
        )
        self.assertEqual(prepare.J2_REPLACED_SOURCES, (
            "plane/src/nonlinear.blood", "plane/src/plastic_tests.blood",
        ))
        self.assertEqual(prepare.PLANE_STRAIN_REPLACED_SOURCES, (
            "plane/src/coupling.blood", "plane/src/element.blood", "plane/src/input.blood",
            "plane/src/main.blood", "plane/src/model.blood",
        ))
        self.assertEqual(prepare.PLANE_STRAIN_ADDED_SOURCES, (
            "plane/src/plane_strain.blood", "plane/src/plane_strain_tests.blood",
        ))
        self.assertEqual(
            prepare.REPLACED_SOURCES,
            prepare.J2_REPLACED_SOURCES + prepare.PLANE_STRAIN_REPLACED_SOURCES,
        )
        self.assertEqual(
            prepare.CURRENT_REPLACED_SHA256,
            {**prepare.J2_REPLACED_SHA256, **prepare.PLANE_STRAIN_REPLACED_SHA256},
        )
        self.assertEqual(set(prepare.CURRENT_REPLACED_SHA256), set(fixtures))
        self.assertEqual(set(prepare.HISTORICAL_REPLACED_SHA256), set(fixtures))
        self.assertEqual(set(prepare.PLANE_STRAIN_ADDED_SHA256), set(prepare.PLANE_STRAIN_ADDED_SOURCES))
        self.assertEqual(
            prepare.HISTORY_FIXTURE_PATHS,
            tuple(f"plane/tests/first2/history/c4380be4/{name}" for name in prepare.REPLACED_SOURCES),
        )
        expected = dict(files)
        for name in prepare.PLANE_STRAIN_ADDED_SOURCES:
            del expected[name]
        for name in prepare.PLANE_STRAIN_REPLACED_SOURCES:
            expected[name] = fixtures[name]
        j2 = prepare.resolve_j2_view(files)
        self.assertEqual(j2, expected)
        self.assertEqual(prepare.source_generation(j2), "j2")
        self.assertEqual(
            prepare.bending_sources_sha256(j2),
            prepare.J2_REFERENCE_SOURCES_SHA if integrated else prepare.J2_SOURCES_SHA,
        )
        historical = prepare.resolve_historical_view(files)
        self.assertEqual(historical, {**expected, **fixtures})
        self.assertEqual(prepare.source_generation(historical), "historical")
        self.assertEqual(files, original)
        for name in prepare.REPLACED_SOURCES:
            self.assertEqual(historical[name], fixtures[name])
            self.assertEqual(
                prepare.sha256_bytes(historical[name]),
                prepare.HISTORICAL_REPLACED_SHA256[name],
            )
            self.assertEqual(
                prepare.sha256_bytes(files[name]),
                prepare.CURRENT_REPLACED_SHA256[name],
            )
        snapshot = prepare.validate_source_snapshot(historical)
        self.assertEqual(
            snapshot["sources_sha"],
            prepare.REFERENCE_SOURCES_SHA if integrated else prepare.BASE_SOURCES_SHA,
        )
        self.assertEqual(prepare.bending_sources_sha256(files), current_sha)

        self.assertEqual(
            prepare.resolve_j2_view(current), prepare.resolve_j2_view(files)
        )

        missing = dict(files)
        del missing["workspace.blood"]
        with self.assertRaisesRegex(ValueError, "aucune source"):
            prepare.bending_source_files(missing)

        tampered = dict(files)
        tampered["fem/balance.blood"] = tampered["fem/balance.blood"] + b" "
        with self.assertRaisesRegex(ValueError, "intégrité des sources"):
            prepare.validate_source_snapshot(tampered)
        with self.assertRaisesRegex(ValueError, "intégrité des sources"):
            prepare.plan_copies(tampered)

        extra = dict(files)
        extra["fem/extra.blood"] = b"extra\n"
        with self.assertRaisesRegex(ValueError, "intégrité des sources"):
            prepare.validate_source_snapshot(extra)
        with self.assertRaisesRegex(ValueError, "intégrité des sources"):
            prepare.plan_copies(extra)

    def test_preparation_is_pure_and_isolated_in_memory(self):
        prepare = self.prepare
        files = public_source_files(prepare)
        files["README.md"] = b"public\n"
        files["extra/data.bin"] = b"\x00\x01"
        original = dict(files)
        view = prepare.restore_pinned_view(files)
        plan = prepare.plan_copies(files)
        reference = plan["reference"]
        mutated = plan["mutated"]
        manifest = plan["manifest"]
        self.assertEqual(files, original)

        self.assertEqual(set(reference), set(mutated))
        differing = sorted(
            name for name in reference if reference[name] != mutated[name]
        )
        self.assertEqual(differing, [prepare.SPECTRAL_PATH])
        self.assertEqual(reference["README.md"], b"public\n")
        self.assertEqual(reference["extra/data.bin"], b"\x00\x01")
        self.assertEqual(mutated["extra/data.bin"], b"\x00\x01")
        fixtures = prepare.read_history_fixtures()
        for name in prepare.REPLACED_SOURCES:
            self.assertEqual(reference[name], view[name])
            self.assertEqual(mutated[name], view[name])
            self.assertEqual(
                prepare.sha256_bytes(reference[name]),
                prepare.CURRENT_REPLACED_SHA256[name],
            )
            self.assertNotEqual(reference[name], fixtures[name])
        self.assertEqual(
            prepare.sha256_bytes(reference[prepare.TESTS_PATH]),
            prepare.FINAL_TESTS_SHA,
        )
        self.assertEqual(
            reference[prepare.TESTS_PATH],
            mutated[prepare.TESTS_PATH],
        )
        self.assertEqual(
            prepare.sha256_bytes(reference[prepare.SPECTRAL_PATH]),
            prepare.SPECTRAL_SHA,
        )
        self.assertEqual(
            prepare.sha256_bytes(mutated[prepare.SPECTRAL_PATH]),
            prepare.MUTATED_SPECTRAL_SHA,
        )
        final_tests = reference[prepare.TESTS_PATH].decode("utf-8")
        self.assertEqual(
            final_tests.splitlines()[prepare.EXPECTED_FAILURE_LINE - 1],
            prepare.EXPECTED_FAILURE_ASSERTION_LINE,
        )
        self.assertEqual(
            final_tests.count(prepare.WITNESS_MARKER), 1
        )
        self.assertEqual(
            prepare.sha256_bytes(
                prepare.WITNESS_TEST.encode("utf-8")
            ),
            prepare.WITNESS_BYTES_SHA,
        )

        for name in prepare.LATER_ADDED_SOURCES:
            self.assertIn(name, files)
            self.assertNotIn(name, reference)
            self.assertNotIn(name, mutated)
        self.assertEqual(manifest["removed_later_sources"], list(prepare.LATER_ADDED_SOURCES))
        for name in manifest["restored_to_pinned_sources"]:
            self.assertIn(name, prepare.LATER_REPLACED_SOURCES)
            self.assertNotEqual(files[name], view[name])
        for name in prepare.PLANE_STRAIN_ADDED_SOURCES:
            self.assertEqual(reference[name], files[name])
            self.assertEqual(mutated[name], files[name])
            self.assertEqual(
                prepare.sha256_bytes(reference[name]), prepare.PLANE_STRAIN_ADDED_SHA256[name]
            )
        self.assertEqual(manifest["source_generation"], "plane_strain")
        self.assertEqual(manifest["j2_sources_sha256"], prepare.J2_SOURCES_SHA)
        self.assertEqual(
            manifest["historical_sources_sha256"],
            prepare.BASE_SOURCES_SHA,
        )
        self.assertEqual(manifest["witness_commit"], prepare.WITNESS_COMMIT)
        self.assertTrue(manifest["witness_commit"].startswith("c224283"))
        self.assertEqual(manifest["witness_test"], self.prepare.WITNESS_TEST_NAME)
        self.assertEqual(manifest["witness_bytes_sha256"], self.prepare.WITNESS_BYTES_SHA)
        self.assertEqual(manifest["witness_counts"], self.prepare.EXPECTED_WITNESS_COUNTS)
        self.assertEqual(
            manifest["witness_counts_source"], self.prepare.WITNESS_COUNTS_SOURCE
        )
        self.assertEqual(
            manifest["witness_counts_source"], "python_simulation"
        )
        self.assertEqual(manifest["differing_files"], [self.prepare.SPECTRAL_PATH])
        changed = manifest["spectral_line_changed"]
        self.assertEqual(changed["line"], 1162)
        self.assertEqual(
            changed["reference"], self.prepare.FIRST2_OLD.rstrip("\n")
        )
        self.assertEqual(
            changed["mutated"], self.prepare.FIRST2_MUT.rstrip("\n")
        )
        self.assertEqual(
            manifest["sha256"]["reference"][self.prepare.SPECTRAL_PATH],
            self.prepare.SPECTRAL_SHA,
        )
        self.assertEqual(
            manifest["sha256"]["mutated"][self.prepare.SPECTRAL_PATH],
            self.prepare.MUTATED_SPECTRAL_SHA,
        )
        self.assertEqual(
            manifest["sha256"]["reference"][self.prepare.TESTS_PATH],
            self.prepare.FINAL_TESTS_SHA,
        )
        self.assertEqual(
            manifest["sha256"]["source_archive_bending"],
            prepare.bending_sources_sha256(files),
        )
        self.assertEqual(
            manifest["solver_sources_sha256"]["reference"],
            prepare.bending_sources_sha256(reference),
        )
        self.assertEqual(
            manifest["solver_sources_sha256"]["mutated"],
            prepare.bending_sources_sha256(mutated),
        )
        self.assertEqual(manifest["solver_sources_sha256"], {
            "reference": prepare.PLANE_STRAIN_REFERENCE_SOURCES_SHA,
            "mutated": prepare.PLANE_STRAIN_MUTATED_SOURCES_SHA,
        })
        self.assertEqual(manifest["j2_solver_sources_sha256"], {
            "reference": prepare.J2_REFERENCE_SOURCES_SHA,
            "mutated": prepare.J2_MUTATED_SOURCES_SHA,
        })
        self.assertEqual(manifest["historical_solver_sources_sha256"], {
            "reference": prepare.REFERENCE_SOURCES_SHA,
            "mutated": prepare.MUTATED_SOURCES_SHA,
        })
        for tree in ("reference", "mutated"):
            view = dict(plan[tree])
            for name in prepare.PLANE_STRAIN_ADDED_SOURCES:
                del view[name]
            for name in prepare.PLANE_STRAIN_REPLACED_SOURCES:
                view[name] = fixtures[name]
            self.assertEqual(
                prepare.bending_sources_sha256(view), manifest["j2_solver_sources_sha256"][tree]
            )
            view.update(fixtures)
            self.assertEqual(
                prepare.bending_sources_sha256(view),
                manifest["historical_solver_sources_sha256"][tree],
            )
        expected_blood = manifest["expected_blood"]
        self.assertEqual(expected_blood["engine"], "native")
        self.assertEqual(expected_blood["version"], "0.0.22")
        self.assertEqual(
            expected_blood["filter"],
            "plane.at2 spectral polish first2 mechanical witness 60 extras",
        )
        self.assertEqual(expected_blood["filter"], self.prepare.WITNESS_FILTER)
        self.assertEqual(
            expected_blood["reference"]["test"]["output"],
            self.prepare.EXPECTED_REFERENCE_VERDICT,
        )
        self.assertEqual(
            expected_blood["reference"]["test"]["exit_code"], 0
        )
        self.assertEqual(
            expected_blood["mutated"]["test"]["output"],
            self.prepare.EXPECTED_MUTATED_VERDICT,
        )
        self.assertEqual(expected_blood["mutated"]["test"]["exit_code"], 1)
        self.assertEqual(expected_blood["mutated"]["test"]["line"], 1975)
        self.assertEqual(
            expected_blood["mutated"]["test"]["assertion"],
            "assert got_some == true",
        )
        self.assertEqual(
            expected_blood["mutated"]["test"]["detail"], "false != true"
        )

        integrated = dict(files)
        integrated[self.prepare.TESTS_PATH] = reference[self.prepare.TESTS_PATH]
        plan_integrated = self.prepare.plan_copies(integrated)
        integrated_manifest = plan_integrated["manifest"]
        self.assertEqual(integrated_manifest["j2_sources_sha256"], prepare.J2_REFERENCE_SOURCES_SHA)
        self.assertEqual(integrated_manifest["historical_sources_sha256"], prepare.REFERENCE_SOURCES_SHA)
        for key in ("solver_sources_sha256", "j2_solver_sources_sha256", "historical_solver_sources_sha256"):
            self.assertEqual(integrated_manifest[key], manifest[key])
        self.assertEqual(plan_integrated["reference"], reference)
        self.assertEqual(plan_integrated["mutated"], mutated)
        self.assertEqual(
            plan_integrated["manifest"]["sha256"]["source_tests"],
            self.prepare.FINAL_TESTS_SHA,
        )

    def test_full_archive_with_history_fixtures_excludes_them_from_copies(self):
        prepare = self.prepare
        base_files = public_source_files(prepare)
        base_files["README.md"] = b"public\n"
        base_historical = prepare.resolve_historical_view(base_files)
        base_plan = prepare.plan_copies(base_files)

        files = dict(base_files)
        view = prepare.restore_pinned_view(base_files)
        pinned = prepare.read_pinned_fixtures()
        for name, path in zip(
            prepare.LATER_REPLACED_SOURCES, prepare.PINNED_FIXTURE_PATHS
        ):
            files[path] = pinned[name]
        fixtures = prepare.read_history_fixtures()
        for name, path in zip(
            prepare.REPLACED_SOURCES, prepare.HISTORY_FIXTURE_PATHS
        ):
            self.assertEqual(
                path.rpartition("/")[2], name.rpartition("/")[2]
            )
            files[path] = fixtures[name]
        original = dict(files)

        historical = prepare.resolve_historical_view(files)
        for name, path in zip(
            prepare.REPLACED_SOURCES, prepare.HISTORY_FIXTURE_PATHS
        ):
            self.assertEqual(historical[name], fixtures[name])
            self.assertEqual(historical[name], base_historical[name])
            self.assertEqual(files[path], fixtures[name])
        plan = prepare.plan_copies(files)
        self.assertEqual(files, original)
        self.assertEqual(plan["reference"], base_plan["reference"])
        self.assertEqual(plan["mutated"], base_plan["mutated"])
        self.assertEqual(plan["manifest"], base_plan["manifest"])
        for path in prepare.HISTORY_FIXTURE_PATHS + prepare.PINNED_FIXTURE_PATHS:
            self.assertIn(path, files)
            self.assertNotIn(path, plan["reference"])
            self.assertNotIn(path, plan["mutated"])
        for name in prepare.REPLACED_SOURCES:
            self.assertEqual(plan["reference"][name], view[name])
            self.assertEqual(plan["mutated"][name], view[name])
            self.assertEqual(
                prepare.sha256_bytes(plan["reference"][name]),
                prepare.CURRENT_REPLACED_SHA256[name],
            )

    def test_distinct_archive_fixtures_end_to_end_in_memory(self):
        prepare = self.prepare
        fixtures = prepare.read_history_fixtures()
        remote = public_source_files(prepare)
        remote["README.md"] = b"public\n"
        view = prepare.restore_pinned_view(remote)
        pinned = prepare.read_pinned_fixtures()
        for name, path in zip(
            prepare.LATER_REPLACED_SOURCES, prepare.PINNED_FIXTURE_PATHS
        ):
            remote[path] = pinned[name]
        all_paths = prepare.HISTORY_FIXTURE_PATHS + prepare.PINNED_FIXTURE_PATHS
        for name, path in zip(
            prepare.REPLACED_SOURCES, prepare.HISTORY_FIXTURE_PATHS
        ):
            remote[path] = fixtures[name]
        root = Path("/example/distinct-archive")
        walk, is_symlink, read_bytes = simulated_archive_reader(root, remote)
        read_back = prepare.read_source_files(
            root,
            walk=walk,
            is_symlink=is_symlink,
            read_bytes=read_bytes,
        )
        self.assertEqual(read_back, remote)
        manifest = prepare.self_check(
            root,
            walk=walk,
            is_symlink=is_symlink,
            read_bytes=read_bytes,
        )
        plan = prepare.plan_archive_copies(read_back)
        self.assertEqual(plan["manifest"], manifest)
        for path in all_paths:
            self.assertNotIn(path, plan["reference"])
            self.assertNotIn(path, plan["mutated"])
        for name in prepare.REPLACED_SOURCES:
            self.assertEqual(plan["reference"][name], view[name])
            self.assertEqual(plan["mutated"][name], view[name])

        original_root = prepare.HISTORY_ROOT
        original_read = prepare.read_history_fixtures
        original_pinned_root = prepare.PINNED_ROOT
        original_pinned_read = prepare.read_pinned_fixtures

        def refuse_local_fixtures(*args, **kwargs):
            raise AssertionError("les fixtures du script ne doivent pas suffire")

        prepare.HISTORY_ROOT = Path("/example/absent-script-history")
        prepare.read_history_fixtures = refuse_local_fixtures
        prepare.PINNED_ROOT = Path("/example/absent-script-pinned")
        prepare.read_pinned_fixtures = refuse_local_fixtures
        try:
            self.assertEqual(
                prepare.self_check(
                    root,
                    walk=walk,
                    is_symlink=is_symlink,
                    read_bytes=read_bytes,
                ),
                manifest,
            )
            self.assertEqual(
                prepare.plan_archive_copies(read_back)["manifest"], manifest
            )
        finally:
            prepare.HISTORY_ROOT = original_root
            prepare.read_history_fixtures = original_read
            prepare.PINNED_ROOT = original_pinned_root
            prepare.read_pinned_fixtures = original_pinned_read

        cases = []
        for path in all_paths:
            altered = dict(remote)
            altered[path] += b" "
            cases.append((path, altered, "fixture historique d'archive altérée"))
            missing = dict(remote)
            del missing[path]
            cases.append((path, missing, "fixture historique absente de l'archive"))
        for suffix in ("extra.txt", "c4380be4/plane/src/extra.blood",
                       "a5ae2b19/plane/src/extra.blood", "other/file"):
            path = prepare.HISTORY_ARCHIVE_ROOT + "/" + suffix
            extra = {**remote, path: b"extra"}
            cases.append((path, extra, "surplus de fixtures historiques dans l'archive"))
        for path, invalid, message in cases:
            with self.subTest(path=path, message=message):
                walk, is_symlink, read_bytes = simulated_archive_reader(root, invalid)
                with self.assertRaisesRegex(ValueError, message):
                    prepare.self_check(root, walk=walk, is_symlink=is_symlink, read_bytes=read_bytes)
                with self.assertRaisesRegex(ValueError, message):
                    prepare.plan_archive_copies(invalid)
                with self.assertRaisesRegex(ValueError, message):
                    prepare.plan_copies(invalid)
                with self.assertRaisesRegex(ValueError, message):
                    prepare.plan_copies(invalid, fixtures=fixtures)
        self.assertEqual(prepare.read_history_fixtures(), fixtures)

    def test_integrated_witness_and_altered_other_source_refused(self):
        prepare = self.prepare
        files = prepare.restore_pinned_view(public_source_files(prepare))
        baseline = files[prepare.TESTS_PATH].decode("utf-8")
        integrated = dict(files)
        integrated[prepare.TESTS_PATH] = prepare.append_witness_test(
            baseline
        ).encode("utf-8")
        self.assertEqual(
            prepare.sha256_bytes(integrated[prepare.TESTS_PATH]),
            prepare.FINAL_TESTS_SHA,
        )
        prepare.plan_copies(integrated)

        altered = dict(integrated)
        altered["fem/balance.blood"] = altered["fem/balance.blood"] + b" "
        with self.assertRaisesRegex(ValueError, "intégrité des sources"):
            prepare.resolve_j2_view(altered)
        with self.assertRaisesRegex(ValueError, "intégrité des sources"):
            prepare.resolve_historical_view(altered)
        with self.assertRaisesRegex(ValueError, "intégrité des sources"):
            prepare.plan_copies(altered)

    def test_witness_and_mutation_refusals_in_memory(self):
        prepare = self.prepare
        files = prepare.restore_pinned_view(public_source_files(prepare))
        current_tests = files[prepare.TESTS_PATH]
        witness_bytes = prepare.WITNESS_TEST.encode("utf-8")
        if current_tests.endswith(witness_bytes):
            baseline_bytes = current_tests[:-len(witness_bytes)]
        else:
            baseline_bytes = current_tests
        self.assertEqual(prepare.sha256_bytes(baseline_bytes), prepare.BASE_TESTS_SHA)
        baseline = baseline_bytes.decode("utf-8")
        final = prepare.append_witness_test(baseline)
        self.assertEqual(prepare.append_witness_test(final), final)

        duplicated = baseline + prepare.WITNESS_TEST + prepare.WITNESS_TEST
        with self.assertRaisesRegex(ValueError, "différent ou dupliqué"):
            prepare.append_witness_test(duplicated)

        altered = baseline + prepare.WITNESS_TEST.replace(
            "assert got_some == true", "assert got_some == false"
        )
        with self.assertRaisesRegex(ValueError, "différent ou dupliqué"):
            prepare.append_witness_test(altered)

        marker = (
            'test "at2 spectral polish pair direction uses residual sign '
            'before budget cutoff"'
        )
        without_reference = baseline.replace(marker, "removed")
        with self.assertRaisesRegex(ValueError, "introuvable ou ambigu"):
            prepare.append_witness_test(without_reference)

        spectral = files[prepare.SPECTRAL_PATH].decode("utf-8")
        with self.assertRaisesRegex(ValueError, "introuvable ou ambigu"):
            prepare.mutate_spectral(
                spectral.replace(prepare.FIRST2_OLD, "", 1)
            )
        with self.assertRaisesRegex(ValueError, "introuvable ou ambigu"):
            prepare.mutate_spectral(spectral + prepare.FIRST2_OLD)

        shifted_files = dict(files)
        shifted_files[prepare.SPECTRAL_PATH] = (
            b"\n" + files[prepare.SPECTRAL_PATH]
        )
        with self.assertRaisesRegex(ValueError, "empreinte du solveur"):
            prepare.validate_source_snapshot(shifted_files)
        pinned = prepare.read_pinned_fixtures()
        pinned[prepare.SPECTRAL_PATH] = shifted_files[prepare.SPECTRAL_PATH]
        with self.assertRaisesRegex(ValueError, "fixture historique altérée"):
            prepare.plan_copies(files, pinned=pinned)

        shifted_after_validation = spectral.replace(
            prepare.FIRST2_OLD, prepare.FIRST2_OLD, 1
        )
        self.assertEqual(
            prepare.changed_lines(spectral, shifted_after_validation), []
        )
        with self.assertRaisesRegex(ValueError, "nombre de lignes"):
            prepare.changed_lines(spectral, spectral + "extra\n")

        reference = {"a": b"1", "b": b"2"}
        mutated = {"a": b"1", "b": b"3"}
        with self.assertRaisesRegex(ValueError, "mutation non isolée"):
            prepare.verify_isolation(reference, mutated)
        with self.assertRaisesRegex(ValueError, "ensembles de fichiers"):
            prepare.verify_isolation(reference, {"a": b"1"})

        two_lines = spectral.replace(
            "            let first1 = at2_spectral_polish_first_dir(cur.residual[d1])\n",
            "            let first1 = 0u64\n",
            1,
        )
        self.assertNotEqual(two_lines, spectral)
        mutated_two = prepare.mutate_spectral(two_lines)
        self.assertEqual(len(prepare.changed_lines(spectral, mutated_two)), 2)

    def assert_generation_refused(self, files, message, generation=None):
        prepare = self.prepare
        original = dict(files)
        if generation is None:
            with self.assertRaisesRegex(ValueError, message):
                prepare.source_generation(files)
        else:
            self.assertEqual(prepare.source_generation(files), generation)
        for check in (prepare.resolve_j2_view, prepare.resolve_historical_view, prepare.plan_copies):
            with self.subTest(check=check.__name__):
                with self.assertRaisesRegex(ValueError, message):
                    check(files)
                self.assertEqual(files, original)

    def test_obsolete_and_mixed_generations_in_memory(self):
        prepare = self.prepare
        files = prepare.restore_pinned_view(public_source_files(prepare))
        fixtures = prepare.read_history_fixtures()
        without_added = dict(files)
        for name in prepare.PLANE_STRAIN_ADDED_SOURCES:
            del without_added[name]
        self.assert_generation_refused(without_added, "génération mixte")
        j2 = dict(without_added)
        for name in prepare.PLANE_STRAIN_REPLACED_SOURCES:
            j2[name] = fixtures[name]
        self.assert_generation_refused(j2, "génération J2 obsolète", "j2")
        historical = {**j2, **fixtures}
        self.assert_generation_refused(historical, "génération historique", "historical")
        for name in prepare.REPLACED_SOURCES:
            with self.subTest(reverted=name):
                self.assert_generation_refused({**files, name: fixtures[name]}, "génération mixte")
        for name in prepare.PLANE_STRAIN_REPLACED_SOURCES:
            with self.subTest(updated=name):
                self.assert_generation_refused({**j2, name: files[name]}, "génération mixte")
        additions = {name: files[name] for name in prepare.PLANE_STRAIN_ADDED_SOURCES}
        self.assert_generation_refused({**j2, **additions}, "génération mixte")

    def test_replaced_and_added_source_refusals_in_memory(self):
        prepare = self.prepare
        files = prepare.restore_pinned_view(public_source_files(prepare))
        overlaid = set(prepare.LATER_REPLACED_SOURCES)
        for names, modified_message, missing_message in (
            (prepare.REPLACED_SOURCES, "source remplacée modifiée", "source requise absente"),
            (prepare.PLANE_STRAIN_ADDED_SOURCES, "source ajoutée modifiée", "source ajoutée absente"),
        ):
            for index, name in enumerate(names):
                for case, data in (
                    ("modified", files[name] + b" "),
                    ("truncated", files[name][:-1]),
                    ("substituted", files[names[index - 1]]),
                ):
                    if name in overlaid:
                        continue
                    with self.subTest(name=name, case=case):
                        self.assert_generation_refused({**files, name: data}, modified_message)
                with self.subTest(missing=name):
                    missing = dict(files)
                    del missing[name]
                    self.assert_generation_refused(missing, missing_message)
        self.assert_generation_refused(
            {**files, **dict.fromkeys(prepare.REPLACED_SOURCES, b"x")},
            "source remplacée modifiée",
        )

    def test_later_edits_of_overlaid_sources_leave_the_copies_unchanged(self):
        prepare = self.prepare
        files = public_source_files(prepare)
        base = prepare.plan_copies(files)
        later = dict(files)
        for name in prepare.LATER_REPLACED_SOURCES + prepare.LATER_ADDED_SOURCES:
            later[name] = files[name] + b"\n// evolution\n"
        plan = prepare.plan_copies(later)
        self.assertEqual(plan["reference"], base["reference"])
        self.assertEqual(plan["mutated"], base["mutated"])
        for name in prepare.LATER_REPLACED_SOURCES:
            with self.subTest(missing=name):
                missing = dict(files)
                del missing[name]
                with self.assertRaisesRegex(ValueError, "source requise absente"):
                    prepare.plan_copies(missing)

    def test_unknown_changes_outside_the_overlay_are_refused(self):
        prepare = self.prepare
        files = public_source_files(prepare)
        overlaid = set(prepare.LATER_REPLACED_SOURCES + prepare.LATER_ADDED_SOURCES)
        for name in prepare.bending_source_files(files):
            if name in overlaid:
                continue
            with self.subTest(edited=name):
                with self.assertRaisesRegex(ValueError, "modifiée|intégrité des sources"):
                    prepare.plan_copies({**files, name: files[name] + b" "})
        for name in ("plane/src/extra.blood", "fem/extra.blood"):
            with self.subTest(added=name):
                with self.assertRaisesRegex(ValueError, "intégrité des sources"):
                    prepare.plan_copies({**files, name: b"extra\n"})

    def test_pinned_fixture_refusals_in_memory(self):
        prepare = self.prepare
        files = public_source_files(prepare)
        pinned = prepare.read_pinned_fixtures()
        names = prepare.LATER_REPLACED_SOURCES
        self.assertEqual(set(pinned), set(names))
        self.assertEqual(set(prepare.PINNED_SHA256), set(names))
        for index, name in enumerate(names):
            for case, data, message in (
                ("modified", pinned[name] + b" ", "fixture historique altérée"),
                ("truncated", pinned[name][:-1], "fixture historique altérée"),
                ("substituted", pinned[names[index - 1]], "fixture historique altérée"),
                ("missing", None, "fixture historique manquante"),
            ):
                with self.subTest(name=name, case=case):
                    invalid = dict(pinned)
                    if data is None:
                        del invalid[name]
                    else:
                        invalid[name] = data
                    with self.assertRaisesRegex(ValueError, message):
                        prepare.plan_copies(files, pinned=invalid)
        with self.assertRaisesRegex(ValueError, "surplus de fixtures historiques"):
            prepare.validate_pinned_fixtures({**pinned, "plane/src/extra.blood": b"x"})

    def test_history_fixture_refusals_and_inventory_in_memory(self):
        prepare = self.prepare
        files = public_source_files(prepare)
        fixtures = prepare.read_history_fixtures()
        history = Path("/example/history/c4380be4")
        for index, name in enumerate(prepare.REPLACED_SOURCES):
            for case, data in (
                ("modified", fixtures[name] + b" "),
                ("truncated", fixtures[name][:-1]),
                ("substituted", fixtures[prepare.REPLACED_SOURCES[index - 1]]),
                ("missing", None),
            ):
                with self.subTest(name=name, case=case):
                    invalid = dict(fixtures)
                    if data is None:
                        del invalid[name]
                        message = "fixture historique manquante"
                    else:
                        invalid[name] = data
                        message = "fixture historique altérée"
                    with self.assertRaisesRegex(ValueError, message):
                        prepare.validate_history_fixtures(invalid)
                    for check in (prepare.resolve_j2_view, prepare.resolve_historical_view, prepare.plan_copies):
                        with self.assertRaisesRegex(ValueError, message):
                            check(files, fixtures=invalid)
        with self.assertRaisesRegex(ValueError, "surplus de fixtures historiques"):
            prepare.validate_history_fixtures({**fixtures, "plane/src/extra.blood": b"extra"})

        walk_ok, no_link, read_ok = simulated_archive_reader(history, fixtures)
        self.assertEqual(
            prepare.read_history_fixtures(
                history, walk=walk_ok, is_symlink=no_link, read_bytes=read_ok,
            ),
            fixtures,
        )
        links = [history.parent, history, history / "plane", history / "plane/src"]
        links.extend(history / name for name in fixtures)
        for link in links:
            with self.subTest(link=link):
                with self.assertRaisesRegex(ValueError, "lien symbolique.*fixtures"):
                    prepare.read_history_fixtures(
                        history, walk=walk_ok, is_symlink=lambda path: path == link,
                        read_bytes=read_ok,
                    )
        walk_surplus_dir = lambda path, followlinks=False: [
            (str(history), ["plane", "extra"], []),
        ]
        with self.assertRaisesRegex(ValueError, "surplus de fixtures historiques"):
            prepare.read_history_fixtures(
                history,
                walk=walk_surplus_dir,
                is_symlink=lambda path: False,
                read_bytes=read_ok,
            )
        walk_extra, _, read_extra = simulated_archive_reader(
            history, {**fixtures, "plane/src/extra.blood": b"extra"}
        )
        with self.assertRaisesRegex(ValueError, "surplus de fixtures historiques"):
            prepare.read_history_fixtures(
                history, walk=walk_extra, is_symlink=no_link, read_bytes=read_extra,
            )
        walk_missing = lambda path, followlinks=False: []
        with self.assertRaisesRegex(ValueError, "fixture historique manquante"):
            prepare.read_history_fixtures(
                history,
                walk=walk_missing,
                is_symlink=lambda path: False,
                read_bytes=read_ok,
            )

    def test_root_refusals_in_memory(self):
        prepare = self.prepare
        source = "/example/archive"
        missing = lambda path: False
        existing = lambda path: True
        identity = lambda path: path
        self.assertEqual(
            prepare.validate_root_argument(
                "/example/fresh/witness", source,
                lexists=missing, realpath=identity,
            ),
            Path("/example/fresh/witness"),
        )
        cases = [
            ("", source, "requis"),
            ("relative/path", source, "absolu"),
            ("/", source, "racine du système"),
            ("/example/archive", source, "hors de l'archive"),
            ("/example/archive/new", source, "hors de l'archive"),
        ]
        for root, src, message in cases:
            with self.subTest(root=root):
                with self.assertRaisesRegex(ValueError, message):
                    prepare.validate_root_argument(
                        root, src, lexists=missing, realpath=identity
                    )
        with self.assertRaisesRegex(FileExistsError, "déjà présente"):
            prepare.validate_root_argument(
                "/example/fresh/witness", source,
                lexists=existing, realpath=identity,
            )

        links = {"/example/link": "/example/archive"}
        fake_realpath = lambda path: links.get(path, path)
        with self.assertRaisesRegex(ValueError, "hors de l'archive"):
            prepare.validate_root_argument(
                "/example/link/new", source,
                lexists=missing, realpath=fake_realpath,
            )
        with self.assertRaisesRegex(FileExistsError, "déjà présente"):
            prepare.validate_root_argument(
                "/example/fresh/witness", source,
                lexists=lambda path: path == "/example/fresh/witness",
                realpath=identity,
            )
        links_outside = {"/example/outside-link": "/example/upstream"}
        with self.assertRaisesRegex(FileExistsError, "déjà présente"):
            prepare.validate_root_argument(
                "/example/outside-link/witness", source,
                lexists=lambda path: path == "/example/upstream/witness",
                realpath=lambda path: links_outside.get(path, path),
            )

    def test_source_symlink_refusal_and_reading_are_simulated_in_memory(self):
        prepare = self.prepare
        source = Path("/example/archive")
        walk = lambda path, followlinks=False: [
            ("/example/archive", ["linkdir"], ["workspace.blood"])
        ]
        with self.assertRaisesRegex(ValueError, "lien symbolique"):
            prepare.read_source_files(
                source,
                walk=walk,
                is_symlink=lambda path: str(path) == "/example/archive/linkdir",
                read_bytes=lambda path: b"unused",
            )
        walk_file = lambda path, followlinks=False: [
            ("/example/archive", [], ["workspace.blood"])
        ]
        with self.assertRaisesRegex(ValueError, "lien symbolique"):
            prepare.read_source_files(
                source,
                walk=walk_file,
                is_symlink=lambda path: str(path) == "/example/archive/workspace.blood",
                read_bytes=lambda path: b"unused",
            )
        files = prepare.read_source_files(
            source,
            walk=walk_file,
            is_symlink=lambda path: False,
            read_bytes=lambda path: b"content:" + str(path).encode(),
        )
        self.assertEqual(
            files,
            {"workspace.blood": b"content:/example/archive/workspace.blood"},
        )

    def test_archive_history_walk_refuses_ignored_and_empty_surplus_in_memory(self):
        prepare = self.prepare
        fixtures = prepare.read_history_fixtures()
        remote = public_source_files(prepare)
        for name, path in zip(
            prepare.REPLACED_SOURCES, prepare.HISTORY_FIXTURE_PATHS
        ):
            remote[path] = fixtures[name]
        pinned = prepare.read_pinned_fixtures()
        for name, path in zip(
            prepare.LATER_REPLACED_SOURCES, prepare.PINNED_FIXTURE_PATHS
        ):
            remote[path] = pinned[name]
        root = Path("/example/distinct-archive")
        base_walk, _, base_read = simulated_archive_reader(root, remote)
        base_rows = base_walk(root)
        hist_src_dir = str(root / prepare.HISTORY_ARCHIVE_PREFIX / "plane" / "src")
        hist_root_dir = str(root / prepare.HISTORY_ARCHIVE_ROOT)

        def make_walk(target_dir, extra_dirs=(), extra_files=()):
            rows = []
            for directory, dirs, names in base_rows:
                d = list(dirs)
                f = list(names)
                if directory == target_dir:
                    d.extend(extra_dirs)
                    f.extend(extra_files)
                rows.append((directory, d, f))
            for extra in extra_dirs:
                rows.append((f"{target_dir}/{extra}", [], []))
            return lambda path, followlinks=False: [
                (directory, list(dirs), list(names))
                for directory, dirs, names in rows
            ]

        # Empty surplus directory under history/c4380be4/plane/src/ and history/
        for target_dir in (hist_src_dir, hist_root_dir):
            with self.assertRaisesRegex(
                ValueError, "surplus de fixtures historiques"
            ):
                prepare.self_check(
                    root,
                    walk=make_walk(target_dir, extra_dirs=("empty_extra",)),
                    is_symlink=lambda path: False,
                    read_bytes=base_read,
                )

        # IGNORED_COMPONENTS as surplus dir, file, or symlink under history/
        for ignored in sorted(prepare.IGNORED_COMPONENTS):
            with self.subTest(ignored=ignored):
                with self.assertRaisesRegex(
                    ValueError, "surplus de fixtures historiques"
                ):
                    prepare.self_check(
                        root,
                        walk=make_walk(hist_src_dir, extra_dirs=(ignored,)),
                        is_symlink=lambda path: False,
                        read_bytes=base_read,
                    )
                with self.assertRaisesRegex(
                    ValueError, "surplus de fixtures historiques"
                ):
                    prepare.self_check(
                        root,
                        walk=make_walk(hist_src_dir, extra_files=(ignored,)),
                        is_symlink=lambda path: False,
                        read_bytes=base_read,
                    )
                with self.assertRaisesRegex(
                    ValueError, "lien symbolique refusé dans les fixtures"
                ):
                    prepare.self_check(
                        root,
                        walk=make_walk(hist_src_dir, extra_dirs=(ignored,)),
                        is_symlink=lambda path, ig=ignored: (
                            str(path) == f"{hist_src_dir}/{ig}"
                        ),
                        read_bytes=base_read,
                    )
                with self.assertRaisesRegex(
                    ValueError, "lien symbolique refusé dans les fixtures"
                ):
                    prepare.self_check(
                        root,
                        walk=make_walk(hist_src_dir, extra_files=(ignored,)),
                        is_symlink=lambda path, ig=ignored: (
                            str(path) == f"{hist_src_dir}/{ig}"
                        ),
                        read_bytes=base_read,
                    )

        # Outside history/, normal IGNORED_COMPONENTS exclusions remain active
        outside_walk = make_walk(
            str(root),
            extra_dirs=tuple(sorted(prepare.IGNORED_COMPONENTS)),
            extra_files=("__pycache__",),
        )
        manifest = prepare.self_check(
            root,
            walk=outside_walk,
            is_symlink=lambda path: False,
            read_bytes=base_read,
        )
        self.assertEqual(manifest["source_generation"], "plane_strain")

    def test_write_prepared_is_simulated_in_memory(self):
        prepare = self.prepare
        files = public_source_files(prepare)
        plan = prepare.plan_copies(files)
        root = Path("/example/fresh/witness")

        class FakeWrites:
            def __init__(self):
                self.dirs = set()
                self.files = {}
                self.modes = []

            def make_root(self, path):
                key = str(path)
                if key in self.dirs or key in self.files:
                    raise FileExistsError(f"exists: {key}")
                self.dirs.add(key)

            def make_parents(self, path):
                key = str(path)
                if key in self.files:
                    raise FileExistsError(f"file exists: {key}")
                self.dirs.add(key)

            def open_exclusive(self, path, mode, **kwargs):
                key = str(path)
                if mode not in ("xb", "x"):
                    raise AssertionError(mode)
                if key in self.files or key in self.dirs:
                    raise FileExistsError(f"exists: {key}")
                self.modes.append((key, mode))
                fake = self
                encoding = kwargs.get("encoding") or "utf-8"

                class Stream:
                    def __enter__(self):
                        return self

                    def __exit__(self, *args):
                        return False

                    def write(self, data):
                        if isinstance(data, bytes):
                            fake.files[key] = data
                        else:
                            fake.files[key] = data.encode(encoding)

                return Stream()

        fake = FakeWrites()
        prepare.write_prepared(
            root, plan,
            make_root=fake.make_root,
            make_parents=fake.make_parents,
            open_exclusive=fake.open_exclusive,
        )
        self.assertIn("/example/fresh/witness", fake.dirs)
        self.assertIn("/example/fresh/witness/reference", fake.dirs)
        self.assertIn("/example/fresh/witness/mutated", fake.dirs)
        for tree in ("reference", "mutated"):
            for name, content in plan[tree].items():
                path = f"/example/fresh/witness/{tree}/{name}"
                self.assertEqual(fake.files[path], content)
        manifest_text = fake.files["/example/fresh/witness/manifest.json"]
        self.assertIn(b'"witness_counts_source": "python_simulation"', manifest_text)
        self.assertIn(b'"source_generation": "plane_strain"', manifest_text)
        self.assertIn(b'"historical_sources_sha256"', manifest_text)
        self.assertTrue(
            all(mode in ("xb", "x") for _, mode in fake.modes)
        )
        snapshot = dict(fake.files)
        with self.assertRaises(FileExistsError):
            prepare.write_prepared(
                root, plan,
                make_root=fake.make_root,
                make_parents=fake.make_parents,
                open_exclusive=fake.open_exclusive,
            )
        self.assertEqual(fake.files, snapshot)

    def test_public_files_stay_standalone_and_non_destructive(self):
        script = (HERE / "prepare_witness_copies.py").read_text(encoding="utf-8")
        tree = ast.parse(script)
        imported = set()
        attributes = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
            elif isinstance(node, ast.Attribute):
                attributes.add(node.attr)
        self.assertTrue(
            imported.isdisjoint({"subprocess", "shutil", "tempfile", "socket"})
        )
        self.assertTrue(
            attributes.isdisjoint({
                "unlink", "rmdir", "rmtree", "remove", "system", "popen",
                "Popen", "run", "spawn",
            })
        )
        self.assertNotIn("/tmp", script)
        self.assertNotIn("/home/", script)
        self.assertNotIn("phase6", script)
        self.assertNotIn(".t3", script)

        readme = (HERE / "README.md").read_text(encoding="utf-8")
        for required in (
            "python3 -I plane/tests/first2/prepare_witness_copies.py",
            "--root",
            "c224283",
            "at2_spectral_tests.blood:1975",
            "false != true",
            self.prepare.EXPECTED_REFERENCE_VERDICT,
            self.prepare.EXPECTED_MUTATED_VERDICT,
            self.prepare.WITNESS_FILTER,
            "simulation Python",
            "python_simulation",
            "check_sha",
            "0.0.22",
            "1000",
            "flock -n -x 9",
            "6442450944",
            "4294967296",
            "history/c4380be4",
            "history/a5ae2b19",
            "source_generation",
            "a5ae2b19745a2a3b8aac4e397843529c78ed90b020a8727875674de84dd61497",
            "55fed97d6ec05722ccea1dca3efb6b1a609ff8ce3568ab1cdf427db5b2fca1c1",
            "a4048a79976acb0d7b4b3e29e22d941563cf57ec5be1e3269761654112d84844",
            "4872f75ec15d0f69533cde900dc63093641f0143268040c86d9704608036170f",
            "5b9c4e4fcb81d5ee9fbe144570878ef16c922a1d98c5a5f67a38529bf5c5c55b",
            "75bdb3276eb209161ead076975de38723b7d24f05f44fa06ece6fd1b495294ac",
        ):
            self.assertIn(required, readme)
        for inventory in (
            self.prepare.HISTORICAL_REPLACED_SHA256,
            self.prepare.CURRENT_REPLACED_SHA256,
            self.prepare.PLANE_STRAIN_ADDED_SHA256,
            self.prepare.PINNED_SHA256,
        ):
            for name, digest in inventory.items():
                self.assertTrue(any(name in line and digest in line for line in readme.splitlines()), name)
        for name in self.prepare.LATER_ADDED_SOURCES:
            self.assertIn(name, readme)
        self.assertLess(
            readme.index(self.prepare.EXPECTED_REFERENCE_VERDICT),
            readme.index("run_logged mutated-check"),
        )
        self.assertLess(
            readme.index("expect_log_line reference-check 'ok: check'"),
            readme.index("run_logged mutated-check"),
        )
        self.assertLess(
            readme.index("expect_log_line mutated-check 'ok: check'"),
            readme.index("run_logged mutated-test"),
        )
        self.assertNotIn("/home/", readme)
        self.assertNotIn(".t3", readme)


if __name__ == "__main__":
    unittest.main(verbosity=2)
