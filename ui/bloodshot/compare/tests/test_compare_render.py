import contextlib
import fcntl
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from ui import examples as compare_examples
from ui.bloodshot.compare import prepare
from ui.compare import run as compare_run
from ui.glb.glb import decode_glb

ROOT = Path(__file__).resolve().parents[4]
AT2_DIR = ROOT / "ui/compare/out/at2"
ELASTIC_DIR = ROOT / "ui/compare/out/elastic"
AT2_OFFSET_DIR = ROOT / "ui/compare/out/93e6d91/at2-offset"


def _fake_binary_info() -> dict:
    return {
        "name": "plane",
        "origin": "source_tree",
        "path": "plane/build/plane",
        "sha256": "0" * 64,
        "bytes": 1234,
    }


def _synthetic_result(example_id: str, loads: list[float]) -> dict:
    _mesh, nodes_mm, _cells = compare_examples.geometry(example_id)
    has_damage = example_id == compare_examples.DAMAGE_ID
    frames = []
    for load in loads:
        u_um = [
            [
                load * (x_mm / 1000.0),
                -compare_examples.ELASTIC_POISSON * (load / 1000.0) * y_mm,
            ]
            for x_mm, y_mm in nodes_mm
        ]
        u_um = [[ux, uy] for ux, uy in u_um]
        frames.append({
            "displacement_um": float(load),
            "force_n": max(1e-6, 1e-3 * float(load)),
            "u_um": u_um,
            "damage": (
                [min(1.0, 0.2 + 0.01 * idx) for idx in range(len(nodes_mm))]
                if has_damage else None
            ),
        })
    return {"frames": frames}


def _serialize_export(dest: Path, example_id: str, a_um: float, b_um: float) -> dict:
    steps = compare_examples.STEPS
    result_a = _synthetic_result(example_id, [a_um * step for step in steps])
    result_b = _synthetic_result(example_id, [b_um * step for step in steps])
    return compare_run.write_bundle(
        example_id, a_um, b_um, result_a, result_b, dest,
        _fake_binary_info())


def _strip_current_contract(work: Path) -> None:
    """Transforme un manifeste courant en contrat historique cohérent."""
    manifest_path = work / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["checks"]["binary_unchanged_across_runs"]
    del manifest["comparison_rules"]["matching_tolerance_um"]
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _copy_dir(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _update_manifest_hash(work: Path, filename: str) -> None:
    manifest_path = work / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw = (work / filename).read_bytes()
    manifest["outputs"][filename]["bytes"] = len(raw)
    manifest["outputs"][filename]["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _snapshot_tree(root: Path) -> dict:
    if not root.exists():
        return {}
    snap = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            snap[rel] = ("link", os.readlink(path))
        elif path.is_dir():
            snap[rel] = ("dir",)
        elif path.is_file():
            snap[rel] = ("file", hashlib.sha256(path.read_bytes()).hexdigest())
    return snap


def _fake_media_hash(out: Path) -> str:
    data = (out / "scene.glb").read_bytes() + (out / "plan.txt").read_bytes()
    return hashlib.sha256(data).hexdigest()


def _rewrite_checksums(out: Path, exclude: tuple[str, ...] = ()) -> None:
    files = []
    for name in ("manifest.json", "plan.txt", "scene.glb"):
        if name not in exclude and (out / name).is_file():
            files.append(name)
    if (out / "stills").is_dir():
        for path in sorted((out / "stills").glob("f[0-9]*.png")):
            rel = path.relative_to(out).as_posix()
            if rel not in exclude:
                files.append(rel)
    if "compare.mp4" not in exclude and (out / "compare.mp4").is_file():
        files.append("compare.mp4")
    lines = []
    for name in files:
        digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}\n")
    (out / "checksums.sha256").write_text("".join(lines), encoding="ascii")


def _make_fake_render_fixture(tmp: Path) -> dict:
    """Mini-arborescence avec moteur Bloodshot factice, sans calcul lourd."""
    root = tmp / "fixture"
    comp = root / "ui/bloodshot/compare"
    (comp / "scripts").mkdir(parents=True)
    (comp / "film").mkdir()
    shutil.copy2(ROOT / "ui/bloodshot/compare/scripts/render.sh",
                 comp / "scripts/render.sh")
    shutil.copy2(ROOT / "ui/bloodshot/compare/prepare.py", comp / "prepare.py")
    shutil.copy2(ROOT / "ui/bloodshot/compare/__init__.py", comp / "__init__.py")
    shutil.copy2(ROOT / "ui/bloodshot/compare/film/catory_compare.blood",
                 comp / "film/catory_compare.blood")
    (root / "ui/bloodshot/scripts").mkdir(parents=True)
    shutil.copy2(ROOT / "ui/bloodshot/scripts/env.sh",
                 root / "ui/bloodshot/scripts/env.sh")
    (root / "ui/glb").mkdir(parents=True)
    shutil.copy2(ROOT / "ui/__init__.py", root / "ui/__init__.py")
    shutil.copy2(ROOT / "ui/glb/__init__.py", root / "ui/glb/__init__.py")
    shutil.copy2(ROOT / "ui/glb/glb.py", root / "ui/glb/glb.py")

    fake = tmp / "fake-bs"
    (fake / "scripts").mkdir(parents=True)
    (fake / "src/examples/studies").mkdir(parents=True)
    (fake / "src/package.blood").write_text(
        'batch "src/examples/studies/*.blood"\n', encoding="utf-8")
    engine = fake / "scripts/bloodshot"
    engine.write_text(r"""#!/usr/bin/env bash
set -euo pipefail
bsdir=$(cd "$(dirname "$0")/.." && pwd)
if [ -d "$bsdir/inuse" ]; then
  echo OVERLAP >> "$bsdir/events.log"
  exit 99
fi
mkdir "$bsdir/inuse"
trap 'rmdir "$bsdir/inuse"' EXIT
if [ -f "$bsdir/sleep" ]; then sleep "$(cat "$bsdir/sleep")"; fi
cmd=${1:?}
shift
hash=$(cat "$bsdir/target/catory-compare-data/scene.glb" "$bsdir/target/catory-compare-data/plan.txt" | sha256sum | awk '{print $1}')
printf '%s %s\n' "$cmd" "$hash" >> "$bsdir/events.log"
case "$cmd" in
  frame)
    out=$3
    mkdir -p "$bsdir/target" "$(dirname "$out")"
    cat > "$bsdir/target/catory_compare" <<'INNER'
#!/usr/bin/env bash
set -euo pipefail
bsdir=$(cd "$(dirname "$0")/.." && pwd)
if [ -d "$bsdir/inuse" ]; then
  echo OVERLAP >> "$bsdir/events.log"
  exit 99
fi
mkdir "$bsdir/inuse"
trap 'rmdir "$bsdir/inuse"' EXIT
if [ -f "$bsdir/sleep" ]; then sleep "$(cat "$bsdir/sleep")"; fi
stills=""
ats=""
while [ $# -gt 0 ]; do
  case "$1" in
    --stills) stills=$2; shift 2 ;;
    --at) ats=$2; shift 2 ;;
    *) shift ;;
  esac
done
if [ -f "$bsdir/fail-stills" ]; then
  echo "fake stills failure" >&2
  exit 9
fi
mkdir -p "$stills"
hash=$(cat "$bsdir/target/catory-compare-data/scene.glb" "$bsdir/target/catory-compare-data/plan.txt" | sha256sum | awk '{print $1}')
IFS=',' read -ra parts <<< "$ats"
for at in "${parts[@]}"; do
  printf 'STILL %s %s\n' "$hash" "$at" > "$stills/${at}.png"
done
INNER
    chmod +x "$bsdir/target/catory_compare"
    if [ -f "$bsdir/fail-frame" ]; then exit 8; fi
    printf 'FRAME %s %s\n' "$hash" "$(basename "$out")" > "$out"
    ;;
  render)
    out=$2
    if [ -f "$bsdir/fail-movie" ]; then
      echo "fake movie failure" >&2
      exit 7
    fi
    mkdir -p "$(dirname "$out")"
    printf 'MOVIE %s\n' "$hash" > "$out"
    ;;
  *)
    echo "fake engine: commande inconnue $cmd" >&2
    exit 2
    ;;
esac
""", encoding="utf-8")
    engine.chmod(0o755)
    return {
        "root": root,
        "comp": comp,
        "script": comp / "scripts/render.sh",
        "fake": fake,
        "env": {
            **os.environ,
            "CATORY_BS_SRC": str(fake),
            "CATORY_HEAVY_LOCK": str(tmp / "heavy.lock"),
            "CATORY_LOCK_WAIT": "30",
        },
    }


def _run_fake_render(fixture: dict, dataset: Path, mode: str, out: Path,
                     timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(fixture["script"]), str(dataset), mode, str(out)],
        cwd=fixture["root"], env=fixture["env"], capture_output=True,
        text=True, timeout=timeout, check=False)


class UnitAndScaleTests(unittest.TestCase):
    def test_colour_scale_bounds(self):
        self.assertAlmostEqual(prepare.colour(0.0, 1.0)[2], prepare.linear(84))
        self.assertAlmostEqual(prepare.colour(1.0, 1.0)[0], prepare.linear(253))
        for bad_val, bad_top in ((-0.1, 1.0), (1.1, 1.0), (0.5, 0.0), (math.nan, 1.0)):
            with self.subTest(val=bad_val, top=bad_top), self.assertRaises(prepare.InputError):
                prepare.colour(bad_val, bad_top)

    def test_cli_requires_dataset_or_input(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = prepare.main([])
        self.assertEqual(code, 1)
        self.assertIn("--dataset ou --input requis", stderr.getvalue())

    def test_match_step_common_convention_regressions(self):
        # Cas 1 : A=13,2 B=39,6 -> pas 3 de A (9.899999999999999) apparié à 9,9 (indice 0).
        a_step3 = 0.75 * 13.2
        b_disps_1 = [0.25 * 39.6, 0.5 * 39.6, 0.75 * 39.6, 1.0 * 39.6]
        self.assertLess(a_step3, b_disps_1[0])
        self.assertEqual(prepare.match_step(a_step3, b_disps_1), 0)

        # Cas 2 : A=12,4 B=24,8 -> pas 3 à 9,3 équidistant à 6,2 et 12,4 -> choisit 6,2 (indice 0).
        a_step3_tie = 0.75 * 12.4
        b_disps_2 = [0.25 * 24.8, 0.5 * 24.8, 0.75 * 24.8, 1.0 * 24.8]
        self.assertEqual(prepare.match_step(a_step3_tie, b_disps_2), 0)

        # Bornes : hors plage uniquement au-delà de la marge absolue 8 * eps_f64 * scale.
        tol = prepare.match_tolerance(b_disps_1[0], b_disps_1)
        self.assertEqual(prepare.match_step(b_disps_1[0] - 0.5 * tol, b_disps_1), 0)
        self.assertIsNone(prepare.match_step(b_disps_1[0] - 2.0 * tol, b_disps_1))
        self.assertEqual(prepare.match_step(b_disps_1[-1] + 0.5 * tol, b_disps_1), 3)
        self.assertIsNone(prepare.match_step(b_disps_1[-1] + 2.0 * tol, b_disps_1))

    def test_at2_offset_dataset_uses_distinct_output(self):
        args = type("Args", (), {"dataset": "at2-offset", "input": None, "output": None})()
        in_dir, out_dir = prepare._resolve_input_output(args)
        self.assertEqual(in_dir, ROOT / "ui/compare/out/93e6d91/at2-offset")
        self.assertEqual(out_dir, ROOT / "ui/bloodshot/out/compare/93e6d91/at2-offset")
        self.assertNotEqual(out_dir, ROOT / "ui/bloodshot/out/compare/at2")

    def test_render_sh_rejects_bad_mode_and_serializes_under_lock(self):
        script = ROOT / "ui/bloodshot/compare/scripts/render.sh"
        proc = subprocess.run(
            [str(script), "at2", "invalid_mode"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("usage:", proc.stderr)
        body = script.read_text(encoding="utf-8")
        lock_pos = body.index("flock -w")
        prep_pos = body.index("prepare.py")
        copy_pos = body.index("target/catory-compare-data/")
        self.assertLess(lock_pos, prep_pos)
        self.assertLess(lock_pos, copy_pos)

    def test_parse_catory1_rejects_malformed(self):
        sample = (
            "CATORY 1\nNODES 3\n0 0\n1000 0\n0 200\nCELLS 1\n0 1 2\n"
            "FRAMES 1\nFRAME 75 0.5\n0 0 0.1\n75 0 0.1\n0 -2 0.1\nEND\n"
        )
        nodes, cells, frames = prepare.parse_catory1(sample, True, "test")
        self.assertEqual((len(nodes), cells, frames[0][:2]), (3, [[0, 1, 2]], (75.0, 0.5)))
        for bad in (
            sample.replace("END\n", ""),
            sample.replace("0 1 2", "0 1 3"),
            sample.replace("0.1", "1.5"),
            sample.replace("75 0.5", "75 nan"),
            sample.replace("\n", "\r\n"),
            sample + "EXTRA\n",
        ):
            with self.subTest(bad=bad[-24:]), self.assertRaises(prepare.InputError):
                prepare.parse_catory1(bad, True, "test")
        with self.assertRaises(prepare.InputError):
            prepare.parse_catory1(sample, False, "elastic")


class ErrorAndConcordanceTests(unittest.TestCase):
    def _require(self, path: Path) -> Path:
        if not path.is_dir():
            self.skipTest(f"export ui/compare absent : {path}")
        return path

    def test_missing_file_rejected(self):
        src = self._require(AT2_DIR)
        for victim in ("manifest.json", "a.txt", "b.txt", "comparison.csv"):
            with self.subTest(victim=victim), tempfile.TemporaryDirectory() as tmp:
                work = _copy_dir(src, Path(tmp) / "at2")
                (work / victim).unlink()
                with self.assertRaises(prepare.InputError):
                    prepare.build(work)

    def test_corrupted_hash_rejected(self):
        src = self._require(AT2_DIR)
        for victim in ("a.txt", "b.txt", "comparison.csv"):
            with self.subTest(victim=victim), tempfile.TemporaryDirectory() as tmp:
                work = _copy_dir(src, Path(tmp) / "at2")
                raw = bytearray((work / victim).read_bytes())
                raw[-2] ^= 1
                (work / victim).write_bytes(bytes(raw))
                with self.assertRaises(prepare.InputError):
                    prepare.build(work)

    def test_altered_units_or_rules_rejected(self):
        src = self._require(AT2_DIR)
        mutations = (
            ("units", "force", "mN"),
            ("checks", "no_extrapolation", False),
            ("checks", "no_percentages", False),
            ("comparison_rules", "signed_delta", "A - B"),
            ("comparison_rules", "percentages", True),
        )
        for section, key, bad_value in mutations:
            with self.subTest(section=section, key=key), tempfile.TemporaryDirectory() as tmp:
                work = _copy_dir(src, Path(tmp) / "at2")
                mp = work / "manifest.json"
                data = json.loads(mp.read_text(encoding="utf-8"))
                data[section][key] = bad_value
                mp.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(prepare.InputError):
                    prepare.build(work)

    def test_extrapolated_out_of_range_csv_rejected(self):
        src = self._require(AT2_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            work = _copy_dir(src, Path(tmp) / "at2")
            csv_path = work / "comparison.csv"
            lines = csv_path.read_text(encoding="ascii").splitlines()
            # Ligne 3 = a_frame_index 2 (225 um, out_of_b_range) : injecte une valeur B inventée.
            parts = lines[3].split(",")
            parts[4] = "3"
            lines[3] = ",".join(parts)
            csv_path.write_text("\n".join(lines) + "\n", encoding="ascii")
            _update_manifest_hash(work, "comparison.csv")
            with self.assertRaises(prepare.InputError) as ctx:
                prepare.build(work)
            self.assertIn("hors plage B", str(ctx.exception))

    def test_wrong_delta_in_csv_rejected(self):
        src = self._require(AT2_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            work = _copy_dir(src, Path(tmp) / "at2")
            csv_path = work / "comparison.csv"
            lines = csv_path.read_text(encoding="ascii").splitlines()
            parts = lines[1].split(",")
            parts[8] = "0.5"  # delta_force_n falsifié
            lines[1] = ",".join(parts)
            csv_path.write_text("\n".join(lines) + "\n", encoding="ascii")
            _update_manifest_hash(work, "comparison.csv")
            with self.assertRaises(prepare.InputError) as ctx:
                prepare.build(work)
            self.assertIn("concordance CSV", str(ctx.exception))

    def test_at2_concordance_plan_and_geometry(self):
        src = self._require(AT2_DIR)
        scene, plan, manifest = prepare.build(src)
        self.assertEqual(manifest["example_id"], "at2-strip")
        self.assertEqual(manifest["shared_colour_scale"], {"map": "viridis", "field": "damage", "min": 0.0, "max": 1.0})
        self.assertEqual(manifest["b_computed_range_um"], [37.5, 150.0])
        self.assertEqual(manifest["scene_sha256"], hashlib.sha256(scene).hexdigest())

        steps = plan.split("STEP\n")[1:]
        self.assertEqual(len(steps), 4)
        self.assertEqual(plan.count("\nC ") + int(plan.startswith("C ")), 1)

        # Pas 0 et 1 : appariés (75 <-> 75, 150 <-> 150) ; pas 2 et 3 : hors plage B explicite.
        self.assertEqual([s["status"] for s in manifest["steps"]], ["matched", "matched", "out_of_b_range", "out_of_b_range"])
        self.assertIn("u_A = 75,0 µm", steps[0])
        self.assertIn("u_B = 75,0 µm", steps[0])
        self.assertIn("N field_b:1", steps[0])
        self.assertIn("ΔF = F_B − F_A :", steps[0])
        self.assertIn("u_A = 150,0 µm", steps[1])
        self.assertIn("u_B = 150,0 µm", steps[1])
        self.assertIn("N field_b:3", steps[1])

        for idx, u_a_txt in ((2, "225,0 µm"), (3, "300,0 µm")):
            self.assertIn(f"u_A = {u_a_txt}", steps[idx])
            self.assertIn("HORS PLAGE", steps[idx])
            self.assertIn("aucune extrapolation", steps[idx])
            self.assertIn("N field_b:out_of_range", steps[idx])
            self.assertNotIn("N field_b:0", steps[idx])
            self.assertNotIn("N field_b:1", steps[idx])
            self.assertNotIn("N field_b:2", steps[idx])
            self.assertNotIn("N field_b:3", steps[idx])

        for step in steps:
            self.assertIn("Provenance :", step)
            self.assertIn("Limites :", step)
            self.assertIn("Courbes F(u) superposées", step)
            self.assertIn("échelle commune A et B", step)
            self.assertNotIn("%", step)

        # Contrôle du GLB par décodeur indépendant.
        doc, _, decoded = decode_glb(scene)
        node_names = {n["name"] for n in doc["nodes"]}
        for required in ("compare:frame", "field_a:0", "field_a:3", "field_b:1", "field_b:3", "field_b:out_of_range", "cursor:0"):
            self.assertIn(required, node_names)
        self.assertGreater(len(decoded), 0)

    def test_elastic_concordance_shared_scale(self):
        src = self._require(ELASTIC_DIR)
        scene, plan, manifest = prepare.build(src)
        self.assertEqual(manifest["example_id"], "elastic-strip")
        self.assertEqual(manifest["shared_colour_scale"]["field"], "u_norm_um")
        self.assertAlmostEqual(manifest["shared_colour_scale"]["max"], math.hypot(200.0, 12.0), places=3)
        self.assertEqual([s["status"] for s in manifest["steps"]], ["matched", "matched", "out_of_b_range", "out_of_b_range"])
        steps = plan.split("STEP\n")[1:]
        self.assertEqual(len(steps), 4)
        self.assertIn("ΔF = F_B − F_A : 0 N", steps[0])
        self.assertIn("HORS PLAGE", steps[2])
        self.assertIn("aucune extrapolation", steps[3])
        self.assertEqual(manifest["scene_sha256"], hashlib.sha256(scene).hexdigest())

    def test_real_serializer_export_current_contract_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "at2-200-150"
            serialized = _serialize_export(
                work, compare_examples.DAMAGE_ID, 200.0, 150.0)
            self.assertEqual(serialized["checks"], prepare.CURRENT_CHECKS)
            self.assertEqual(serialized["comparison_rules"], prepare.CURRENT_RULES)
            self.assertEqual(serialized["units"], prepare.EXPECTED_UNITS)
            data = prepare.load_and_verify(work)
            self.assertEqual(data["manifest_contract"], "current")
            scene, plan, rendered = prepare.build(work)
            self.assertGreater(len(scene), 0)
            self.assertEqual(rendered["comparison_rules"], prepare.CURRENT_RULES)
            self.assertEqual(
                [step["status"] for step in rendered["steps"]],
                ["matched", "matched", "matched", "out_of_b_range"],
            )

    def test_concordance_with_run_tolerance_and_units(self):
        self.assertEqual(prepare.MATCH_ULP_FACTOR, compare_run.MATCH_TOLERANCE_ULPS)
        self.assertEqual(prepare.FLOAT64_EPS, compare_run.MATCH_EPSILON)
        self.assertEqual(prepare.MATCHING_TOLERANCE_UM, compare_run.build_manifest(
            compare_examples.DAMAGE_ID, 200.0, 150.0, _fake_binary_info(),
            {
                "a_frames": 4, "b_frames": 4, "matched_frames": 3,
                "unavailable_frames": 1, "b_computed_range_um": [37.5, 150.0],
                "node_count": 9, "cell_count": 8,
            },
            {
                "a.txt": {"format": "CATORY 1", "bytes": 1, "sha256": "0" * 64},
                "b.txt": {"format": "CATORY 1", "bytes": 1, "sha256": "0" * 64},
                "comparison.csv": {"format": "csv-ascii-lf", "bytes": 1, "sha256": "0" * 64, "rows": 4},
            },
        )["comparison_rules"]["matching_tolerance_um"])
        for a_disp, b_disps in (
            (13.2 * 0.75, [39.6 * 0.25, 39.6 * 0.5, 39.6 * 0.75, 39.6]),
            (12.4 * 0.75, [24.8 * 0.25, 24.8 * 0.5, 24.8 * 0.75, 24.8]),
            (9.899999999999999, [9.9, 19.8]),
            (200.0, [37.5, 75.0, 112.5, 150.0]),
        ):
            with self.subTest(a=a_disp):
                self.assertEqual(
                    prepare.match_tolerance(a_disp, b_disps),
                    compare_run.match_tolerance_um(a_disp, b_disps),
                )
                self.assertEqual(
                    prepare.match_step(a_disp, b_disps),
                    compare_run.match_step(a_disp, b_disps),
                )

    def test_historical_contract_accepted_without_inventing_guarantees(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "historical"
            _serialize_export(work, compare_examples.DAMAGE_ID, 200.0, 150.0)
            _strip_current_contract(work)
            data = prepare.load_and_verify(work)
            self.assertEqual(data["manifest_contract"], "historical")
            scene, plan, rendered = prepare.build(work)
            self.assertGreater(len(scene), 0)
            self.assertEqual(
                rendered["comparison_rules"], prepare.HISTORICAL_RULES)
            self.assertNotIn("matching_tolerance_um", rendered["comparison_rules"])
            self.assertNotIn("binary_unchanged_across_runs", json.dumps(rendered))
            self.assertNotIn("%", plan)

    def test_historical_matching_keeps_strict_bounds_for_old_exports(self):
        a_um, b_um = 13.2, 39.6
        b_steps = [b_um * step for step in compare_examples.STEPS]
        a_step2 = a_um * 0.75
        self.assertLess(a_step2, b_steps[0])
        self.assertEqual(prepare.match_step(a_step2, b_steps), 0)
        self.assertIsNone(prepare.match_step_historical(a_step2, b_steps))
        self.assertEqual(prepare.match_step_historical(a_um, b_steps), 0)

        with tempfile.TemporaryDirectory() as tmp:
            old_work = Path(tmp) / "old"
            _serialize_export(old_work, compare_examples.ELASTIC_ID, a_um, b_um)
            # Réécrire la ligne historique attendue (pas 2 hors plage stricte).
            csv_path = old_work / "comparison.csv"
            lines = csv_path.read_text(encoding="ascii").splitlines()
            header = lines[0].split(",")
            row2 = lines[3].split(",")
            row2[3] = "out_of_b_range"
            for index in range(4, len(header)):
                row2[index] = ""
            lines[3] = ",".join(row2)
            csv_path.write_text("\n".join(lines) + "\n", encoding="ascii")
            _update_manifest_hash(old_work, "comparison.csv")
            manifest_path = old_work / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["summary"]["matched_frames"] = 1
            manifest["summary"]["unavailable_frames"] = 3
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            # Même CSV sous contrat courant : refusé (la tolérance actuelle apparierait le pas 2).
            with self.assertRaises(prepare.InputError):
                prepare.load_and_verify(old_work)
            _strip_current_contract(old_work)
            data = prepare.load_and_verify(old_work)
            self.assertEqual(data["manifest_contract"], "historical")
            self.assertEqual(
                [row["status"] for row in data["rows"]],
                ["out_of_b_range", "out_of_b_range", "out_of_b_range", "matched"],
            )

    def test_hybrid_unknown_false_and_tampered_contract_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            _serialize_export(base, compare_examples.DAMAGE_ID, 200.0, 150.0)
            base_manifest = json.loads(
                (base / "manifest.json").read_text(encoding="utf-8"))
            mutations = []
            for name, mutate in (
                ("checks_hybrid", lambda m: m["checks"].pop("binary_unchanged_across_runs")),
                ("rules_hybrid", lambda m: m["comparison_rules"].pop("matching_tolerance_um")),
                ("checks_false", lambda m: m["checks"].__setitem__("binary_unchanged_across_runs", False)),
                ("checks_bool_int", lambda m: m["checks"].__setitem__("catory_format_version", True)),
                ("checks_unknown", lambda m: m["checks"].__setitem__("extra", True)),
                ("rules_wrong_tol", lambda m: m["comparison_rules"].__setitem__("matching_tolerance_um", "0")),
                ("rules_unknown", lambda m: m["comparison_rules"].__setitem__("extra", False)),
                ("units_unknown", lambda m: m["units"].__setitem__("extra", "x")),
                ("top_unknown", lambda m: m.__setitem__("extra", 1)),
                ("example_unknown", lambda m: m["example"].__setitem__("extra", 1)),
                ("outputs_unknown", lambda m: m["outputs"]["a.txt"].__setitem__("extra", 1)),
            ):
                mutations.append((name, mutate))
            for name, mutate in mutations:
                with self.subTest(mutation=name), tempfile.TemporaryDirectory() as sub:
                    work = Path(sub) / "work"
                    shutil.copytree(base, work)
                    manifest = json.loads(json.dumps(base_manifest))
                    mutate(manifest)
                    (work / "manifest.json").write_text(
                        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    with self.assertRaises(prepare.InputError):
                        prepare.build(work)

    def test_tiny_csv_alteration_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "tiny"
            _serialize_export(work, compare_examples.DAMAGE_ID, 200.0, 150.0)
            csv_path = work / "comparison.csv"
            lines = csv_path.read_text(encoding="ascii").splitlines()
            parts = lines[1].split(",")
            parts[7] = "-12.500000000000002"  # altération infime de delta_displacement
            lines[1] = ",".join(parts)
            csv_path.write_text("\n".join(lines) + "\n", encoding="ascii")
            _update_manifest_hash(work, "comparison.csv")
            with self.assertRaises(prepare.InputError) as ctx:
                prepare.build(work)
            self.assertIn("concordance CSV", str(ctx.exception))

    def test_at2_offset_real_bundle_contract_and_concordance(self):
        if not AT2_OFFSET_DIR.is_dir():
            self.skipTest(f"export ui/compare absent : {AT2_OFFSET_DIR}")
        data = prepare.load_and_verify(AT2_OFFSET_DIR)
        self.assertEqual(data["manifest_contract"], "current")
        self.assertEqual(data["binary_sha256"], "084ca858945cbfdeb05de4210d0d0d96253a562ad03d18bf8d6b390a5a98491b")
        self.assertEqual(data["manifest"]["parameters"]["a_um"], 200.0)
        self.assertEqual(data["manifest"]["parameters"]["b_um"], 150.0)
        self.assertEqual(data["manifest"]["comparison_rules"]["matching_tolerance_um"],
                         prepare.MATCHING_TOLERANCE_UM)
        self.assertEqual(
            [row["status"] for row in data["rows"]],
            ["matched", "matched", "matched", "out_of_b_range"],
        )
        self.assertEqual(data["rows"][0]["delta_displacement_um"], -12.5)
        self.assertEqual(data["rows"][1]["delta_displacement_um"], 12.5)
        self.assertEqual(data["rows"][2]["delta_displacement_um"], 0.0)
        self.assertIsNotNone(data["rows"][1]["delta_u_norm_max_um"])
        self.assertGreater(abs(data["rows"][0]["delta_displacement_um"]), 0.0)
        self.assertGreater(abs(data["rows"][1]["delta_displacement_um"]), 0.0)
        scene, plan, rendered = prepare.build(AT2_OFFSET_DIR)
        self.assertEqual(rendered["b_computed_range_um"], [37.5, 150.0])
        self.assertEqual([step["status"] for step in rendered["steps"]],                         ["matched", "matched", "matched", "out_of_b_range"])
        self.assertEqual(plan.count("STEP\n"), 4)
        self.assertIn("u_A = 200,0 µm", plan.split("STEP\n")[-1])
        self.assertIn("aucune extrapolation", plan.split("STEP\n")[-1])
        self.assertGreater(len(scene), 0)

    def test_publication_scan_clean(self):
        if not (ROOT / "tools/publish.py").is_file():
            self.skipTest("tools/publish.py absent")
        from tools import publish

        comp_dir = ROOT / "ui/bloodshot/compare"
        for path in sorted(comp_dir.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                rel = path.relative_to(ROOT).as_posix()
                with self.subTest(file=rel):
                    publish.scan(rel, path.read_text(encoding="utf-8"))


class RenderScriptSafetyTests(unittest.TestCase):
    def _case(self, fixture: dict, name: str, example_id: str,
              a_um: float, b_um: float) -> Path:
        dest = fixture["root"] / "exports" / name
        _serialize_export(dest, example_id, a_um, b_um)
        return dest

    def test_lint_isolated_and_cleans_temp_without_touching_lot(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _make_fake_render_fixture(Path(tmp))
            case = self._case(fx, "at2-200-150", compare_examples.DAMAGE_ID, 200.0, 150.0)
            out = fx["root"] / "lot with space"
            proc = _run_fake_render(fx, case, "stills", out)
            self.assertEqual(proc.returncode, 0, proc)
            (out / "keep.txt").write_text("tiers", encoding="utf-8")
            (out / "stills" / "keep.png").write_bytes(b"TIERS")
            before = _snapshot_tree(out)
            proc = _run_fake_render(fx, case, "lint", out)
            self.assertEqual(proc.returncode, 0, proc)
            self.assertEqual(_snapshot_tree(out), before)
            cache_tmp = fx["root"] / "ui/bloodshot/.cache/tmp"
            self.assertEqual(list(cache_tmp.glob("catory-render.*")), [])
            scratch = fx["fake"] / "target/catory-compare-data"
            self.assertFalse((scratch / "lint.png").exists())

            missing = fx["root"] / "absent-lot"
            proc = _run_fake_render(fx, case, "lint", missing)
            self.assertEqual(proc.returncode, 0, proc)
            self.assertFalse(missing.exists())
            self.assertEqual(list(cache_tmp.glob("catory-render.*")), [])

            (fx["fake"] / "fail-frame").write_text("1", encoding="utf-8")
            proc = _run_fake_render(fx, case, "lint", out)
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(_snapshot_tree(out), before)
            self.assertEqual(list(cache_tmp.glob("catory-render.*")), [])
            self.assertFalse((scratch / "lint.png").exists())

    def test_movie_and_stills_failure_leave_existing_lot_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _make_fake_render_fixture(Path(tmp))
            case_a = self._case(fx, "a", compare_examples.DAMAGE_ID, 200.0, 150.0)
            case_b = self._case(fx, "b", compare_examples.ELASTIC_ID, 200.0, 100.0)
            out = fx["root"] / "lot"
            proc = _run_fake_render(fx, case_a, "movie", out)
            self.assertEqual(proc.returncode, 0, proc)
            before = _snapshot_tree(out)
            (fx["fake"] / "fail-movie").write_text("1", encoding="utf-8")
            proc = _run_fake_render(fx, case_b, "movie", out)
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(_snapshot_tree(out), before)
            self.assertIn("fake movie failure", proc.stderr)
            (fx["fake"] / "fail-movie").unlink()

            proc = _run_fake_render(fx, case_a, "stills", out)
            self.assertEqual(proc.returncode, 0, proc)
            before = _snapshot_tree(out)
            (fx["fake"] / "fail-stills").write_text("1", encoding="utf-8")
            proc = _run_fake_render(fx, case_b, "stills", out)
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(_snapshot_tree(out), before)
            self.assertIn("fake stills failure", proc.stderr)
            cache_tmp = fx["root"] / "ui/bloodshot/.cache/tmp"
            self.assertEqual(list(cache_tmp.glob("catory-render.*")), [])

    def test_alternating_cases_never_mix_and_preserve_third_party_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _make_fake_render_fixture(Path(tmp))
            case_a = self._case(fx, "at2", compare_examples.DAMAGE_ID, 200.0, 150.0)
            case_b = self._case(fx, "elastic", compare_examples.ELASTIC_ID, 200.0, 100.0)
            out = fx["root"] / "lot"
            out.mkdir()
            (out / "keep.txt").write_text("tiers", encoding="utf-8")
            (out / "stills").mkdir()
            (out / "stills" / "keep.png").write_bytes(b"TIERS-PNG")

            proc = _run_fake_render(fx, case_a, "stills", out)
            self.assertEqual(proc.returncode, 0, proc)
            manifest_a = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest_a["example_id"], "at2-strip")
            self.assertNotIn("keep.png", (out / "checksums.sha256").read_text())
            hash_a = _fake_media_hash(out)
            self.assertEqual((out / "stills/f30.png").read_text(), f"STILL {hash_a} f30\n")

            proc = _run_fake_render(fx, case_a, "movie", out)
            self.assertEqual(proc.returncode, 0, proc)
            self.assertTrue((out / "compare.mp4").is_file())
            self.assertIn(f"MOVIE {hash_a}", (out / "compare.mp4").read_text())
            self.assertEqual((out / "stills/f30.png").read_text(), f"STILL {hash_a} f30\n")
            checksums_a = (out / "checksums.sha256").read_text()
            self.assertIn("compare.mp4", checksums_a)
            self.assertIn("stills/f30.png", checksums_a)
            self.assertNotIn("time-", checksums_a)

            proc = _run_fake_render(fx, case_b, "stills", out)
            self.assertEqual(proc.returncode, 0, proc)
            manifest_b = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest_b["example_id"], "elastic-strip")
            self.assertFalse((out / "compare.mp4").exists())
            self.assertFalse((out / "time-movie.txt").exists())
            hash_b = _fake_media_hash(out)
            self.assertNotEqual(hash_a, hash_b)
            self.assertEqual((out / "stills/f30.png").read_text(), f"STILL {hash_b} f30\n")
            self.assertNotIn(hash_a, (out / "checksums.sha256").read_text())
            self.assertEqual((out / "keep.txt").read_text(encoding="utf-8"), "tiers")
            self.assertEqual((out / "stills/keep.png").read_bytes(), b"TIERS-PNG")
            self.assertNotIn("keep.png", (out / "checksums.sha256").read_text())

            proc = _run_fake_render(fx, case_b, "movie", out)
            self.assertEqual(proc.returncode, 0, proc)
            self.assertEqual((out / "stills/f30.png").read_text(), f"STILL {hash_b} f30\n")
            self.assertIn(f"MOVIE {hash_b}", (out / "compare.mp4").read_text())
            self.assertEqual((out / "stills/keep.png").read_bytes(), b"TIERS-PNG")
            checksum = subprocess.run(
                ["sha256sum", "-c", "checksums.sha256"], cwd=out,
                capture_output=True, text=True, check=False)
            self.assertEqual(checksum.returncode, 0, checksum)

    def test_without_manifest_third_party_reserved_time_files_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _make_fake_render_fixture(Path(tmp))
            case = self._case(fx, "a", compare_examples.DAMAGE_ID, 200.0, 150.0)
            out = fx["root"] / "third-party-lot"
            out.mkdir()
            (out / "time-build.txt").write_text("TIERS-BUILD\n", encoding="utf-8")
            (out / "time-stills.txt").write_text("TIERS-STILLS\n", encoding="utf-8")
            (out / "time-movie.txt").write_text("TIERS-MOVIE\n", encoding="utf-8")
            (out / "keep.txt").write_text("KEEP\n", encoding="utf-8")
            before = _snapshot_tree(out)
            for mode in ("stills", "movie"):
                with self.subTest(mode=mode):
                    proc = _run_fake_render(fx, case, mode, out)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn("réservé tiers", proc.stderr)
                    self.assertEqual(_snapshot_tree(out), before)
            cache_tmp = fx["root"] / "ui/bloodshot/.cache/tmp"
            self.assertEqual(list(cache_tmp.glob("catory-render.*")), [])
            # lint ne touche jamais OUT_DIR, même avec des fichiers tiers.
            proc = _run_fake_render(fx, case, "lint", out)
            self.assertEqual(proc.returncode, 0, proc)
            self.assertEqual(_snapshot_tree(out), before)

    def test_movie_preserves_only_verified_same_scene_and_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            for scenario in ("same", "plan_changed", "scene_absent", "capture_tampered"):
                with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as sub:
                    fx = _make_fake_render_fixture(Path(sub))
                    case = self._case(fx, "a", compare_examples.DAMAGE_ID, 200.0, 150.0)
                    out = fx["root"] / "lot"
                    out.mkdir()
                    (out / "keep.txt").write_text("TIERS\n", encoding="utf-8")
                    (out / "time-extra.txt").write_text("TIERS-TIME\n", encoding="utf-8")
                    proc = _run_fake_render(fx, case, "stills", out)
                    self.assertEqual(proc.returncode, 0, proc)
                    hash_a = _fake_media_hash(out)
                    if scenario == "plan_changed":
                        (out / "plan.txt").write_bytes(
                            (out / "plan.txt").read_bytes() + b"\n")
                        _rewrite_checksums(out)
                    elif scenario == "scene_absent":
                        (out / "scene.glb").unlink()
                    elif scenario == "capture_tampered":
                        (out / "stills/f30.png").write_text("TAMPERED\n", encoding="utf-8")
                    proc = _run_fake_render(fx, case, "movie", out)
                    self.assertEqual(proc.returncode, 0, proc)
                    self.assertIn(f"MOVIE {hash_a}", (out / "compare.mp4").read_text())
                    checksums = (out / "checksums.sha256").read_text(encoding="ascii")
                    self.assertEqual((out / "keep.txt").read_text(encoding="utf-8"), "TIERS\n")
                    self.assertEqual(
                        (out / "time-extra.txt").read_text(encoding="utf-8"),
                        "TIERS-TIME\n")
                    self.assertNotIn("time-", checksums)
                    if scenario == "same":
                        self.assertTrue((out / "stills/f30.png").is_file())
                        self.assertIn("stills/f30.png", checksums)
                        self.assertTrue((out / "time-build.txt").is_file())
                        self.assertTrue((out / "time-stills.txt").is_file())
                    else:
                        self.assertFalse((out / "stills/f30.png").exists())
                        self.assertNotIn("stills/f30.png", checksums)
                        self.assertFalse((out / "time-build.txt").exists())
                        self.assertFalse((out / "time-stills.txt").exists())
                    self.assertEqual(
                        subprocess.run(["sha256sum", "-c", "checksums.sha256"],
                                       cwd=out, capture_output=True, text=True,
                                       check=False).returncode, 0)

    def test_stills_a_then_movie_b_removes_obsolete_times_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _make_fake_render_fixture(Path(tmp))
            case_a = self._case(fx, "a", compare_examples.DAMAGE_ID, 200.0, 150.0)
            case_b = self._case(fx, "b", compare_examples.ELASTIC_ID, 200.0, 100.0)
            out = fx["root"] / "lot"
            out.mkdir()
            proc = _run_fake_render(fx, case_a, "stills", out)
            self.assertEqual(proc.returncode, 0, proc)
            self.assertTrue((out / "time-build.txt").is_file())
            self.assertTrue((out / "time-stills.txt").is_file())
            for name in ("time-build.txt", "time-stills.txt", "time-movie.txt"):
                self.assertNotIn(name, (out / "checksums.sha256").read_text())
            (out / "time-extra.txt").write_text("TIERS\n", encoding="utf-8")
            proc = _run_fake_render(fx, case_b, "movie", out)
            self.assertEqual(proc.returncode, 0, proc)
            self.assertFalse((out / "time-build.txt").exists())
            self.assertFalse((out / "time-stills.txt").exists())
            self.assertTrue((out / "time-movie.txt").is_file())
            self.assertEqual((out / "time-extra.txt").read_text(encoding="utf-8"), "TIERS\n")
            checksums = (out / "checksums.sha256").read_text()
            self.assertIn("compare.mp4", checksums)
            for name in ("time-build.txt", "time-stills.txt", "time-movie.txt", "time-extra.txt"):
                self.assertNotIn(name, checksums)
            self.assertFalse((out / "stills/f30.png").exists())

    def test_locked_revalidation_rejects_symlinks_created_while_waiting(self):
        with tempfile.TemporaryDirectory() as tmp:
            for victim, link_kind in (("plan.txt", "file"), ("stills", "dir")):
                with self.subTest(victim=victim), tempfile.TemporaryDirectory() as sub:
                    fx = _make_fake_render_fixture(Path(sub))
                    case_a = self._case(fx, "a", compare_examples.DAMAGE_ID, 200.0, 150.0)
                    case_b = self._case(fx, "b", compare_examples.ELASTIC_ID, 200.0, 100.0)
                    out = fx["root"] / "lot"
                    proc = _run_fake_render(fx, case_a, "stills", out)
                    self.assertEqual(proc.returncode, 0, proc)
                    outside = fx["root"] / ("outside-dir" if link_kind == "dir" else "outside.txt")
                    if link_kind == "dir":
                        outside.mkdir()
                    else:
                        outside.write_text("OUTSIDE\n", encoding="utf-8")
                    lock_path = Path(fx["env"]["CATORY_HEAVY_LOCK"])
                    with lock_path.open("a+") as lock_handle:
                        fcntl.flock(lock_handle, fcntl.LOCK_EX)
                        process = subprocess.Popen(
                            [str(fx["script"]), str(case_b), "stills", str(out)],
                            cwd=fx["root"], env=fx["env"], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
                        time.sleep(0.2)
                        target = out / victim
                        if target.is_dir():
                            shutil.rmtree(target)
                        elif target.exists() or target.is_symlink():
                            target.unlink()
                        target.symlink_to(outside, target_is_directory=(link_kind == "dir"))
                        fcntl.flock(lock_handle, fcntl.LOCK_UN)
                        stdout, stderr = process.communicate(timeout=60)
                    self.assertNotEqual(process.returncode, 0, (stdout, stderr))
                    self.assertIn("symbolique", stderr)
                    if link_kind == "dir":
                        self.assertEqual(list(outside.iterdir()), [])
                    else:
                        self.assertEqual(outside.read_text(encoding="utf-8"), "OUTSIDE\n")

    def test_prepublication_revalidation_rejects_late_symlink_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _make_fake_render_fixture(Path(tmp))
            case_a = self._case(fx, "a", compare_examples.DAMAGE_ID, 200.0, 150.0)
            case_b = self._case(fx, "b", compare_examples.ELASTIC_ID, 200.0, 100.0)
            out = fx["root"] / "lot"
            proc = _run_fake_render(fx, case_a, "movie", out)
            self.assertEqual(proc.returncode, 0, proc)
            outside = fx["root"] / "outside-plan.txt"
            outside.write_text("OUTSIDE\n", encoding="utf-8")
            before_compare = (out / "compare.mp4").read_bytes()
            before_manifest = (out / "manifest.json").read_bytes()
            (fx["fake"] / "sleep").write_text("0.5", encoding="utf-8")
            process = subprocess.Popen(
                [str(fx["script"]), str(case_b), "movie", str(out)],
                cwd=fx["root"], env=fx["env"], stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True)
            deadline = time.monotonic() + 10
            while not (fx["fake"] / "inuse").exists():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.01)
            (out / "plan.txt").unlink()
            (out / "plan.txt").symlink_to(outside)
            stdout, stderr = process.communicate(timeout=60)
            (fx["fake"] / "sleep").unlink()
            self.assertNotEqual(process.returncode, 0, (stdout, stderr))
            self.assertIn("symbolique", stderr)
            self.assertEqual(outside.read_text(encoding="utf-8"), "OUTSIDE\n")
            self.assertEqual((out / "compare.mp4").read_bytes(), before_compare)
            self.assertEqual((out / "manifest.json").read_bytes(), before_manifest)
            cache_tmp = fx["root"] / "ui/bloodshot/.cache/tmp"
            self.assertEqual(list(cache_tmp.glob("catory-render.*")), [])

    def test_movie_after_corrupted_old_plan_never_certifies_stale_stills(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _make_fake_render_fixture(Path(tmp))
            case_a = self._case(fx, "a", compare_examples.DAMAGE_ID, 200.0, 150.0)
            case_b = self._case(fx, "b", compare_examples.ELASTIC_ID, 200.0, 100.0)
            out = fx["root"] / "lot"
            out.mkdir()
            (out / "keep.txt").write_text("TIERS\n", encoding="utf-8")
            proc = _run_fake_render(fx, case_a, "stills", out)
            self.assertEqual(proc.returncode, 0, proc)
            (out / "stills/keep.png").write_bytes(b"TIERS-PNG")
            (out / "plan.txt").write_text("STEP\n", encoding="ascii")
            proc = _run_fake_render(fx, case_b, "movie", out)
            self.assertEqual(proc.returncode, 0, proc)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["example_id"], "elastic-strip")
            self.assertFalse((out / "stills/f30.png").exists())
            self.assertFalse((out / "stills/f90.png").exists())
            self.assertFalse((out / "stills/f150.png").exists())
            self.assertFalse((out / "stills/f210.png").exists())
            self.assertEqual((out / "stills/keep.png").read_bytes(), b"TIERS-PNG")
            checksums = (out / "checksums.sha256").read_text(encoding="ascii")
            self.assertIn("compare.mp4", checksums)
            self.assertNotIn("stills/", checksums)
            self.assertIn(
                f"MOVIE {_fake_media_hash(out)}",
                (out / "compare.mp4").read_text())
            self.assertEqual(
                subprocess.run(["sha256sum", "-c", "checksums.sha256"],
                               cwd=out, capture_output=True, text=True,
                               check=False).returncode, 0)

    def test_reserved_non_regular_files_and_bad_stills_refused_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            for scenario in ("compare_dir", "stills_file"):
                with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as sub:
                    fx = _make_fake_render_fixture(Path(sub))
                    case = self._case(fx, "a", compare_examples.DAMAGE_ID, 200.0, 150.0)
                    out = fx["root"] / "lot"
                    proc = _run_fake_render(fx, case, "movie" if scenario == "compare_dir" else "stills", out)
                    self.assertEqual(proc.returncode, 0, proc)
                    if scenario == "compare_dir":
                        (out / "compare.mp4").unlink()
                        (out / "compare.mp4").mkdir()
                        (out / "compare.mp4" / "sentinel").write_text("TIERS\n", encoding="utf-8")
                    else:
                        shutil.rmtree(out / "stills")
                        (out / "stills").write_text("TIERS\n", encoding="utf-8")
                    before = _snapshot_tree(out)
                    proc = _run_fake_render(fx, case, "stills" if scenario == "compare_dir" else "movie", out)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertEqual(_snapshot_tree(out), before)
                    cache_tmp = fx["root"] / "ui/bloodshot/.cache/tmp"
                    self.assertEqual(list(cache_tmp.glob("catory-render.*")), [])

    def test_atomic_publish_preserves_external_hardlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _make_fake_render_fixture(Path(tmp))
            case_a = self._case(fx, "a", compare_examples.DAMAGE_ID, 200.0, 150.0)
            case_b = self._case(fx, "b", compare_examples.ELASTIC_ID, 200.0, 100.0)
            out = fx["root"] / "lot"
            proc = _run_fake_render(fx, case_a, "movie", out)
            self.assertEqual(proc.returncode, 0, proc)
            old_plan = (out / "plan.txt").read_bytes()
            old_movie = (out / "compare.mp4").read_bytes()
            external_plan = fx["root"] / "external-plan.txt"
            external_movie = fx["root"] / "external-movie.mp4"
            os.link(out / "plan.txt", external_plan)
            os.link(out / "compare.mp4", external_movie)
            proc = _run_fake_render(fx, case_b, "movie", out)
            self.assertEqual(proc.returncode, 0, proc)
            self.assertEqual(external_plan.read_bytes(), old_plan)
            self.assertEqual(external_movie.read_bytes(), old_movie)
            self.assertNotEqual((out / "plan.txt").read_bytes(), old_plan)
            self.assertNotEqual((out / "compare.mp4").read_bytes(), old_movie)
            self.assertEqual(list(out.glob(".catory-publish.*")), [])
            self.assertEqual(list(out.glob(".checksums.*")), [])
            self.assertEqual(
                subprocess.run(["sha256sum", "-c", "checksums.sha256"],
                               cwd=out, capture_output=True, text=True,
                               check=False).returncode, 0)

    def test_concurrent_renders_serialized_and_coherent(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _make_fake_render_fixture(Path(tmp))
            case_a = self._case(fx, "a", compare_examples.DAMAGE_ID, 200.0, 150.0)
            case_b = self._case(fx, "b", compare_examples.ELASTIC_ID, 200.0, 100.0)
            out = fx["root"] / "shared-lot"
            (fx["fake"] / "sleep").write_text("0.15", encoding="utf-8")
            cmd_a = [str(fx["script"]), str(case_a), "movie", str(out)]
            cmd_b = [str(fx["script"]), str(case_b), "stills", str(out)]
            p1 = subprocess.Popen(cmd_a, cwd=fx["root"], env=fx["env"],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True)
            p2 = subprocess.Popen(cmd_b, cwd=fx["root"], env=fx["env"],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True)
            out1, err1 = p1.communicate(timeout=120)
            out2, err2 = p2.communicate(timeout=120)
            self.assertEqual(p1.returncode, 0, (out1, err1))
            self.assertEqual(p2.returncode, 0, (out2, err2))
            events = (fx["fake"] / "events.log").read_text(encoding="utf-8")
            self.assertNotIn("OVERLAP", events)
            self.assertFalse((fx["fake"] / "inuse").exists())
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            media_hash = _fake_media_hash(out)
            if manifest["example_id"] == "at2-strip":
                self.assertTrue((out / "compare.mp4").is_file())
                self.assertIn(f"MOVIE {media_hash}", (out / "compare.mp4").read_text())
                self.assertFalse((out / "stills/f30.png").exists())
                self.assertIn("compare.mp4", (out / "checksums.sha256").read_text())
            else:
                self.assertEqual(manifest["example_id"], "elastic-strip")
                self.assertFalse((out / "compare.mp4").exists())
                self.assertEqual(
                    (out / "stills/f30.png").read_text(),
                    f"STILL {media_hash} f30\n")
                self.assertNotIn("compare.mp4", (out / "checksums.sha256").read_text())
            checksum = subprocess.run(
                ["sha256sum", "-c", "checksums.sha256"], cwd=out,
                capture_output=True, text=True, check=False)
            self.assertEqual(checksum.returncode, 0, checksum)
            cache_tmp = fx["root"] / "ui/bloodshot/.cache/tmp"
            self.assertEqual(list(cache_tmp.glob("catory-render.*")), [])


if __name__ == "__main__":
    unittest.main()
