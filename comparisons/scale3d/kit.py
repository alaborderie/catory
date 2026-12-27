#!/usr/bin/env python3
"""Catory against Cast3M on the T4 traction cube, on a native machine. See README.md.

    python3 -I comparisons/scale3d/kit.py --cast3m /path/to/castem --validate
    python3 -I comparisons/scale3d/kit.py --cast3m /path/to/castem --confirm-native arm64

`--validate` checks physics on small meshes and keeps no time. A measurement needs
`--confirm-native`, and the same checks pass first.

Exit status: 0 everything verified, 1 a run or a check failed, 2 bad usage,
3 a dependency or a condition is missing (nothing is measured).
"""

import argparse
import datetime
import importlib.util
import json
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import cast3m  # noqa: E402
from cast3m import tension  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Dependency detection, architecture and report cleaning; source identity.
portable = _load("catory_portability", ROOT / "portability" / "run.py")
ladder = _load("catory_scale3d_bench", ROOT / "solid" / "validation" / "scale3d" / "bench.py")

SCHEMA = "catory-cast3m-scale3d-1"
CELLS = 69
VALIDATION_CELLS = (2, 6)
THREADS = (1, 8)
MODEL_SHA256 = {69: "9864f10887b8a3179af4263bcd3fa784e935461654131dbe299f3f8f74302c7b"}
GIB = 1024 ** 3

# A fresh small interpreter spawns the solver, so its memory peak does not start from ours.
LAUNCHER = """
import json, os, sys, time
out, err = sys.argv[1], sys.argv[2]
argv = sys.argv[3:]
write = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
actions = [(os.POSIX_SPAWN_OPEN, 0, os.devnull, os.O_RDONLY, 0),
           (os.POSIX_SPAWN_OPEN, 1, out, write, 0o600), (os.POSIX_SPAWN_OPEN, 2, err, write, 0o600)]
start = time.perf_counter()
pid = os.posix_spawn(argv[0], argv, os.environ, file_actions=actions)
_, status, usage = os.wait4(pid, 0)
wall = time.perf_counter() - start
print(json.dumps([os.waitstatus_to_exitcode(status), wall, usage.ru_maxrss, usage.ru_utime, usage.ru_stime]))
"""
P_TRANSLATED = 0x20000  # macOS process flag of a program run by Rosetta 2


class Failed(Exception):
    pass


class GroupSampler(threading.Thread):
    """Largest summed resident memory of a process group, read from `ps`.

    `wait4` alone misses the memory of a program started by a launcher script on macOS.
    """

    def __init__(self, group, system):
        super().__init__(daemon=True)
        self.group, self.system = group, system
        self.peak, self.translated, self.stop = 0, False, threading.Event()

    def run(self):
        columns = "pid=,pgid=,rss=" + (",flags=" if self.system == "Darwin" else "")
        while not self.stop.is_set():
            try:
                text = subprocess.run(["ps", "-A", "-o", columns], capture_output=True, text=True).stdout
            except OSError:
                return
            total = 0
            for line in text.splitlines():
                f = line.split()
                if len(f) >= 3 and f[1] == str(self.group) and f[0] != str(self.group):
                    total += int(f[2]) * 1024
                    if len(f) == 4 and int(f[3], 16) & P_TRANSLATED:
                        self.translated = True
            self.peak = max(self.peak, total)
            self.stop.wait(0.5)


def measure(argv, folder, out, env, timeout):
    """One process in `folder`: exit status, wall and CPU time, peak memory."""
    system = platform.system()
    helper = subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", LAUNCHER, str(out), str(folder / "stderr.txt"), *argv],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=folder, env=env, start_new_session=True)
    sampler = GroupSampler(helper.pid, system)
    sampler.start()
    try:
        stdout, stderr = helper.communicate(timeout=timeout)
    except BaseException as error:
        os.killpg(helper.pid, signal.SIGKILL)
        helper.communicate()
        if isinstance(error, subprocess.TimeoutExpired):
            raise Failed(f"timeout after {timeout:.0f} s") from None
        raise
    finally:
        sampler.stop.set()
        sampler.join()
    if helper.returncode != 0:
        lines = stderr.strip().splitlines()
        raise Failed("the program could not be started: " + (lines[-1] if lines else "no message"))
    code, wall, maxrss, user, kernel = json.loads(stdout)
    waited = portable.bar_bench.rss_bytes(maxrss, system)
    return code, {"wall_s": wall, "cpu_s": user + kernel, "peak_rss_bytes": max(waited, sampler.peak),
                  "rss_wait4_bytes": waited, "rss_group_sampled_bytes": sampler.peak,
                  "translated_process_seen": sampler.translated}


def swap_used(system):
    """Bytes of swap in use, or None."""
    try:
        if system == "Darwin":
            text = portable.command_output("sysctl", "-n", "vm.swapusage")
            value = text.split("used =")[1].split()[0]
            return int(float(value[:-1]) * 1024 ** {"K": 1, "M": 2, "G": 3}[value[-1]])
        return ladder.meminfo("SwapTotal") - ladder.meminfo("SwapFree")
    except (AttributeError, IndexError, KeyError, ValueError, OSError):
        return None


# --- solver runs --------------------------------------------------------------------

def run_catory(binary, model, folder, threads, timeout):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CATORY_") and k != "BLOOD_THREADS"}
    env.update(CATORY_THREADS=str(threads), CATORY_TIMING="1")
    output = folder / "output.txt"
    code, sample = measure([str(binary), str(model)], folder, output, env, timeout)
    errors = (folder / "stderr.txt").read_text(errors="replace").strip()
    if code != 0:
        raise Failed(f"Catory exit status {code}: {errors[-300:]}")
    timing = dict(f.split("=", 1) for f in errors.split()[1:] if "=" in f)
    try:
        phases = {name: int(timing[name + "_ns"]) / 1e9 for name in ("parse", "assembly", "supports", "solve")}
        total = int(timing["total_ns"]) / 1e9
        sample["tasks_used"] = int(timing["tasks"])
    except (KeyError, ValueError):
        raise Failed("Catory printed no timing line") from None
    phases["post_and_write"] = total - sum(phases.values())
    sample["phases_s"] = phases
    return sample, output


def run_cast3m(launcher, case, folder, timeout):
    """Cast3M on `case.dgibi` of `folder`; returns the sample, console and result paths."""
    result, console = folder / "res.vtu", folder / "console.txt"
    result.unlink(missing_ok=True)  # an old result must not pass for this run
    code, sample = measure([str(launcher), "case.dgibi"], folder, console, dict(os.environ), timeout)
    info = cast3m.read_log(console, code, case)
    if not result.is_file():
        raise Failed("Cast3M ended without writing res.vtu")
    sample["phases_s"] = info.pop("phases_s")
    sample.update(info)
    return sample, result


def file_sha256(path):
    return ladder.sha256(path)


class Comparison:
    """One mesh: its model, the verified outputs, and the runs made on it."""

    def __init__(self, cells, binary, launcher, solvers, folder, timeout):
        self.folder, self.binary, self.launcher, self.timeout = folder, binary, launcher, timeout
        folder.mkdir(parents=True)
        self.model = folder / "model.txt"
        tension.generate(cells, self.model)
        self.sha = file_sha256(self.model)
        if self.sha != MODEL_SHA256.get(cells, self.sha):
            raise Failed(f"the model of n={cells} is not the published one: {self.sha}")
        self.case = cast3m.Case(self.model)
        self.info = {"cells_per_side": cells, "nodes": self.case.nodes, "elements": self.case.elements,
                     "free_dofs": self.case.free, "model_sha256": self.sha, "cast3m_inputs_sha256": {}}
        self.configs = [("catory", t) for t in THREADS] + [("cast3m", s) for s in solvers]
        for solver in solvers:
            (folder / solver).mkdir()
            cast3m.write_input(self.case, solver, folder / solver)
            self.info["cast3m_inputs_sha256"][solver] = {
                name: file_sha256(folder / solver / name) for name in ("mesh.inp", "case.dgibi")}
        self.reference = folder / "reference.txt"  # first verified Catory output
        self.checked = {}  # output sha256 -> (figures, gaps)

    def one(self, config):
        """Runs one configuration once and verifies what it wrote."""
        kind, choice = config
        if kind == "catory":
            sample, output = run_catory(self.binary, self.model, self.folder, choice, self.timeout)
            check = lambda: tension.verify(self.model, output)
        else:
            where = self.folder / choice
            sample, result = run_cast3m(self.launcher, self.case, where, self.timeout)
            output = where / "output.txt"
            resultants = cast3m.convert(self.case, result, output)
            result.unlink()
            check = lambda: cast3m.verify(self.case, output, resultants)
        digest = file_sha256(output)
        if digest not in self.checked:  # identical bytes need no second check
            figures = check()
            if kind == "catory" and not self.reference.exists():
                shutil.copyfile(output, self.reference)
            if not self.reference.exists():
                raise Failed("no verified Catory output to compare with")
            self.checked[digest] = figures, cast3m.equivalence(self.case, self.reference, output)
        figures, gaps = self.checked[digest]
        sample.update(output_sha256=digest, output_bytes=output.stat().st_size,
                      checks=figures, gap_to_catory=gaps)
        output.unlink()
        return sample


def label(config):
    kind, choice = config
    return f"catory-{choice}-thread" if kind == "catory" else f"cast3m-{choice}"


FAILURES = (Failed, cast3m.CastError, tension.Rejected, OSError, ValueError, IndexError)


def validate(binary, launcher, solvers, work, timeout):
    """Physics on small meshes, no time kept."""
    records = []
    for cells in VALIDATION_CELLS:
        comparison = Comparison(cells, binary, launcher, solvers, work / f"validation-{cells}", timeout)
        record = {**comparison.info, "results": {}}
        for config in comparison.configs:
            try:
                sample = comparison.one(config)
                record["results"][label(config)] = {
                    "status": "verified", "checks": sample["checks"], "gap_to_catory": sample["gap_to_catory"],
                    **{k: sample[k] for k in ("version", "cpus_reported", "esope_MB_reported") if k in sample}}
            except FAILURES as error:
                record["results"][label(config)] = {"status": "failed", "reason": str(error)}
            print(f"validation n={cells} {label(config)}: {record['results'][label(config)]['status']}", flush=True)
        records.append(record)
        shutil.rmtree(comparison.folder)
    return records


def summary(runs):
    def spread(values):
        middle = statistics.median(values)
        return {"median": middle, "min": min(values), "max": max(values),
                "range_over_median": (max(values) - min(values)) / middle if middle else None}

    result = {key: spread([r[key] for r in runs]) for key in ("wall_s", "cpu_s", "peak_rss_bytes")}
    result["phases_s"] = {name: spread([r["phases_s"][name] for r in runs]) for name in runs[0]["phases_s"]}
    return result


def measurements(comparison, repeats, report, save):
    """`repeats` rounds, the order of the configurations reversed on every other one."""
    results = {label(c): {"status": "not run", "runs": []} for c in comparison.configs}
    report["measurement"] = {**comparison.info, "repeats": repeats, "results": results}
    system = platform.system()
    for turn in range(repeats):
        for config in comparison.configs[::-1 if turn % 2 else 1]:
            entry = results[label(config)]
            if entry["status"] == "failed":
                continue
            print(f"round {turn + 1}/{repeats} {label(config)} ...", flush=True)
            before = {"round": turn + 1, "load_before": list(os.getloadavg()), "swap_used_before": swap_used(system)}
            try:
                sample = comparison.one(config)
            except FAILURES as error:
                entry.clear()
                entry.update(status="failed", reason=str(error), runs=[])
                print(f"  FAILED: {error}", flush=True)
            else:
                entry["runs"].append({**before, "swap_used_after": swap_used(system), **sample})
                entry["status"] = "incomplete"
                if len(entry["runs"]) == repeats:
                    entry.update(status="verified", summary=summary(entry["runs"]))
                print(f"  verified, {sample['wall_s']:.1f} s", flush=True)
            save()


# --- environment and report ---------------------------------------------------------

def preflight(args, system):
    """(tools, launcher, host, hardware, problems): every missing condition at once."""
    tools, problems = portable.find_tools(system, os.environ)
    if tools.get("blood"):
        # Blood runs from solid/src, while BLOOD is relative to the caller.
        tools["blood"] = os.path.abspath(tools["blood"])
    problems = [p for p in problems if "make" not in p]  # this kit calls blood directly
    if system not in ("Linux", "Darwin"):
        return tools, None, {}, {}, problems
    if not shutil.which("ps"):
        problems.append("ps not found on PATH")
    launcher = Path(args.cast3m).expanduser().resolve()
    if not launcher.is_file() or not os.access(launcher, os.X_OK):
        problems.append("--cast3m must name an executable file that takes a .dgibi file")
    host = portable.host_architecture(system, platform.machine())
    hardware = portable.hardware(system)
    need = 2 * GIB if args.validate else 12 * GIB
    work = Path(args.work or tempfile.gettempdir())
    if not work.is_dir():
        problems.append("--work must be an existing directory")
    elif shutil.disk_usage(work).free < need:
        problems.append(f"less than {need // GIB} GiB of free disk for temporary files (see --work)")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        problems.append(f"--out {args.out.name} exists and is not empty: results are not overwritten")
    if not args.validate:
        wanted = {"aarch64": "arm64"}.get(args.confirm_native, args.confirm_native)
        if wanted != host["hardware"]:
            problems.append(f"--confirm-native {args.confirm_native} but this machine is {host['hardware']}")
        if host.get("python_translated"):
            problems.append("this Python runs under Rosetta 2: use a native arm64 Python")
        if str(hardware.get("virtual_machine")) not in ("None", "none", "0"):
            problems.append("a virtual machine was detected: measurements need the real machine")
        if launcher.name == "emulated_castem.py":
            problems.append("emulated_castem.py is for --validate only")
    return tools, launcher, host, hardware, problems


def build(tools, work, host):
    binary = work / "solid"
    done = subprocess.run([tools["blood"], "build", "solid.main", "--opt", "2", "-o", str(binary)],
                          cwd=ROOT / "solid" / "src", capture_output=True, text=True, errors="replace")
    if done.returncode != 0 or not binary.is_file():
        raise Failed(f"Catory build failed: {(done.stderr or done.stdout).strip()[-800:]}")
    architectures = portable.binary_architectures(binary)
    mode = portable.execution_mode(architectures, host)
    if mode != "native":
        raise Failed(f"the Catory binary is {architectures}, not native to this machine")
    return binary, {"architectures": architectures, "execution": mode, "sha256": file_sha256(binary)}


def clean_report(report):
    """Drop entire path-bearing strings, including paths with spaces or newlines."""
    def redact(value):
        if isinstance(value, dict):
            return {key: redact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [redact(item) for item in value]
        if isinstance(value, str) and ("/" in value or "\\" in value):
            return "<local details removed>"
        return value

    return portable.scrub(redact(report))


def markdown(report):
    """The report a person reads. Built from the cleaned JSON only."""
    system = report["system"]
    lines = ["# Catory et Cast3M sur le cube T4 en traction", "",
             f"- Statut : **{report['status']}**",
             f"- Date : {report['date']}",
             f"- Système : {system['os']} {system['release']}, {system['hardware']}",
             f"- Processeur : {report['hardware'].get('cpu')}, {report['hardware'].get('logical_cpus')} fils matériels",
             f"- Mémoire : {int(report['hardware'].get('memory_bytes') or 0) / GIB:.0f} GiB",
             f"- Blood : {report['versions'].get('blood')}"]
    for problem in report.get("problems", []):
        lines.append(f"- Échec : {problem}")
    lines += ["", "## Validation physique sur petits maillages", "",
              "| n | configuration | statut | résidu libre | écart à Catory (u) | détail |",
              "|---:|---|---|---:|---:|---|"]
    for record in report.get("validation", []):
        for name, r in record["results"].items():
            ok = r["status"] == "verified"
            lines.append(f"| {record['cells_per_side']} | {name} | {r['status']} | "
                         f"{format(r['checks']['free_residual'], '.1e') if ok else '-'} | "
                         f"{format(r['gap_to_catory']['displacement'], '.1e') if ok else '-'} | "
                         f"{r.get('reason') or r.get('version') or ''} |")
    measured = report.get("measurement")
    if not measured:
        lines += ["", "Aucune mesure de temps dans ce rapport.", ""]
        return "\n".join(lines)
    lines += ["", f"## Mesures : n = {measured['cells_per_side']}, {measured['free_dofs']:,} DDL libres, "
                  f"{measured['elements']:,} T4".replace(",", " "), "",
              f"Modèle SHA-256 `{measured['model_sha256']}`. {measured['repeats']} tours, ordre alterné.", "",
              "| configuration | statut | essais | total médian s | min - max s | CPU médian s | pic RSS médian GiB |"
              " résidu libre | écart u à Catory |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, entry in measured["results"].items():
        if "summary" not in entry:
            lines.append(f"| {name} | {entry['status']} : {entry.get('reason', '')} | {len(entry['runs'])} | - | - | - | - | - | - |")
            continue
        s, last = entry["summary"], entry["runs"][-1]
        status = entry["status"] + (f" : {entry['reason']}" if "reason" in entry else "")
        lines.append(f"| {name} | {status} | {len(entry['runs'])} | {s['wall_s']['median']:.1f} | "
                     f"{s['wall_s']['min']:.1f} - {s['wall_s']['max']:.1f} | {s['cpu_s']['median']:.1f} | "
                     f"{s['peak_rss_bytes']['median'] / GIB:.2f} | {last['checks']['free_residual']:.1e} | "
                     f"{last['gap_to_catory']['displacement']:.1e} |")
    lines += ["", "## Phases, médianes en secondes", "",
              "Chaque solveur découpe à sa façon : seules les durées totales se comparent.", ""]
    for name, entry in measured["results"].items():
        if "summary" in entry:
            phases = ", ".join(f"{k} {v['median']:.1f}" for k, v in entry["summary"]["phases_s"].items())
            lines.append(f"- {name} : {phases}")
    lines += ["", "Total : processus entier, lecture de l'entrée et écriture des résultats comprises. "
                  "La génération, la conversion et la vérification sont exclues.",
              "Cast3M : son parallélisme n'est ni réglé ni mesuré par ce kit.", ""]
    return "\n".join(lines)


def status_of(report):
    records = [r for record in report.get("validation", []) for r in record["results"].values()]
    measured = report.get("measurement", {}).get("results", {})
    entries = records + list(measured.values())
    if report["problems"] or not records or any(e["status"] != "verified" for e in entries):
        return "échec"
    if any(run["translated_process_seen"] for e in measured.values() for run in e["runs"]):
        return "invalide : un processus traduit par Rosetta 2 a été vu"
    return "vérifié"


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cast3m", required=True, help="Cast3M launcher, run as `LAUNCHER case.dgibi`")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", action="store_true", help="physics on small meshes, no time")
    mode.add_argument("--confirm-native", choices=("arm64", "aarch64", "x86_64"),
                      help="you state that Blood, Python and Cast3M all run natively on this architecture")
    parser.add_argument("--cast3m-solver", choices=tuple(cast3m.SOLVERS), action="append",
                        help="RESO option; default iterative; repeat to run both")
    parser.add_argument("--cells", type=int, default=CELLS, help="cells per side of the measured cube")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=4 * 3600, help="seconds per solver run")
    parser.add_argument("--work", help="directory for temporary files (about 3 GiB at n=69)")
    parser.add_argument("--out", type=Path, default=Path("resultats-catory-cast3m"))
    args = parser.parse_args(argv)
    if args.cells < 2 or args.repeats < 1 or not args.timeout > 0:
        parser.error("--cells needs 2 or more, --repeats and --timeout a positive value")
    return args


def main(argv=None):
    args = arguments(argv)
    system = platform.system()
    tools, launcher, host, hardware, problems = preflight(args, system)
    if problems:
        for problem in problems:
            print(f"missing: {problem}", file=sys.stderr)
        print("Nothing was built or measured.", file=sys.stderr)
        return 3
    solvers = list(dict.fromkeys(args.cast3m_solver or ["iterative"]))
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": SCHEMA, "status": "en cours", "problems": [],
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
        "system": {"os": system, "release": platform.mac_ver()[0] if system == "Darwin" else platform.release(),
                   **host},
        "hardware": hardware,
        "confirmed_native": args.confirm_native,
        "versions": {
            "blood": portable.command_output(tools["blood"], "--version"),
            "clang": (portable.command_output(tools["clang"], "--version") or "").split("\n")[0],
            "python": platform.python_version(),
            "catory_source": ladder.source_state(ROOT),
            "kit_sha256": {n: file_sha256(HERE / n) for n in ("kit.py", "cast3m.py")},
        },
        "cast3m_options": {"reso": [cast3m.SOLVERS[s] for s in solvers], "precision": "default",
                           "element": "TET4", "threads": "not controlled"},
        "catory_options": {"solver": "conjugate gradient, Jacobi", "build": "--opt 2", "threads": list(THREADS)},
    }

    def save():
        clean = clean_report(report)
        (args.out / "rapport.json").write_text(json.dumps(clean, indent=1, allow_nan=False) + "\n")
        (args.out / "rapport.md").write_text(markdown(clean), encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="catory-cast3m-", dir=args.work) as folder:
        work = Path(folder).resolve()
        try:
            binary, report["catory_binary"] = build(tools, work, host)
            report["validation"] = validate(binary, launcher, solvers, work, args.timeout)
            if any(r["status"] != "verified" for record in report["validation"] for r in record["results"].values()):
                raise Failed("the small meshes are not verified: nothing is measured")
            if not args.validate:
                comparison = Comparison(args.cells, binary, launcher, solvers, work / "measurement", args.timeout)
                measurements(comparison, args.repeats, report, save)
        except FAILURES as error:
            report["problems"].append(str(error))
        except KeyboardInterrupt:
            report["problems"].append("interrupted")
        report["status"] = status_of(report)
        save()
    print(f"result: {report['status']}")
    print(f"to send back: {args.out / 'rapport.md'} and {args.out / 'rapport.json'}")
    return 0 if report["status"] == "vérifié" else 1


if __name__ == "__main__":
    sys.exit(main())
