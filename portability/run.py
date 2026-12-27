#!/usr/bin/env python3
"""Portable check of the Catory solvers on Linux and macOS (Python 3.9+, stdlib only).

Builds the four Blood programs, runs one analytical case on each, verifies every
run and writes a report without paths or host names. See README.md.

Exit status: 0 every case verified, 1 a build, run or verification failed,
2 bad usage, 3 a dependency is missing or the system is unsupported.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "catory-portability-1"
# Bound on every normalised error. All cases are linear fields, exact for these
# elements, so what remains is the solver tolerance and rounding.
TOLERANCE = 1e-6
PROGRAMS = {
    "bar": {"make": ["bar"], "binary": "build/bar"},
    "plane": {"make": ["-C", "plane", "plane"], "binary": "plane/build/plane"},
    "solid": {"make": ["-C", "solid", "solid"], "binary": "solid/build/solid"},
    "thermal": {"make": ["-C", "thermal", "thermal"], "binary": "thermal/build/thermal"},
}
SOURCES = ("Makefile", "workspace.blood", "src", "fem", "plane/Makefile", "plane/src",
           "solid/Makefile", "solid/src", "thermal/Makefile", "thermal/src")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Process measurement (posix_spawn + wait4, RSS units) and the bar verifier.
bar_bench = _load("catory_bar_bench", ROOT / "benchmarks" / "bench.py")
sys.path.insert(0, str(ROOT / "python"))
from catory import mesh  # noqa: E402  (mesh generators only, no solver code)


class CheckFailed(Exception):
    pass


# --- cases --------------------------------------------------------------------

def _require(name, value, bound=TOLERANCE):
    if not value <= bound:
        raise CheckFailed(f"{name} = {value:.3e} exceeds {bound:.0e}")
    return value


def _records(output, points, cells, node_values, element_values):
    """Strict parse of `node id coords values` and `element id values` lines.

    `#` lines are diagnostics and are accepted in any number.
    """
    nodes, elements = [], []
    dim = len(points[0])
    for line in output.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        kind = fields[0]
        table, width = {"node": (nodes, dim + node_values),
                        "element": (elements, element_values)}.get(kind, (None, 0))
        try:
            if table is None or len(fields) != width + 2 or int(fields[1]) != len(table) + 1:
                raise ValueError
            values = [float(v) for v in fields[2:]]
        except ValueError:
            raise CheckFailed(f"unexpected output line: {line[:120]!r}") from None
        if not all(map(math.isfinite, values)):
            raise CheckFailed(f"non finite value: {line[:120]!r}")
        table.append(values)
    if len(nodes) != len(points) or len(elements) != len(cells):
        raise CheckFailed(f"expected {len(points)} nodes and {len(cells)} elements, "
                          f"got {len(nodes)} and {len(elements)}")
    size = max(abs(x) for point in points for x in point)
    _require("coordinate error", max(abs(values[a] - point[a]) / size
                                     for values, point in zip(nodes, points)
                                     for a in range(dim)))
    return [values[dim:] for values in nodes], elements


def _mesh_lines(grid):
    for i, point in enumerate(grid.points, 1):
        yield f"node {i} " + " ".join(map(repr, point))
    for i, cell in enumerate(grid.cells, 1):
        yield f"element {i} " + " ".join(str(n + 1) for n in cell)


def _nodal_shares(grid, group, total_per_measure):
    """{node: load} of a uniform density on a boundary group."""
    loads = {}
    for facet in grid.group(group):
        share = total_per_measure * grid.measure(facet) / len(facet)
        for node in facet:
            loads[node] = loads.get(node, 0.0) + share
    return loads


def tension_case(dim, divisions):
    """Uniaxial tension on symmetry supports: u_a = strain_a x_a, stress (s, 0, ...)."""
    young, poisson, stress, thickness = 210e9, 0.3, 100e6, 0.01
    lengths = (2.0, 1.0, 1.0)[:dim]
    grid = (mesh.rectangle if dim == 2 else mesh.box)(*lengths, *divisions)
    area = thickness if dim == 2 else 1.0  # of one unit of boundary measure
    loads = _nodal_shares(grid, "xmax", stress * area)
    total = stress * area * math.prod(lengths[1:])
    head = [f"thickness {thickness!r}"] if dim == 2 else []
    head.append(f"material {young!r} {poisson!r}")
    fixes = [f"fix {node + 1} {axis} 0.0" for a, axis in enumerate("xyz"[:dim])
             for node in grid.nodes(f"{axis}min")]
    forces = [f"force {node + 1} x {value!r}" for node, value in loads.items()]
    model = "\n".join(head + list(_mesh_lines(grid)) + fixes + forces) + "\n"
    strains = [stress / young] + [-poisson * stress / young] * (dim - 1)

    def check(output):
        stresses = 4 if dim == 2 else 7
        nodes, elements = _records(output, grid.points, grid.cells, 2 * dim, stresses)
        scale = stress / young * lengths[0]
        u = max(abs(values[a] - strains[a] * point[a]) / scale
                for values, point in zip(nodes, grid.points) for a in range(dim))
        # Stress: xx = von Mises = s, every other component zero.
        s = max(abs(value - (stress if i in (0, stresses - 1) else 0.0)) / stress
                for values in elements for i, value in enumerate(values))
        # K u - f: zero on a free dof; on xmin the x reactions balance the load.
        held = set(grid.nodes("xmin"))
        reaction = math.fsum(nodes[n][dim] for n in held)
        expected = _nodal_shares(grid, "xmin", -stress * area)
        support = max(abs(nodes[n][dim + a] - (expected[n] if a == 0 else 0.0)) / total
                      for a, axis in enumerate("xyz"[:dim]) for n in grid.nodes(axis + "min"))
        free = max((abs(values[dim + a]) / total
                    for node, values in enumerate(nodes) for a in range(dim)
                    if grid.points[node][a] != 0.0), default=0.0)
        return {"max_displacement_error": _require("displacement error", u),
                "max_stress_error": _require("stress error", s),
                "max_free_residual": _require("free residual", free),
                "max_support_error": _require("support reaction error", support),
                "reaction_error": _require("reaction error", abs(reaction + total) / total)}

    info = {"analytic": "uniaxial tension, linear displacement", "divisions": list(divisions),
            "nodes": len(grid.points), "elements": len(grid.cells), "dofs": dim * len(grid.points)}
    return model, check, info


def conduction_case(divisions):
    """3D bar, x = 0 held at T0, flux q entering at x = L: T = T0 + q x / k."""
    conductivity, flux, held_at, length = 15.0, 1000.0, 20.0, 1.0
    grid = mesh.box(length, 0.5, 0.5, *divisions)
    total = flux * 0.25
    lines = ["dimension 3", f"conductivity {conductivity!r}", *_mesh_lines(grid)]
    lines += [f"temperature {node + 1} {held_at!r}" for node in grid.nodes("xmin")]
    lines += ["flux " + " ".join(str(n + 1) for n in facet) + f" {flux!r}"
              for facet in grid.group("xmax")]
    model = "\n".join(lines) + "\n"

    def check(output):
        nodes, elements = _records(output, grid.points, grid.cells, 2, 3)
        rise = flux * length / conductivity
        t = max(abs(values[0] - (held_at + flux * point[0] / conductivity)) / rise
                for values, point in zip(nodes, grid.points))
        q = max(abs(value - (-flux if i == 0 else 0.0)) / flux
                for values in elements for i, value in enumerate(values))
        held = set(grid.nodes("xmin"))
        reaction = math.fsum(nodes[n][1] for n in held)
        expected = _nodal_shares(grid, "xmin", -flux)
        support = max(abs(nodes[n][1] - expected[n]) / total for n in held)
        free = max(abs(values[1]) / total for n, values in enumerate(nodes) if n not in held)
        return {"max_temperature_error": _require("temperature error", t),
                "max_flux_error": _require("flux error", q),
                "max_free_residual": _require("free residual", free),
                "max_support_error": _require("support heat error", support),
                "heat_balance_error": _require("heat balance", abs(reaction + total) / total)}

    info = {"analytic": "one-dimensional conduction, linear temperature",
            "divisions": list(divisions), "nodes": len(grid.points),
            "elements": len(grid.cells), "dofs": len(grid.points)}
    return model, check, info


def bar_case(elements):
    values = bar_bench.CASE
    args = [values["L_m"], values["A_m2"], values["E_Pa"], values["F_N"], str(elements)]

    def check(output):
        numbers = [float(values[k]) for k in ("L_m", "A_m2", "E_Pa", "F_N")]
        try:
            return bar_bench.verify(output.splitlines(), *numbers, elements)
        except bar_bench.BenchError as error:
            raise CheckFailed(str(error)) from None

    info = {"analytic": "u(x) = F x / (E A)", "elements": elements, "nodes": elements + 1,
            "dofs": elements + 1, **values}
    return args, check, info


def cases():
    """{program: (arguments or model text, verifier, description)}"""
    return {"bar": bar_case(1000000), "plane": tension_case(2, (128, 64)),
            "solid": tension_case(3, (32, 16, 16)), "thermal": conduction_case((48, 24, 24))}


# --- environment --------------------------------------------------------------

def command_output(*command):
    """stdout of a command, or None when it is absent or fails."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=30, cwd=ROOT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def find_tools(system, environ, which=shutil.which, run=command_output):
    """(tools, problems). Every missing dependency is listed, not just the first."""
    tools, problems = {}, []
    if system not in ("Linux", "Darwin"):
        return tools, [f"unsupported system {system!r}: Linux and macOS only"]
    if sys.version_info < (3, 9):
        problems.append("Python 3.9 or newer is required")
    clt = True
    if system == "Darwin" and run("xcode-select", "-p") is None:
        # Calling /usr/bin/clang or make without them only opens an install dialog.
        clt = False
        problems.append("Xcode Command Line Tools are missing: run 'xcode-select --install'")
    home = Path(environ.get("HOME", "~")).expanduser()
    if environ.get("BLOOD"):
        candidates = [environ["BLOOD"]]
    else:
        candidates = [str(home / ".local/bin/blood"), str(home / ".blood/bin/blood"), "blood"]
    tools["blood"] = next((found for found in map(which, candidates) if found), None)
    if not tools["blood"]:
        problems.append("blood compiler not found (set BLOOD=/path/to/blood): "
                        "https://github.com/anomalyco/blood")
    if clt:
        for name, wanted in (("make", "make"), ("clang", environ.get("BLOOD_CC") or "clang")):
            tools[name] = which(wanted)
            if not tools[name]:
                problems.append(f"{name} not found on PATH")
    return tools, problems


def binary_architectures(path):
    """Architectures named by an ELF or Mach-O header."""
    with open(path, "rb") as file:
        head = file.read(4096)
    elf = {62: "x86_64", 183: "arm64"}
    mach = {0x01000007: "x86_64", 0x0100000C: "arm64"}
    try:
        if head[:4] == b"\x7fELF":
            order = "<" if head[5] == 1 else ">"
            code = struct.unpack_from(order + "H", head, 18)[0]
            return [elf.get(code, f"elf-{code}")]
        if head[:4] == b"\xcf\xfa\xed\xfe":
            code = struct.unpack_from("<I", head, 4)[0]
            return [mach.get(code, f"macho-{code:#x}")]
        if head[:4] in (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
            count = struct.unpack_from(">I", head, 4)[0]
            step = 20 if head[3] == 0xBE else 32
            codes = [struct.unpack_from(">I", head, 8 + i * step)[0] for i in range(count)]
            return [mach.get(code, f"macho-{code:#x}") for code in codes]
    except (struct.error, IndexError):
        pass
    return ["unknown"]


def host_architecture(system, machine, run=command_output):
    """What the hardware is and whether this Python is translated.

    On macOS, Rosetta 2 reports machine x86_64, so the kernel is asked. On Linux
    no reliable test exists for an emulator under the whole userland.
    """
    machine = {"aarch64": "arm64", "amd64": "x86_64", "AMD64": "x86_64"}.get(machine, machine)
    if system != "Darwin":
        return {"reported_machine": machine, "hardware": machine,
                "python_translated": None,
                "note": "emulation of the whole userland is not detected on Linux"}
    translated = run("sysctl", "-n", "sysctl.proc_translated")
    arm = run("sysctl", "-n", "hw.optional.arm64")
    hardware = "arm64" if arm == "1" or translated == "1" else machine
    return {"reported_machine": machine, "hardware": hardware,
            "python_translated": translated == "1"}


def execution_mode(binary, host):
    """native, translated, or unknown, for one solver binary on this host."""
    if len(binary) != 1 or "unknown" in binary or not host["hardware"]:
        return "unknown"
    return "native" if host["hardware"] in binary else "translated"


def hardware(system, run=command_output):
    info = {"logical_cpus": os.cpu_count()}
    if system == "Darwin":
        for key, name in (("cpu", "machdep.cpu.brand_string"), ("model", "hw.model"),
                          ("physical_cpus", "hw.physicalcpu"),
                          ("performance_cores", "hw.perflevel0.physicalcpu"),
                          ("efficiency_cores", "hw.perflevel1.physicalcpu"),
                          ("memory_bytes", "hw.memsize"),
                          ("virtual_machine", "kern.hv_vmm_present")):
            info[key] = run("sysctl", "-n", name)
    else:
        try:
            text = Path("/proc/cpuinfo").read_text(errors="replace")
        except OSError:
            text = ""
        found = re.search(r"^model name\s*:\s*(.+)$", text, re.M)
        info["cpu"] = found.group(1) if found else None
        info["memory_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        info["virtual_machine"] = run("systemd-detect-virt")
        if info["virtual_machine"] is None and shutil.which("systemd-detect-virt"):
            info["virtual_machine"] = "none"  # it exits 1 on bare metal
        if hasattr(os, "sched_getaffinity"):
            info["usable_cpus"] = len(os.sched_getaffinity(0))
    return info


def solver_environment(environ):
    """Only numeric settings are safe to include in a portable report."""
    numeric = ("CATORY_THREADS", "CATORY_PARALLEL_MIN", "BLOOD_THREADS")
    return {key: value if key in numeric and re.fullmatch(r"[0-9]{1,10}", value) else "<set>"
            for key in (*numeric, "CATORY_TIMING", "BLOOD_CC")
            if (value := environ.get(key)) is not None}


def digest(paths):
    """SHA-256 over relative paths, lengths and contents of the files under `paths`."""
    total = hashlib.sha256()
    for name in paths:
        base = ROOT / name
        files = (sorted(p for p in base.rglob("*.blood") if p.is_file())
                 if base.is_dir() else [base])
        for file in files:
            data = file.read_bytes()
            total.update(f"{file.relative_to(ROOT).as_posix()}\0{len(data)}\0".encode())
            total.update(data)
    return total.hexdigest()


def provenance(tools):
    dirty = command_output("git", "status", "--porcelain", "--", *SOURCES)
    clang = command_output(tools["clang"], "--version")
    return {
        "git_commit": command_output("git", "rev-parse", "HEAD"),
        "git_sources_modified": None if dirty is None else bool(dirty),
        "sources_sha256": digest(SOURCES),
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "blood": command_output(tools["blood"], "--version"),
        "clang": clang.splitlines()[0] if clang else None,
        "python": platform.python_version(),
    }


# --- run ----------------------------------------------------------------------

def scrub(value):
    """Removes local directories from every string of the report."""
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    if isinstance(value, list):
        return [scrub(item) for item in value]
    if not isinstance(value, str):
        return value
    for folder, name in ((str(ROOT), "."), (tempfile.gettempdir(), "<tmp>"),
                         (os.path.expanduser("~"), "~")):
        if len(folder) > 1:
            value = value.replace(folder, name)
    value = re.sub(r"/(?:home|Users|private|var/folders)/[^\s'\",:\]]+", "<path>", value)
    host = socket.gethostname().split(".")[0]
    if host:
        value = re.sub(rf"(?<![\w-]){re.escape(host)}(?![\w-])", "<host>", value)
    return value


def build(tools, program):
    command = [tools["make"], *PROGRAMS[program]["make"], f"BLOOD={tools['blood']}"]
    binary = ROOT / PROGRAMS[program]["binary"]
    binary.unlink(missing_ok=True)  # an old binary must not pass for this build
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                          errors="replace", timeout=900)
    if done.returncode != 0 or not binary.is_file():
        raise CheckFailed(f"build failed (status {done.returncode}): "
                          f"{(done.stderr or done.stdout).strip()[-1500:]}")


def spread(runs, key):
    values = [run[key] for run in runs]
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def run_case(program, binary, case, repeat, timeout, folder, floor):
    """One discarded warm-up then `repeat` measured runs, every one verified."""
    given, check, info = case
    if isinstance(given, str):
        model = folder / f"{program}.txt"
        model.write_text(given, encoding="utf-8")
        argv = [str(binary), str(model)]
    else:
        argv = [str(binary), *given]
    out = folder / f"{program}.out"
    runs, hashes, solver_lines, errors = [], set(), [], {}
    for index in range(repeat + 1):
        out.unlink(missing_ok=True)
        try:
            measured = bar_bench.measure(argv, out, timeout)
        except bar_bench.BenchError as error:
            raise CheckFailed(str(error)) from None
        except subprocess.TimeoutExpired:
            raise CheckFailed(f"timeout after {timeout} s") from None
        data = out.read_bytes()
        text = data.decode("utf-8", errors="replace")
        for name, value in check(text).items():
            errors[name] = value if name == "reaction_N" else max(value, errors.get(name, 0.0))
        if index:
            runs.append(measured)
            hashes.add(hashlib.sha256(data).hexdigest())
            solver_lines = [line for line in text.splitlines() if line.startswith("# solver")]
    rss = spread(runs, "rss_bytes")
    return {
        "status": "verified", **info, "solver": solver_lines, "errors": errors,
        "command": " ".join([PROGRAMS[program]["binary"],
                             *([f"{program}.txt"] if isinstance(given, str) else given)]),
        "wall_s": spread(runs, "wall_s"), "user_s": spread(runs, "user_s"),
        "sys_s": spread(runs, "sys_s"), "rss_bytes": rss,
        # A child cannot be told apart from its launcher below the floor.
        "rss_is_upper_bound": rss["median"] <= floor * 1.05,
        "outputs_identical": len(hashes) == 1, "runs": runs,
    }


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeat", type=int, default=5, help="measured runs per case")
    parser.add_argument("--timeout", type=float, default=300, help="seconds per solver run")
    parser.add_argument("--only", choices=list(PROGRAMS), action="append",
                        help="run only this program (repeatable); the report says so")
    parser.add_argument("--out", type=Path, help="JSON report; must not exist yet")
    args = parser.parse_args(argv)
    if args.repeat < 1 or not args.timeout > 0:
        parser.error("--repeat and --timeout must be positive")
    if args.out and (args.out.exists() or not args.out.parent.is_dir()):
        parser.error(f"--out {args.out}: must be a new file in an existing directory")
    return args


def main(argv=None):
    args = arguments(argv)
    system = platform.system()
    tools, problems = find_tools(system, os.environ)
    if problems:
        for problem in problems:
            print(f"missing: {problem}", file=sys.stderr)
        print("Nothing was built or measured.", file=sys.stderr)
        return 3
    host = host_architecture(system, platform.machine())
    selected = [p for p in PROGRAMS if not args.only or p in args.only]
    release = platform.mac_ver()[0] if system == "Darwin" else platform.release()
    report = {
        "schema": SCHEMA,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
        "system": {"os": system, "release": release, **host},
        "hardware": hardware(system),
        "versions": provenance(tools),
        "solver_environment": solver_environment(os.environ),
        "protocol": {
            "repeat": args.repeat, "discarded_warmups": 1, "tolerance": TOLERANCE,
            "programs": selected, "complete": selected == list(PROGRAMS),
            "build_commands": ["make " + " ".join(PROGRAMS[p]["make"]) for p in selected],
            "wall_s": "whole process: start, input, assembly, solution, text output",
            "rss_bytes": "peak of the solver process from wait4 "
                         f"({'bytes' if system == 'Darwin' else 'KiB'} converted to bytes)",
        },
        "cases": {},
    }
    if system == "Linux":
        report["system"]["libc"] = " ".join(platform.libc_ver())
    load = [os.getloadavg()]
    with tempfile.TemporaryDirectory(prefix="catory-portability-") as temporary:
        folder = Path(temporary)
        true = shutil.which("true")
        floor = (bar_bench.measure([true], folder / "floor", args.timeout)["rss_bytes"]
                 if true else 0)
        report["protocol"]["rss_floor_bytes"] = floor
        definitions = cases()
        for program in selected:
            print(f"{program}: building and running", file=sys.stderr, flush=True)
            try:
                build(tools, program)
                binary = ROOT / PROGRAMS[program]["binary"]
                architectures = binary_architectures(binary)
                built = {"architectures": architectures,
                         "execution": execution_mode(architectures, host),
                         "bytes": binary.stat().st_size,
                         "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
                result = run_case(program, binary, definitions[program], args.repeat,
                                  args.timeout, folder, floor)
                report["cases"][program] = {**result, "binary": built}
            except (CheckFailed, bar_bench.BenchError, OSError,
                    subprocess.TimeoutExpired) as error:
                # No timing is kept for a case that is not verified.
                report["cases"][program] = {"status": "failed", "reason": str(error)}
    load.append(os.getloadavg())
    report["load_average"] = {"before": load[0], "after": load[1]}
    ok = all(case["status"] == "verified" for case in report["cases"].values())
    report["status"] = "verified" if ok else "failed"
    report = scrub(report)
    if args.out:
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=1, allow_nan=False)
            file.write("\n")
    for program, case in report["cases"].items():
        if case["status"] == "verified":
            bound = "<=" if case["rss_is_upper_bound"] else ""
            print(f"{program:8} verified  dofs {case['dofs']:>7}  wall {case['wall_s']['median']:.3f} s "
                  f"({case['wall_s']['min']:.3f}-{case['wall_s']['max']:.3f})  "
                  f"peak RSS {bound}{case['rss_bytes']['median'] / 2**20:.1f} MiB  "
                  f"{case['binary']['execution']}")
        else:
            print(f"{program:8} FAILED  {case['reason']}")
    partial = "" if report["protocol"]["complete"] else " (partial: --only)"
    print(f"result: {report['status']}{partial}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
