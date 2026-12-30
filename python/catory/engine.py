"""Locates and runs the Blood solver binaries."""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .errors import BinaryNotFoundError, InputRejected, SolveFailed, SolverError


def find_binary(name, binary=None):
    """Locate the executable for `plane`, `solid`, `thermal`, `plastic`,
    `dynamics`, `contact`, `finite_strain`, `damage` or `reinforced`.

    First match of: `binary`, $CATORY_<NAME>, $CATORY_HOME/<name>/build/<name>,
    <repository>/<name>/build/<name> when the package is used from the sources.
    An explicit setting that does not work is an error, never skipped.
    PATH and the current directory are not searched.
    """
    variable = f"CATORY_{name.upper()}"
    if binary is not None:
        origin, path = "binary argument", Path(binary)
    elif os.environ.get(variable):
        origin, path = variable, Path(os.environ[variable])
    elif os.environ.get("CATORY_HOME"):
        origin, path = "CATORY_HOME", Path(os.environ["CATORY_HOME"]) / name / "build" / name
    else:
        origin = "source tree"
        parents = Path(__file__).resolve().parents
        if (len(parents) <= 2 or parents[1].name != "python"
                or not (parents[2] / name / "src" / "main.blood").is_file()):
            raise BinaryNotFoundError(
                f"{name} solver not found outside a Catory source tree. "
                f"Build it with 'make -C {name} {name}' in the Catory repository, then "
                f"pass binary=... or set {variable} or CATORY_HOME.")
        path = parents[2] / name / "build" / name
    try:
        path = path.expanduser().absolute()
    except (RuntimeError, OSError) as error:
        raise BinaryNotFoundError(
            f"{name} solver path from {origin} could not be resolved: {error}"
        ) from None
    if not (path.is_file() and os.access(path, os.X_OK)):
        raise BinaryNotFoundError(
            f"{name} solver not found or not executable at {path} (from {origin}). "
            f"Build it with 'make -C {name} {name}' in the Catory repository, then "
            f"pass binary=... or set {variable} or CATORY_HOME.")
    return path


def run(name, text, binary=None, workdir=None, timeout=None, options=(),
        subcommand=None, pass_fds=()):
    """Writes `text` to a model file, runs the solver on it and returns its stdout.

    `subcommand` is inserted before `options` and the model path, as in
    `plastic chain MODEL_FILE`. `pass_fds` lists file descriptors inherited by
    the solver process and kept open for its whole lifetime.
    """
    return run_captured(name, text, binary=binary, workdir=workdir,
                        timeout=timeout, options=options,
                        subcommand=subcommand, pass_fds=pass_fds)[0]


def run_captured(name, text, binary=None, workdir=None, timeout=None, options=(),
                 subcommand=None, pass_fds=()):
    """Same as `run`, returning `(stdout, stderr)` as text."""
    executable = find_binary(name, binary)
    if workdir is None:
        with tempfile.TemporaryDirectory(prefix="catory-") as folder:
            return _run_in(Path(folder), name, executable, text, timeout, options,
                           subcommand, pass_fds)
    folder = Path(workdir).absolute()
    folder.mkdir(parents=True, exist_ok=True)
    return _run_in(folder, name, executable, text, timeout, options, subcommand,
                   pass_fds)


def _run_in(folder, name, executable, text, timeout, options, subcommand, pass_fds):
    model, results = folder / "model.txt", folder / "results.txt"
    model.write_text(text, encoding="utf-8")
    args = [str(executable)]
    if subcommand is not None:
        args.append(subcommand)
    args.extend(options)
    args.append(str(model))
    try:
        with results.open("wb") as out:
            done = subprocess.run(args, stdout=out,
                                  stderr=subprocess.PIPE, timeout=timeout,
                                  pass_fds=tuple(pass_fds))
    except subprocess.TimeoutExpired:
        raise SolverError(f"{name} solver exceeded the timeout of {timeout} s") from None
    except OSError as error:
        raise BinaryNotFoundError(f"cannot execute {executable}: {error}") from None
    if done.returncode != 0:
        raise _failure(name, done.returncode, done.stderr.decode(errors="replace").strip(),
                       text, subcommand)
    stdout = results.read_text(encoding="utf-8", errors="replace")
    stderr = done.stderr.decode("utf-8", errors="replace")
    return stdout, stderr


def _failure(name, code, stderr, text, subcommand=None):
    kind = {2: InputRejected, 1: SolveFailed}.get(code, SolverError)
    what = {2: "rejected the model", 1: "failed to solve"}.get(code, f"ended with status {code}")
    label = f"{name}-{subcommand}" if subcommand else name
    message = f"{label} solver {what}: {stderr or 'no diagnostic'}"
    input_line = None
    found = re.match(rf"{re.escape(label)}: line (\d+):", stderr)
    if found:
        lines = text.split("\n")
        number = int(found.group(1))
        if 0 < number <= len(lines):
            input_line = lines[number - 1]
            message += f"\n  model line {number}: {input_line}"
    if re.search(r"\b(node|element)\b", stderr):
        message += "\n  (solver ids count from 1; Python indices count from 0)"
    return kind(message, code, stderr, input_line)
