"""Exceptions raised by the package. All derive from CatoryError."""


class CatoryError(Exception):
    pass


class ModelError(CatoryError, ValueError):
    """The model or mesh is invalid; detected in Python, no solver was run."""


class BinaryNotFoundError(CatoryError):
    """A solver binary is missing or cannot be executed."""


class OutputError(CatoryError):
    """The solver exited with status 0 but its output is incomplete or unexpected."""


class SolverError(CatoryError):
    """The solver did not produce a result.

    `returncode` is None on timeout, negative if a signal ended the process.
    `stderr` is the solver's diagnostic. `input_line` is the text of the model
    line the diagnostic points at, if it names one.
    """

    def __init__(self, message, returncode=None, stderr="", input_line=None):
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr
        self.input_line = input_line


class InputRejected(SolverError):
    """Exit status 2: input or model rejected (syntax, material, mechanism, ...)."""


class SolveFailed(SolverError):
    """Exit status 1: the solve or the output failed."""
