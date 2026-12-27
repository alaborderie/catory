"""Python front end of the Catory solvers.

The package writes the solvers' text model files, runs the Blood binaries and
reads their output. All finite element computation happens in the binaries.
"""

from .errors import (BinaryNotFoundError, CatoryError, InputRejected, ModelError,
                     OutputError, SolveFailed, SolverError)
from .material import Material
from .mesh import CellGroup, Mesh, box, rectangle
from .models import PlaneModel, SolidModel, ThermalModel
from .results import MechanicalResult, ThermalResult

__all__ = [
    "BinaryNotFoundError", "CatoryError", "CellGroup", "InputRejected", "Material",
    "MechanicalResult", "Mesh", "ModelError", "OutputError", "PlaneModel", "SolidModel",
    "SolveFailed", "SolverError", "ThermalModel", "ThermalResult", "box", "rectangle",
]
