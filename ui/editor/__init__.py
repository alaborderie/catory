"""Éditeur de modèle ingénieur Catory : Gmsh 2.2 -> modèle SI -> plane."""

from .gmsh22 import (
    GmshError, GmshMesh, parse_gmsh_text, read_gmsh,
)
from .model import (
    DEFAULT_HYPOTHESIS, HYPOTHESES, HYPOTHESIS_FORMAT_VERSION, import_gmsh,
    EdgePressure, PRESSURE_FORMAT_VERSION,
    MaterialAssignment, MATERIAL_FORMAT_VERSION,
    AXES, Constraint, EditorError, EditorModel, ElasticMaterial, FORMAT_NAME,
    FORCE_GROUP_MODES, FORMAT_VERSION, Groups, NodalForce, Node, OutputError,
    Triangle, UNITS, UnitError, ModelError, length_scale,
)

from .edit import (
    EDITS_FORMAT_NAME, EDITS_FORMAT_VERSION, EditError, apply_operations,
    edit_command, load_operations,
)

__all__ = [
    "DEFAULT_HYPOTHESIS", "HYPOTHESES", "HYPOTHESIS_FORMAT_VERSION",
    "EDITS_FORMAT_NAME", "EDITS_FORMAT_VERSION", "EditError",
    "apply_operations", "edit_command", "load_operations",
    "EdgePressure", "PRESSURE_FORMAT_VERSION",
    "MaterialAssignment", "MATERIAL_FORMAT_VERSION",
    "AXES", "Constraint", "EditorError", "EditorModel", "ElasticMaterial",
    "FORCE_GROUP_MODES", "FORMAT_NAME", "FORMAT_VERSION", "Groups",
    "GmshError", "GmshMesh", "ModelError", "NodalForce", "Node",
    "OutputError", "Triangle", "UNITS", "UnitError", "import_gmsh",
    "length_scale", "parse_gmsh_text", "read_gmsh",
    "PROVENANCE_FORMAT", "PROVENANCE_INTEGRITY", "PROVENANCE_ROLES",
    "PROVENANCE_VERSION", "PROVENANCE_VERSION_V2", "ProvenanceError",
]


def __getattr__(name):
    # Garder le solveur hors du chemin d'import du modèle seul.
    if name in __all__ and name.startswith(("PROVENANCE_", "Provenance")):
        from . import provenance
        return getattr(provenance, name)
    raise AttributeError(name)
