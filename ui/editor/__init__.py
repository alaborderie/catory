"""Éditeur de modèle ingénieur Catory : Gmsh 2.2 -> modèle SI -> plane."""

from .gmsh22 import (
    GmshError, GmshMesh, parse_gmsh_text, read_gmsh,
)
from .model import (
    DEFAULT_HYPOTHESIS, HYPOTHESES, HYPOTHESIS_FORMAT_VERSION, import_gmsh,
    BODY_FORCE_FORMAT_VERSION, BodyForce,
    THERMAL_FORMAT_VERSION, ThermalLoad,
    EdgePressure, PRESSURE_FORMAT_VERSION,
    MaterialAssignment, MATERIAL_FORMAT_VERSION,
    AXES, Constraint, EditorError, EditorModel, ElasticMaterial, FORMAT_NAME,
    FORCE_GROUP_MODES, FORMAT_VERSION, Groups, NodalForce, Node, OutputError,
    Triangle, UNITS, UnitError, ModelError, length_scale,
    Quad, QUAD_FORMAT_VERSION,
)

from .conformity import (
    ConformityError, InterfaceIssue,
    check_interface_conformity, require_interface_conformity,
)
from .conformity_svg import MAX_SVG_BYTES, render_conformity_svg, write_conformity_svg
from .edit import (
    EDITS_FORMAT_NAME, EDITS_FORMAT_VERSION, EditError, apply_operations,
    edit_command, load_operations,
)
from .quality import (
    QualityError, QualityReport, TriangleQuality, check_mesh_quality,
    QuadQuality, QuadQualityReport,
)
from .vtu import VTK_QUAD, VTK_TRIANGLE, VtuError, render_vtu, write_vtu
from .analysis import (
    EditorStressReport, ElementStress, NodalStress,
    run_buckling_analysis, run_harmonic_analysis, run_modal_analysis,
    run_stress_analysis, run_transient_analysis,
)

__all__ = [
    "QualityError", "QualityReport", "TriangleQuality", "check_mesh_quality",
    "QuadQuality", "QuadQualityReport", "Quad", "QUAD_FORMAT_VERSION",
    "VTK_QUAD",
    "ConformityError", "InterfaceIssue",
    "check_interface_conformity", "require_interface_conformity",
    "MAX_SVG_BYTES", "render_conformity_svg", "write_conformity_svg",
    "VTK_TRIANGLE", "VtuError", "render_vtu", "write_vtu",
    "run_modal_analysis", "run_buckling_analysis", "run_transient_analysis",
    "run_harmonic_analysis", "run_stress_analysis",
    "EditorStressReport", "ElementStress", "NodalStress",
    "DEFAULT_HYPOTHESIS", "HYPOTHESES", "HYPOTHESIS_FORMAT_VERSION",
    "EDITS_FORMAT_NAME", "EDITS_FORMAT_VERSION", "EditError",
    "apply_operations", "edit_command", "load_operations",
    "BODY_FORCE_FORMAT_VERSION", "BodyForce",
    "THERMAL_FORMAT_VERSION", "ThermalLoad",
    "EdgePressure", "PRESSURE_FORMAT_VERSION",
    "MaterialAssignment", "MATERIAL_FORMAT_VERSION",
    "AXES", "Constraint", "EditorError", "EditorModel", "ElasticMaterial",
    "FORCE_GROUP_MODES", "FORMAT_NAME", "FORMAT_VERSION", "Groups",
    "GmshError", "GmshMesh", "ModelError", "NodalForce", "Node",
    "OutputError", "Triangle", "UNITS", "UnitError", "import_gmsh",
    "length_scale", "parse_gmsh_text", "read_gmsh",
    "PROVENANCE_FORMAT", "PROVENANCE_INTEGRITY", "PROVENANCE_ROLES",
    "PROVENANCE_VERSION", "PROVENANCE_VERSION_V2", "PROVENANCE_VERSION_V3",
    "PROVENANCE_VERSION_V4",
    "ProvenanceError",
]


def __getattr__(name):
    # Garder le solveur hors du chemin d'import du modèle seul.
    if name in __all__ and name.startswith(("PROVENANCE_", "Provenance")):
        from . import provenance
        return getattr(provenance, name)
    raise AttributeError(name)
