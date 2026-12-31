"""Python front end of the Catory solvers.

The package writes the solvers' text model files, runs the Blood binaries and
reads their output. All finite element and material point computation happens
in the binaries.
"""

from .buckling2d import (BucklingMode2D, BucklingResult2D,
                         solve_buckling_2d)
from .buckling3d import (BucklingMode3D, BucklingResult3D,
                         solve_buckling_3d)
from .chain import (ChainElement, ChainElementState, ChainHistory, ChainNodeState,
                    ChainStep, PlasticChain)
from .contact import (ContactBar, ContactElement, ContactElementState,
                      ContactHistory, ContactNodeState, ContactStep,
                      ContactStop, ContactStopState)
from .damage import (CohesiveBar, CohesiveElement, CohesiveHistory,
                     CohesiveInterface, CohesiveInterfaceState,
                     CohesiveNodeState, CohesiveSectionState, CohesiveStep)
from .dynamics import (DynamicBar, DynamicElement, DynamicElementState,
                       DynamicHistory, DynamicNodeState, DynamicStep)
from .dynamics2d import (DynamicStep2D, TransientResult2D,
                         solve_transient_2d)
from .dynamics3d import (DynamicStep3D, TransientResult3D,
                         solve_transient_3d)
from .errors import (BinaryNotFoundError, CatoryError, InputRejected, ModelError,
                     OutputError, SolveFailed, SolverError)
from .finite_strain import (FiniteStrainBar, FiniteStrainElement,
                            FiniteStrainElementState, FiniteStrainHistory,
                            FiniteStrainNodeState, FiniteStrainStep)
from .gmsh import read_gmsh
from .h8 import H8Result, MeshH8, box_h8, solve_h8
from .material import Material
from .mesh import CellGroup, Mesh, box, rectangle
from .modal import (ModeShape, ModalResult, modal_2d_from_model,
                    solve_modal_2d)
from .modal3d import (ModeShape3D, ModalResult3D, modal_3d_from_model,
                      solve_modal_3d)
from .models import PlaneModel, SolidModel, ThermalModel
from .plastic import PlasticHistory, PlasticMaterial, PlasticState, PlasticStep
from .quality import ElementQuality, MeshQualityReport, mesh_quality
from .results import (At2ElementRecord, At2FractionRecord, At2NodeRecord,
                      ConvectionResult, FractionRecord, FrictionFractionRecord,
                      FrictionNodeRecord, HyperelasticFractionRecord,
                      MazarsElementRecord, MazarsFractionRecord,
                      MechanicalResult, SolidFractionRecord,
                      SolidFrictionFractionRecord, SolidFrictionNodeRecord,
                      SolidHyperelasticFractionRecord, ThermalResult,
                      ThermalStepResult, ThermalTransientResult)
from .stress import (PrincipalStress2D, PrincipalStress3D,
                     element_principal_stresses, nodal_stress_average,
                     principal_stresses_2d, principal_stresses_3d)
from .t6 import MeshT6, T6Result, solve_t6, t3_to_t6
from .t10 import MeshT10, T10Result, solve_t10, t4_to_t10

__all__ = [
    "At2ElementRecord", "At2FractionRecord", "At2NodeRecord",
    "BinaryNotFoundError", "BucklingMode2D", "BucklingMode3D",
    "BucklingResult2D", "BucklingResult3D",
    "CatoryError", "CellGroup", "ChainElement",
    "ChainElementState", "ChainHistory", "ChainNodeState", "ChainStep",
    "ContactBar", "ContactElement", "ContactElementState", "ContactHistory",
    "ContactNodeState", "ContactStep", "ContactStop", "ContactStopState",
    "ConvectionResult",
    "CohesiveBar", "CohesiveElement", "CohesiveHistory", "CohesiveInterface",
    "CohesiveInterfaceState", "CohesiveNodeState", "CohesiveSectionState",
    "CohesiveStep",
    "DynamicBar", "DynamicElement", "DynamicElementState", "DynamicHistory",
    "DynamicNodeState", "DynamicStep", "DynamicStep2D", "DynamicStep3D",
    "ElementQuality",
    "FiniteStrainBar",
    "FiniteStrainElement", "FiniteStrainElementState", "FiniteStrainHistory",
    "FiniteStrainNodeState", "FiniteStrainStep", "FractionRecord",
    "FrictionFractionRecord",
    "FrictionNodeRecord", "H8Result", "HyperelasticFractionRecord",
    "InputRejected",
    "Material", "MazarsElementRecord", "MazarsFractionRecord",
    "MechanicalResult", "Mesh", "MeshH8", "MeshQualityReport", "MeshT10",
    "MeshT6", "ModalResult", "ModalResult3D", "ModeShape", "ModeShape3D",
    "ModelError",
    "OutputError", "PlaneModel",
    "PlasticChain", "PlasticHistory", "PlasticMaterial", "PlasticState", "PlasticStep",
    "PrincipalStress2D", "PrincipalStress3D",
    "SolidFractionRecord", "SolidFrictionFractionRecord",
    "SolidFrictionNodeRecord", "SolidHyperelasticFractionRecord", "SolidModel",
    "SolveFailed", "SolverError", "T10Result", "T6Result", "ThermalModel",
    "ThermalResult", "ThermalStepResult", "ThermalTransientResult",
    "TransientResult2D", "TransientResult3D", "box", "box_h8",
    "element_principal_stresses", "mesh_quality",
    "modal_2d_from_model", "modal_3d_from_model", "nodal_stress_average",
    "principal_stresses_2d", "principal_stresses_3d", "read_gmsh", "rectangle",
    "solve_buckling_2d", "solve_buckling_3d", "solve_h8", "solve_modal_2d",
    "solve_modal_3d", "solve_t10", "solve_t6", "solve_transient_2d",
    "solve_transient_3d", "t3_to_t6", "t4_to_t10",
]
