"""Python front end of the Catory solvers.

The package writes the solvers' text model files, runs the Blood binaries and
reads their output. All finite element and material point computation happens
in the binaries.
"""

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
from .errors import (BinaryNotFoundError, CatoryError, InputRejected, ModelError,
                     OutputError, SolveFailed, SolverError)
from .finite_strain import (FiniteStrainBar, FiniteStrainElement,
                            FiniteStrainElementState, FiniteStrainHistory,
                            FiniteStrainNodeState, FiniteStrainStep)
from .gmsh import read_gmsh
from .material import Material
from .mesh import CellGroup, Mesh, box, rectangle
from .modal import (ModeShape, ModalResult, modal_2d_from_model,
                    solve_modal_2d)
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

__all__ = [
    "At2ElementRecord", "At2FractionRecord", "At2NodeRecord",
    "BinaryNotFoundError", "CatoryError", "CellGroup", "ChainElement",
    "ChainElementState", "ChainHistory", "ChainNodeState", "ChainStep",
    "ContactBar", "ContactElement", "ContactElementState", "ContactHistory",
    "ContactNodeState", "ContactStep", "ContactStop", "ContactStopState",
    "ConvectionResult",
    "CohesiveBar", "CohesiveElement", "CohesiveHistory", "CohesiveInterface",
    "CohesiveInterfaceState", "CohesiveNodeState", "CohesiveSectionState",
    "CohesiveStep",
    "DynamicBar", "DynamicElement", "DynamicElementState", "DynamicHistory",
    "DynamicNodeState", "DynamicStep", "DynamicStep2D", "ElementQuality",
    "FiniteStrainBar",
    "FiniteStrainElement", "FiniteStrainElementState", "FiniteStrainHistory",
    "FiniteStrainNodeState", "FiniteStrainStep", "FractionRecord",
    "FrictionFractionRecord",
    "FrictionNodeRecord", "HyperelasticFractionRecord", "InputRejected",
    "Material", "MazarsElementRecord", "MazarsFractionRecord",
    "MechanicalResult", "Mesh", "MeshQualityReport", "ModalResult",
    "ModeShape", "ModelError",
    "OutputError", "PlaneModel",
    "PlasticChain", "PlasticHistory", "PlasticMaterial", "PlasticState", "PlasticStep",
    "SolidFractionRecord", "SolidFrictionFractionRecord",
    "SolidFrictionNodeRecord", "SolidHyperelasticFractionRecord", "SolidModel",
    "SolveFailed", "SolverError", "ThermalModel", "ThermalResult",
    "ThermalStepResult", "ThermalTransientResult", "TransientResult2D",
    "box", "mesh_quality", "modal_2d_from_model", "read_gmsh", "rectangle",
    "solve_modal_2d", "solve_transient_2d",
]
