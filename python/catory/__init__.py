"""Python front end of the Catory solvers.

The package writes the solvers' text model files, runs the Blood binaries and
reads their output. All finite element and material point computation happens
in the binaries.
"""

from .buckling2d import (BucklingMode2D, BucklingResult2D,
                         solve_buckling_2d)
from .buckling_q4 import (Q4BucklingMode, Q4BucklingResult,
                          solve_buckling_q4)
from .buckling_q8 import (Q8BucklingMode, Q8BucklingResult,
                          solve_buckling_q8)
from .buckling3d import (BucklingMode3D, BucklingResult3D,
                         solve_buckling_3d)
from .buckling_h8 import (H8BucklingMode, H8BucklingResult,
                          solve_buckling_h8)
from .buckling_t10 import (T10BucklingMode, T10BucklingResult,
                           solve_buckling_t10)
from .buckling_t6 import (T6BucklingMode, T6BucklingResult,
                          solve_buckling_t6)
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
from .dynamics_q4_h8 import (DENSE_DOF_LIMIT, MAX_STEPS, VTK_HEXAHEDRON,
                             VTK_QUAD, Q4H8DynamicStep, Q4H8TransientResult,
                             solve_transient_h8, solve_transient_q4)
from .dynamics_quadratic import (Q8DynamicsResult,
                                 Q8DynamicsStep, T10DynamicsResult,
                                 T10DynamicsStep, T6DynamicsResult,
                                 T6DynamicsStep, solve_transient_q8,
                                 solve_transient_t10, solve_transient_t6)
from .errors import (BinaryNotFoundError, CatoryError, InputRejected, ModelError,
                     OutputError, SolveFailed, SolverError)
from .finite_strain import (FiniteStrainBar, FiniteStrainElement,
                            FiniteStrainElementState, FiniteStrainHistory,
                            FiniteStrainNodeState, FiniteStrainStep)
from .frame2d import (FrameElementResult2D, FrameMember2D, FrameResult2D,
                      solve_frame_2d)
from .frame3d import (FrameElementResult3D, FrameMember3D, FrameResult3D,
                      solve_frame_3d)
from .frame_buckling import (FrameBucklingMode2D, FrameBucklingResult2D,
                             solve_frame_buckling_2d)
from .frame_buckling3d import (FrameBucklingMode3D, FrameBucklingResult3D,
                               solve_frame_buckling_3d)
from .frame_dynamics import (DENSE_DOF_LIMIT, MAX_STEPS, FrameDynamicsResult,
                             FrameDynamicsStep, solve_frame_dynamics_2d,
                             solve_frame_dynamics_3d)
from .frame_harmonic import (FrameHarmonicResult, FrameHarmonicStep,
                             solve_frame_harmonic_2d,
                             solve_frame_harmonic_3d)
from .frame_modal import (FrameModalMember2D, FrameModalResult2D, FrameMode2D,
                          solve_frame_modal_2d)
from .frame_modal3d import (FrameModalMember3D, FrameModalResult3D,
                            FrameMode3D, solve_frame_modal_3d)
from .gmsh import read_gmsh
from .gmsh_elements import (GmshHigherOrderMesh, read_gmsh_h8, read_gmsh_q4,
                            read_gmsh_q8, read_gmsh_t10, read_gmsh_t6)
from .h8 import H8Result, MeshH8, box_h8, solve_h8
from .harmonic import (HarmonicResult, HarmonicStep, solve_harmonic_2d,
                       solve_harmonic_3d)
from .harmonic_q4_h8 import (HarmonicQ4H8Result, HarmonicQ4H8Step,
                             Q4H8HarmonicResult, Q4H8HarmonicStep,
                             solve_harmonic_h8, solve_harmonic_q4)
from .harmonic_quadratic import (MAX_FREE_DOFS, MAX_FREQUENCIES,
                                 HarmonicQ8Result, HarmonicQ8Step,
                                 HarmonicT10Result, HarmonicT10Step,
                                 HarmonicT6Result, HarmonicT6Step,
                                 Q8HarmonicResult, Q8HarmonicStep,
                                 T10HarmonicResult, T10HarmonicStep,
                                 T6HarmonicResult, T6HarmonicStep,
                                 solve_harmonic_q8, solve_harmonic_t10,
                                 solve_harmonic_t6)
from .material import Material
from .materials import (ALUMINUM_6061_T6, CONCRETE_C30_37, COPPER_C11000,
                        EngineeringMaterial, GLASS_SODA_LIME, STEEL_S355,
                        TITANIUM_TI6AL4V, material_from_bulk_shear,
                        material_from_lame, material_from_young_poisson)
from .mesh import CellGroup, Mesh, box, rectangle
from .mesh_refine import (MAX_OUTPUT_CELLS, MAX_REFINEMENT_LEVELS,
                          h8_to_t4, q4_to_t3, refine_h8, refine_q4,
                          refine_t3, refine_t4)
from .modal import (ModeShape, ModalResult, modal_2d_from_model,
                    solve_modal_2d)
from .modal3d import (ModeShape3D, ModalResult3D, modal_3d_from_model,
                      solve_modal_3d)
from .modal_h8 import H8ModalResult, H8ModeShape, solve_modal_h8
from .modal_q4 import (Q4ModalResult, Q4ModeShape, solve_modal_q4)
from .modal_q8 import (Q8ModalResult, Q8ModeShape, solve_modal_q8)
from .modal_t10 import T10ModalResult, T10ModeShape, solve_modal_t10
from .modal_t6 import (T6ModalResult, T6ModeShape, solve_modal_t6)
from .models import PlaneModel, SolidModel, ThermalModel
from .plastic import PlasticHistory, PlasticMaterial, PlasticState, PlasticStep
from .q4 import MeshQ4, Q4Result, rectangle_q4, solve_q4
from .q8 import MeshQ8, Q8Result, q4_to_q8, solve_q8
from .quality import ElementQuality, MeshQualityReport, mesh_quality
from .quality_elements import (HigherOrderElementQuality,
                               HigherOrderMeshQuality,
                               mesh_quality_element, mesh_quality_h8,
                               mesh_quality_q4, mesh_quality_q8,
                               mesh_quality_t6, mesh_quality_t10)
from .results import (At2ElementRecord, At2FractionRecord, At2NodeRecord,
                      ConvectionResult, FractionRecord, FrictionFractionRecord,
                      FrictionNodeRecord, HyperelasticFractionRecord,
                      MazarsElementRecord, MazarsFractionRecord,
                      MechanicalResult, SolidFractionRecord,
                      SolidFrictionFractionRecord, SolidFrictionNodeRecord,
                      SolidHyperelasticFractionRecord, ThermalResult,
                      ThermalStepResult, ThermalTransientResult)
from .sections import (CrossSection, circle_section,
                       hollow_rectangle_section, i_beam_section,
                       rectangle_section, t_section, tube_section)
from .stress import (PrincipalStress2D, PrincipalStress3D,
                     element_principal_stresses, nodal_stress_average,
                     principal_stresses_2d, principal_stresses_3d)
from .t6 import MeshT6, T6Result, solve_t6, t3_to_t6
from .t10 import MeshT10, T10Result, solve_t10, t4_to_t10
from .thermal_h8 import (ThermalH8Result, ThermalH8TransientResult,
                         ThermalH8TransientStep, solve_thermal_h8,
                         solve_thermal_transient_h8)
from .thermal_q4 import (ThermalQ4Result, ThermalQ4TransientResult,
                         ThermalQ4TransientStep, solve_thermal_q4,
                         solve_thermal_transient_q4)
from .thermal_q8 import (DENSE_NODE_LIMIT, VTK_QUADRATIC_QUAD,
                         ThermalQ8Result, ThermalQ8TransientResult,
                         ThermalQ8TransientStep, solve_thermal_q8,
                         solve_thermal_transient_q8)
from .thermal_t10 import (VTK_QUADRATIC_TETRA,
                          ThermalT10Result, ThermalT10TransientResult,
                          ThermalT10TransientStep, solve_thermal_t10,
                          solve_thermal_transient_t10)
from .thermal_t6 import (VTK_QUADRATIC_TRIANGLE,
                         ThermalT6Result, ThermalT6TransientResult,
                         ThermalT6TransientStep, solve_thermal_t6,
                         solve_thermal_transient_t6)
from .truss import (TrussElementResult, TrussMember, TrussResult,
                    solve_truss_2d, solve_truss_3d)
from .truss_buckling import (TrussBucklingMode, TrussBucklingResult,
                             solve_truss_buckling_2d,
                             solve_truss_buckling_3d)
from .truss_dynamics import (HARMONIC_DOF_LIMIT, MAX_FREQUENCIES,
                             TrussDynamicsResult, TrussDynamicsStep,
                             TrussHarmonicResult, TrussHarmonicStep,
                             solve_truss_dynamics_2d,
                             solve_truss_dynamics_3d,
                             solve_truss_harmonic_2d,
                             solve_truss_harmonic_3d)
from .truss_modal import (TrussModalMember, TrussModalResult, TrussMode,
                          solve_truss_modal_2d, solve_truss_modal_3d)

__all__ = [
    "At2ElementRecord", "At2FractionRecord", "At2NodeRecord",
    "BinaryNotFoundError", "BucklingMode2D", "BucklingMode3D",
    "BucklingResult2D", "BucklingResult3D",
    "CatoryError", "CellGroup", "ChainElement", "CrossSection",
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
    "DENSE_DOF_LIMIT", "DENSE_NODE_LIMIT", "Q4H8DynamicStep",
    "Q4H8TransientResult", "Q8DynamicsStep", "Q8DynamicsResult",
    "T6DynamicsStep", "T6DynamicsResult", "T10DynamicsStep",
    "T10DynamicsResult", "VTK_HEXAHEDRON", "VTK_QUAD",
    "solve_transient_q4", "solve_transient_q8", "solve_transient_h8",
    "solve_transient_t6", "solve_transient_t10",
    "FrameBucklingMode2D", "FrameBucklingMode3D",
    "FrameBucklingResult2D", "FrameBucklingResult3D",
    "FrameDynamicsResult", "FrameDynamicsStep", "FrameElementResult2D",
    "FrameElementResult3D", "FrameHarmonicResult", "FrameHarmonicStep",
    "FrameMember2D", "FrameMember3D", "MAX_STEPS",
    "FrameModalMember2D", "FrameModalMember3D", "FrameModalResult2D",
    "FrameModalResult3D", "FrameMode2D", "FrameMode3D",
    "FrameResult2D", "FrameResult3D",
    "FrictionFractionRecord",
    "FrictionNodeRecord", "GmshHigherOrderMesh",
    "H8BucklingMode", "H8BucklingResult",
    "H8ModalResult", "H8ModeShape", "H8Result",
    "HigherOrderElementQuality", "HigherOrderMeshQuality",
    "HARMONIC_DOF_LIMIT", "HarmonicQ4H8Result", "HarmonicQ4H8Step",
    "HarmonicQ8Result", "HarmonicQ8Step", "HarmonicResult", "HarmonicStep",
    "HarmonicT10Result", "HarmonicT10Step", "HarmonicT6Result",
    "HarmonicT6Step",
    "HyperelasticFractionRecord", "InputRejected",
    "Material", "MazarsElementRecord", "MazarsFractionRecord",
    "MechanicalResult", "Mesh", "MeshH8", "MeshQ4", "MeshQ8",
    "MeshQualityReport",
    "MeshT10", "MeshT6", "ModalResult", "ModalResult3D", "ModeShape",
    "ModeShape3D", "ModelError",
    "OutputError", "PlaneModel",
    "PlasticChain", "PlasticHistory", "PlasticMaterial", "PlasticState", "PlasticStep",
    "PrincipalStress2D", "PrincipalStress3D", "Q4BucklingMode",
    "Q4BucklingResult", "Q4H8HarmonicResult", "Q4H8HarmonicStep",
    "Q4ModalResult", "Q4ModeShape",
    "Q4Result", "Q8BucklingMode", "Q8BucklingResult",
    "Q8HarmonicResult", "Q8HarmonicStep",
    "Q8ModalResult", "Q8ModeShape", "Q8Result",
    "SolidFractionRecord", "SolidFrictionFractionRecord",
    "SolidFrictionNodeRecord", "SolidHyperelasticFractionRecord", "SolidModel",
    "SolveFailed", "SolverError", "T10BucklingMode", "T10BucklingResult",
    "T10HarmonicResult", "T10HarmonicStep",
    "T10ModalResult", "T10ModeShape", "T10Result", "T6BucklingMode",
    "T6BucklingResult", "T6HarmonicResult", "T6HarmonicStep",
    "T6ModalResult", "T6ModeShape",
    "T6Result", "VTK_QUADRATIC_TETRA", "VTK_QUADRATIC_TRIANGLE",
    "ThermalH8Result", "ThermalH8TransientResult", "ThermalH8TransientStep",
    "ThermalModel", "ThermalQ4Result", "ThermalQ4TransientResult", "ThermalQ4TransientStep",
    "ThermalQ8Result", "ThermalQ8TransientResult", "ThermalQ8TransientStep",
    "ThermalT10Result", "ThermalT10TransientResult", "ThermalT10TransientStep",
    "ThermalT6Result", "ThermalT6TransientResult", "ThermalT6TransientStep",
    "ThermalResult", "ThermalStepResult", "ThermalTransientResult",
    "TransientResult2D", "TransientResult3D", "VTK_QUADRATIC_QUAD",
    "TrussBucklingMode", "TrussBucklingResult",
    "TrussDynamicsResult", "TrussDynamicsStep",
    "TrussElementResult", "TrussHarmonicResult", "TrussHarmonicStep",
    "TrussMember", "TrussModalMember",
    "TrussModalResult", "TrussMode", "TrussResult",
    "MAX_FREE_DOFS", "MAX_FREQUENCIES", "MAX_OUTPUT_CELLS",
    "MAX_REFINEMENT_LEVELS",
    "box", "box_h8", "circle_section",
    "element_principal_stresses", "h8_to_t4", "hollow_rectangle_section",
    "i_beam_section", "mesh_quality",
    "mesh_quality_element",
    "mesh_quality_h8", "mesh_quality_q4", "mesh_quality_q8",
    "mesh_quality_t6", "mesh_quality_t10",
    "modal_2d_from_model", "modal_3d_from_model", "nodal_stress_average",
    "principal_stresses_2d", "principal_stresses_3d", "read_gmsh",
    "read_gmsh_h8", "read_gmsh_q4", "read_gmsh_q8", "read_gmsh_t10",
    "read_gmsh_t6",
    "q4_to_q8", "q4_to_t3", "rectangle", "rectangle_q4",
    "rectangle_section", "refine_h8",
    "refine_q4", "refine_t3", "refine_t4", "solve_buckling_2d",
    "solve_buckling_3d", "solve_buckling_h8", "solve_buckling_q4",
    "solve_buckling_q8", "solve_buckling_t10", "solve_buckling_t6",
    "solve_frame_2d", "solve_frame_3d",
    "solve_frame_buckling_2d", "solve_frame_buckling_3d",
    "solve_frame_dynamics_2d", "solve_frame_dynamics_3d",
    "solve_frame_harmonic_2d", "solve_frame_harmonic_3d",
    "solve_frame_modal_2d",
    "solve_frame_modal_3d", "solve_h8",
    "solve_harmonic_2d", "solve_harmonic_3d", "solve_harmonic_h8",
    "solve_harmonic_q4", "solve_harmonic_q8", "solve_harmonic_t10",
    "solve_harmonic_t6", "solve_modal_2d",
    "solve_modal_3d", "solve_modal_h8", "solve_modal_q4", "solve_modal_q8",
    "solve_modal_t10", "solve_modal_t6",
    "solve_q4", "solve_q8", "solve_t10",
    "solve_t6", "solve_thermal_h8", "solve_thermal_q4", "solve_thermal_q8",
    "solve_thermal_t10", "solve_thermal_t6", "solve_thermal_transient_h8",
    "solve_thermal_transient_q4", "solve_thermal_transient_q8",
    "solve_thermal_transient_t10", "solve_thermal_transient_t6",
    "solve_transient_2d", "solve_transient_3d", "solve_truss_2d",
    "solve_truss_3d", "solve_truss_buckling_2d", "solve_truss_buckling_3d",
    "solve_truss_dynamics_2d", "solve_truss_dynamics_3d",
    "solve_truss_harmonic_2d", "solve_truss_harmonic_3d",
    "solve_truss_modal_2d", "solve_truss_modal_3d",
    "t3_to_t6", "t4_to_t10", "t_section", "tube_section",
    "ALUMINUM_6061_T6", "CONCRETE_C30_37", "COPPER_C11000",
    "EngineeringMaterial", "GLASS_SODA_LIME", "STEEL_S355",
    "TITANIUM_TI6AL4V",
    "material_from_bulk_shear", "material_from_lame",
    "material_from_young_poisson",
]
