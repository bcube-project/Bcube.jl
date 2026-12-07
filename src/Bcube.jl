module Bcube

using Base
using Base: @propagate_inbounds
using StaticArrays
using StaticStrings: PaddedStaticString
using SparseArrays
using FEMQuad
using FastGaussQuadrature
using ForwardDiff
using LinearAlgebra
using NearestNeighbors

const MAX_LENGTH_STATICARRAY = (10^6)
const BOUNDARY_NAME_CAPACITY = 32

include("LazyOperators/LazyOperators.jl")
using .LazyOperators
import .LazyOperators:
    materialize, materialize_args, AbstractLazyOperator, get_args, get_operator, unwrap
export lazy_compose

include("backend.jl")

include("utils.jl")

include("./mesh/transformation.jl")
export Translation, Rotation

include("./mesh/entity.jl")
export Node, get_coords

include("./mesh/shape.jl")

include("./mesh/connectivity.jl")

include("./mesh/mesh.jl")
export ncells,
    nnodes, boundary_names, nboundaries, boundary_index, get_nodes, spacedim, topodim

include("./mesh/boundary_condition.jl")
export BoundaryCondition, PeriodicBCType

include("./mesh/mesh_generator.jl")
export basic_mesh,
    one_cell_mesh,
    line_mesh,
    rectangle_mesh,
    hexa_mesh,
    ncube_mesh,
    circle_mesh,
    scale,
    scale!,
    transform,
    transform!,
    translate,
    translate!

include("./mesh/domain.jl")
export AbstractDomain,
    CellDomain,
    InteriorFaceDomain,
    BoundaryFaceDomain,
    get_mesh,
    get_face_normals,
    get_cell_normals

include("./quadrature/quadrature.jl")
export QuadratureLobatto, QuadratureLegendre, QuadratureUniform, Quadrature, QuadratureRule

include("./function_space/function_space.jl")
export FunctionSpace, get_degree

include("./function_space/lagrange/lagrange.jl")
include("./function_space/lagrange/hypercube.jl")
include("./function_space/lagrange/triangle.jl")
include("./function_space/lagrange/tetra.jl")
include("./function_space/lagrange/prism.jl")
include("./function_space/lagrange/pyramid.jl")
include("./function_space/taylor.jl")

include("./mapping/mapping.jl")

include("./mapping/ref2phys.jl")
export get_cell_centers

include("mapping/findpoint.jl")

include("./cellfunction/eval_point.jl")

include("./cellfunction/cellfunction.jl")
export PhysicalFunction, ReferenceFunction, side_p, side_n, side⁺, side⁻, jump

include("./cellfunction/meshdata.jl")
export MeshCellData, MeshFaceData, MeshPointData, get_values, set_values!

include("./fespace/dofhandler.jl")

include("./fespace/fespace.jl")
export TestFESpace, TrialFESpace, MultiplierFESpace, MultiFESpace, get_ndofs, get_fespace

include("./fespace/fefunction.jl")
export FEFunction, set_dof_values!, get_dof_values, get_fe_functions

include("./fespace/eval_shape_function.jl")

include("./integration/measure.jl")
export AbstractMeasure, Measure, get_domain

include("./integration/integration.jl")
export ∫

include("./algebra/gradient.jl")
export ∇, ∇ₛ

include("./algebra/algebra.jl")
export FaceNormal, otimes, ⊗, dcontract, ⊡

include("./assembler/assembler.jl")
export assemble_bilinear, assemble_linear, assemble_linear!

include("./assembler/dirichlet_condition.jl")
export assemble_dirichlet_vector,
    apply_dirichlet_to_matrix!,
    apply_dirichlet_to_vector!,
    apply_homogeneous_dirichlet_to_vector!

include("./assembler/affine_fe_system.jl")
export AffineFESystem

include("./feoperator/projection_newapi.jl")
export projection_l2!, build_cell_mean_cache, cell_mean

include("./feoperator/projection.jl")
export var_on_centers,
    var_on_vertices, var_on_nodes_discontinuous, var_on_bnd_nodes_discontinuous

include("./feoperator/limiter.jl")
export default_target_measures, linear_scaling_limiter

include("./io/io_interface.jl")
export read_file, read_mesh, write_file

include("./io/gmsh22_reader.jl")

end
