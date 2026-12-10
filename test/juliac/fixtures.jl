using Bcube

"""
    small_rectangle(; half_width = 1.0)

Build the four-cell quadrangular mesh shared by the CPU trimming checks.
"""
@inline function small_rectangle(; half_width = 1.0)
    return rectangle_mesh(
        3,
        3;
        xmin = -half_width,
        xmax = half_width,
        ymin = -half_width,
        ymax = half_width,
        bnd_names = ("West", "East", "South", "North"),
    )
end

"""
    continuous_space(mesh)

Build a continuous first-order trial space for the space and heat checks.
"""
continuous_space(mesh) = TrialFESpace(FunctionSpace(:Lagrange, 1), mesh)

"""
    discontinuous_space(mesh; size = 1)

Build a first-order discontinuous trial space with the requested field size.
"""
@inline function discontinuous_space(mesh; size = 1)
    return TrialFESpace(FunctionSpace(:Lagrange, 1), mesh, :discontinuous; size)
end
