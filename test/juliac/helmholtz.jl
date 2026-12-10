include("fixtures.jl")
include("report.jl")

using LinearAlgebra

"""
    helmholtz_matrices(mesh, boundary_values)

Assemble the stiffness and mass matrices and return their trial and test spaces.
"""
function helmholtz_matrices(mesh, boundary_values)
    fs = FunctionSpace(:Lagrange, 1)
    U = TrialFESpace(fs, mesh, boundary_values)
    V = TestFESpace(U)
    dΩ = Measure(CellDomain(mesh), Quadrature(3))
    a(u, v) = ∫(∇(u) ⋅ ∇(v))dΩ
    b(u, v) = ∫(u ⋅ v)dΩ
    A = assemble_bilinear(a, U, V)
    B = assemble_bilinear(b, U, V)
    return A, B, U, V
end

"""
    boundary_value(offset, spatial_factor, time_factor)

Return a Dirichlet datum affine in the vertical coordinate and in time.
"""
function boundary_value(offset, spatial_factor, time_factor)
    return t -> PhysicalFunction(x -> offset + spatial_factor * x[2] + time_factor * t)
end

function @main(args::Vector{String})
    mesh = small_rectangle()
    west = boundary_value(2.0, 0.0, 0.0)
    east = boundary_value(4.0, 1.0, 1.0)
    boundary_values = Dict("West" => west, "East" => east)
    stiffness, mass, trial, test = helmholtz_matrices(mesh, boundary_values)
    @assert size(stiffness) == size(mass) == (9, 9)
    @assert isapprox(sum(mass), 4.0; atol = 1e-12)
    report("assembled stiffness", Matrix(stiffness))
    report("assembled mass", Matrix(mass))

    Bcube.apply_dirichlet_to_matrix!(
        (stiffness, mass),
        trial,
        test,
        mesh;
        diag_values = (1.0, 0.0),
    )
    rhs = zeros(get_ndofs(trial))
    Bcube.apply_dirichlet_to_vector!(rhs, trial, test, mesh, 0.5)
    @assert count(iszero, diag(mass)) == 6
    @assert sort(rhs) == [0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 3.5, 4.5, 5.5]
    report("stiffness", Matrix(stiffness))
    report("mass", Matrix(mass))
    report("right-hand side", rhs)
    return 0
end
