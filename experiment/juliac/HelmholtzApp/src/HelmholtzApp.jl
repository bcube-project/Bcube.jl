module HelmholtzApp
using Bcube
using LinearAlgebra

function print_coefficients(label, coefficients)
    println(Core.stdout, label)
    for value in coefficients
        println(Core.stdout, value)
    end
end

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

function homogeneous_matrices(mesh, n, boundary)
    A, B, U, V = helmholtz_matrices(mesh, Dict(boundary => 0.0))
    Bcube.apply_homogeneous_dirichlet_to_matrix!((A, B), U, V, mesh; diag_values = (1.0, 0.0))
    @assert issymmetric(A) && issymmetric(B)
    @assert count(iszero, diag(B)) == n
    return A, B
end

function boundary_value(constant, spatial_factor, time_factor)
    return t -> PhysicalFunction(x -> constant + spatial_factor * x[2] + time_factor * t)
end

function nonhomogeneous_system(mesh, n)
    west = boundary_value(2.0, 0.0, 0.0)
    east = boundary_value(3.0, 1.0, 1.0)
    A, B, U, V = helmholtz_matrices(mesh, Dict("xmin" => west, "xmax" => east))
    Bcube.apply_dirichlet_to_matrix!((A, B), U, V, mesh; diag_values = (1.0, 0.0))
    rhs = zeros(get_ndofs(U))
    Bcube.apply_dirichlet_to_vector!(rhs, U, V, mesh, 0.5)
    @assert count(iszero, diag(B)) == 2 * n
    @assert count(==(2.0), rhs) == n
    @assert count(value -> 3.5 ≤ value ≤ 4.5, rhs) == n
    @assert count(iszero, rhs) == n * (n - 2)
    return A, B, rhs
end

function @main(args::Vector{String})
    n = isempty(args) ? 21 : parse(Int, args[1])
    mesh = rectangle_mesh(n, n)
    case = length(args) < 2 ? "xmin" : args[2]
    if case == "--nonhomogeneous"
        A, B, rhs = nonhomogeneous_system(mesh, n)
        print_coefficients("Stiffness matrix", Matrix(A))
        print_coefficients("Mass matrix", Matrix(B))
        print_coefficients("Right-hand side", rhs)
        return 0
    end
    A, B = homogeneous_matrices(mesh, n, case)
    print_coefficients("Stiffness matrix", Matrix(A))
    print_coefficients("Mass matrix", Matrix(B))
    return 0
end
end
