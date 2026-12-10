using Bcube
using HelmholtzApp
using LinearAlgebra

function @main(args::Vector{String})
    n = isempty(args) ? 4 : parse(Int, args[1])
    mesh = rectangle_mesh(n, n)
    stiffness, mass = HelmholtzApp.homogeneous_matrices(mesh, n, "xmin")

    # Constrained rows have zero mass. Work on the free degrees of freedom
    # so the generalized eigenproblem has a positive-definite mass matrix.
    free_dofs = findall(!iszero, diag(mass))
    stiffness_free = Symmetric(Matrix(stiffness)[free_dofs, free_dofs])
    mass_free = Symmetric(Matrix(mass)[free_dofs, free_dofs])
    values = eigvals(stiffness_free, mass_free)
    @assert length(values) == n * (n - 1) && all(>(0), values)
    HelmholtzApp.print_coefficients("Eigenvalues", values)
    return 0
end
