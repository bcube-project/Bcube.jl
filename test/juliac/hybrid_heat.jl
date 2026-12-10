include("fixtures.jl")
include("report.jl")

using LinearAlgebra: ⋅

"""
    initialize_temperature!(values, U, domain, subdomain)

Assign the physical field x + y to the temperature DOFs of this group.
"""
function initialize_temperature!(values, U, domain, subdomain)
    dofs = Bcube.get_dhl(U)
    fs = Bcube.get_function_space(U)
    for cell in Bcube.SubDomainIterator(domain, subdomain)
        cell_type = Bcube.celltype(cell)
        for (i, ξ) in enumerate(Bcube.get_coords(fs, Bcube.shape(cell_type)))
            x = Bcube.mapping(cell_type, Bcube.nodes(cell), ξ)
            values[Bcube.get_dof(dofs, Bcube.cellindex(cell), 1, i)] = x[1] + x[2]
        end
    end
end

function @main(args::Vector{String})
    mesh = Bcube.basic_mesh()
    U = continuous_space(mesh)
    V = TestFESpace(U)
    domain = CellDomain(mesh)
    measure = Measure(domain, Quadrature(3))
    mass(u, v) = ∫(u ⋅ v)measure
    diffusion(u, v) = ∫(∇(u) ⋅ ∇(v))measure
    M = assemble_bilinear(mass, U, V)
    K = assemble_bilinear(diffusion, U, V)

    values = zeros(get_ndofs(U))
    for subdomain in Bcube.get_subdomains(domain)
        initialize_temperature!(values, U, domain, subdomain)
    end
    lumped_mass = M * ones(length(values))
    residual = K * values
    @assert size(M) == size(K) == (7, 7)
    @assert isapprox(sum(lumped_mass), 2.5; atol = 1e-12)
    @assert all(>(0), lumped_mass)
    @assert isapprox(sum(residual), 0.0; atol = 1e-12)
    @assert any(!iszero, residual)
    report("mass", Matrix(M))
    report("diffusion", Matrix(K))
    report("temperature", values)
    report("diffusion residual", residual)
    return 0
end
