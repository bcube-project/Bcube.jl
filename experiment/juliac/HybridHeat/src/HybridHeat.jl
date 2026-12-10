module HybridHeat

using Bcube
using LinearAlgebra: ⋅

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

function solve()
    mesh = Bcube.basic_mesh()
    U = TrialFESpace(FunctionSpace(:Lagrange, 1), mesh)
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
    # Forward Euler with row-sum mass lumping and zero flux on the boundary.
    lumped_mass = M * ones(length(values))
    for _ in 1:5
        values = values - 0.02 * (K * values) ./ lumped_mass
    end
    return M, K, values
end

function print_values(label, values)
    println(Core.stdout, label)
    for value in values
        println(Core.stdout, value)
    end
end

function @main(args::Vector{String})
    M, K, temperature = solve()
    print_values("Mass matrix (columns)", Matrix(M))
    print_values("Diffusion matrix (columns)", Matrix(K))
    print_values("Final temperature", temperature)
    return 0
end

end
