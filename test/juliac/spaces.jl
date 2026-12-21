include("fixtures.jl")
include("report.jl")

"""
    check_numbering(label, trial, cell_sizes, ndofs)

Report the local-to-global maps and check that they cover the global DOFs.
"""
function check_numbering(label, trial, cell_sizes, ndofs)
    test = TestFESpace(trial)
    @assert get_ndofs(trial) == get_ndofs(test) == ndofs
    assigned = falses(ndofs)
    dof_handler = Bcube.get_dhl(trial)
    for (cell, size) in enumerate(cell_sizes)
        dofs = Bcube.get_dof(dof_handler, cell, 1)
        @assert length(dofs) == size
        for dof in dofs
            assigned[dof] = true
        end
        report(label * " " * string(cell), dofs)
    end
    @assert all(assigned)
end

function @main(args::Vector{String})
    rectangle = small_rectangle()
    boundary_data = Dict("West" => 2.0, "East" => 5.0)
    continuous = TrialFESpace(FunctionSpace(:Lagrange, 1), rectangle, boundary_data)
    @assert Bcube.is_continuous(continuous)
    check_numbering("continuous rectangle", continuous, (4, 4, 4, 4), 9)
    names = Bcube.get_dirichlet_boundary_tags(continuous)
    @assert names == Bcube.get_dirichlet_boundary_tags(TestFESpace(continuous))
    @assert length(names) == 2
    @assert Bcube.get_dirichlet_values(continuous, "West") ===
            Bcube.dirichlet_time_function(2.0)
    @assert Bcube.get_dirichlet_values(continuous, "East") ===
            Bcube.dirichlet_time_function(5.0)

    discontinuous = discontinuous_space(rectangle)
    @assert Bcube.is_discontinuous(discontinuous)
    @assert isempty(Bcube.get_dirichlet_boundary_tags(discontinuous))
    check_numbering("discontinuous rectangle", discontinuous, (4, 4, 4, 4), 16)

    hybrid = continuous_space(Bcube.basic_mesh())
    check_numbering("continuous hybrid", hybrid, (4, 4, 3), 7)
    dof_handler = Bcube.get_dhl(hybrid)
    quad_dofs = Bcube.get_dof(dof_handler, 2, 1)
    tri_dofs = Bcube.get_dof(dof_handler, 3, 1)
    @assert count(dof -> dof in tri_dofs, quad_dofs) == 2
    return 0
end
