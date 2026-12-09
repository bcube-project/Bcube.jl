module FESpaceCheck

using Bcube

function check_linear_transport()
    mesh = rectangle_mesh(3, 3)
    trial = TrialFESpace(FunctionSpace(:Taylor, 0), mesh, :discontinuous)
    test = TestFESpace(trial)

    @assert Bcube.is_discontinuous(trial)
    @assert get_ndofs(trial) == get_ndofs(test) == ncells(mesh) == 4
    @assert isempty(Bcube.get_dirichlet_boundary_tags(test))
    @assert isempty(Bcube.get_dirichlet_values(trial))
end

function check_helmholtz_spaces(mesh, function_space, boundary_data)
    trial = TrialFESpace(function_space, mesh, boundary_data)
    test = TestFESpace(trial)
    names = Bcube.get_dirichlet_boundary_tags(trial)

    @assert get_ndofs(trial) == get_ndofs(test) == 9
    @assert names isa Vector{Bcube.BoundaryName}
    @assert names == Bcube.get_dirichlet_boundary_tags(test)
    @assert length(names) == length(Bcube.get_dirichlet_values(trial)) == 2
    return trial
end

function check_helmholtz(west, east, amplitude)
    mesh = rectangle_mesh(3, 3; bnd_names = (west, east, "South", "North"))
    function_space = FunctionSpace(:Lagrange, 1)

    constant_trial = check_helmholtz_spaces(mesh, function_space, Dict(west => 2.0, east => 5.0))
    west_constant = Bcube.get_dirichlet_values(constant_trial, west)
    @assert west_constant === Bcube.dirichlet_time_function(2.0)
    @assert Bcube.get_dirichlet_values(constant_trial, east) === Bcube.dirichlet_time_function(5.0)

    time_function = t -> PhysicalFunction(x -> amplitude * t)
    # Insert separately so JuliaC sees the concrete value type of each insertion.
    mixed_data = Dict{String, Any}()
    mixed_data[east] = time_function
    mixed_data[west] = 2.0
    mixed_trial = check_helmholtz_spaces(mesh, function_space, mixed_data)
    east_function = Bcube.get_dirichlet_values(mixed_trial, east)
    west_function = Bcube.get_dirichlet_values(mixed_trial, west)
    @assert east_function === time_function
    @assert west_function === west_constant
end

function check_hybrid_heat()
    mesh = Bcube.basic_mesh()
    # Continuous temperature space for heat diffusion with zero boundary flux.
    trial = TrialFESpace(FunctionSpace(:Lagrange, 1), mesh)
    test = TestFESpace(trial)
    dofs = Bcube.get_dhl(trial)

    @assert Bcube.cells(mesh) == [Bcube.Quad4_t(), Bcube.Quad4_t(), Bcube.Tri3_t()]
    @assert Bcube.is_continuous(trial)
    @assert get_ndofs(trial) == get_ndofs(test) == 7
    @assert isempty(Bcube.get_dirichlet_boundary_tags(test))

    quad_dofs = Bcube.get_dof(dofs, 2, 1)
    tri_dofs = Bcube.get_dof(dofs, 3, 1)
    @assert length(quad_dofs) == 4 && length(tri_dofs) == 3
    # The second quadrangle and the triangle share the edge between nodes 3 and 7.
    @assert count(dof -> dof in tri_dofs, quad_dofs) == 2
end

function @main(args::Vector{String})
    length(args) == 3 || error("Expected the west and east boundary names and a temperature amplitude")
    check_linear_transport()
    check_helmholtz(args[1], args[2], parse(Float64, args[3]))
    check_hybrid_heat()
    println(Core.stdout, "LinearTransport, Helmholtz and HybridHeat spaces OK")
    return 0
end

end
