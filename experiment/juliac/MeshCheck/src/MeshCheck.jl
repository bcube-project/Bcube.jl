module MeshCheck

using Bcube
using Bcube: Mesh, cells, connectivities_indices, get_nodes, nboundaries, topodim

function rectangle_with_empty_boundary(side, empty_group)
    rectangle = rectangle_mesh(3, 3; bnd_names = (side, "East", "South", "North"))

    # Reuse the rectangle geometry with a named empty boundary group.
    bc_nodes = Dict(side => [1, 4, 7], "East" => [3, 6, 9], empty_group => Int[])
    return Mesh(
        get_nodes(rectangle),
        cells(rectangle),
        connectivities_indices(rectangle, :c2n);
        bc_nodes,
    )
end

function check_meshes(side, empty_group)
    rectangle = rectangle_with_empty_boundary(side, empty_group)
    @assert ncells(rectangle) == 4 && nboundaries(rectangle) == 3

    @assert boundary_index(rectangle, side; required = true) ==
            boundary_index(rectangle, side)
    @assert boundary_index(rectangle, Bcube.BoundaryName(side); required = true) ==
            boundary_index(rectangle, side)
    @assert length(Bcube.boundary_faces(rectangle, side)) == 2

    periodic = PeriodicBCType(Translation(Bcube.SA[-1.0, 0.0]), "East", side)
    @assert isbits(periodic)
    @assert Bcube.labels_slave(periodic) == (Bcube.BoundaryName(side),)

    legacy_rectangle = Mesh(
        get_nodes(rectangle),
        cells(rectangle),
        connectivities_indices(rectangle, :c2n);
        bc_names = Dict(-4 => side, 17 => "East", 91 => empty_group),
        bc_nodes = Dict(-4 => [1, 4, 7], 17 => [3, 6, 9]),
    )
    @assert ncells(legacy_rectangle) == 4 && nboundaries(legacy_rectangle) == 3

    circle = circle_mesh(8)
    @assert ncells(circle) == 8 && topodim(circle) == 1
    @assert nboundaries(circle) == 0

    hybrid = Bcube.basic_mesh()
    @assert ncells(hybrid) == 3 && topodim(hybrid) == 2
    @assert cells(hybrid) == [Bcube.Quad4_t(), Bcube.Quad4_t(), Bcube.Tri3_t()]
    return nothing
end

function @main(args::Vector{String})
    length(args) == 2 || error("Expected the names of the west side and the empty group")
    check_meshes(args[1], args[2])
    println(Core.stdout, "Rectangle, circle and hybrid mesh OK")
    return 0
end

end
