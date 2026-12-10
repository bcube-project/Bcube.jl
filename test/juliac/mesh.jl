include("fixtures.jl")
include("report.jl")

function @main(args::Vector{String})
    mesh = small_rectangle()
    cell_to_node = Bcube.connectivities_indices(mesh, :c2n)
    face_to_node = Bcube.connectivities_indices(mesh, :f2n)
    face_to_cell = Bcube.connectivities_indices(mesh, :f2c)
    @assert nnodes(mesh) == 9 && ncells(mesh) == 4 && Bcube.nboundaries(mesh) == 4
    @assert length(Bcube.inner_faces(mesh)) == 4
    @assert length(Bcube.outer_faces(mesh)) == 8

    expected_cells = ((1, 2, 5, 4), (2, 3, 6, 5), (4, 5, 8, 7), (5, 6, 9, 8))
    for (cell, expected_nodes) in enumerate(expected_cells)
        @assert cell_to_node[cell] == collect(expected_nodes)
        report("cell " * string(cell), cell_to_node[cell])
    end
    for face in 1:12
        @assert length(face_to_node[face]) == 2
        @assert length(face_to_cell[face]) == (face in Bcube.inner_faces(mesh) ? 2 : 1)
        report("face nodes " * string(face), face_to_node[face])
        report("face cells " * string(face), face_to_cell[face])
    end
    boundary_nodes = (
        ("West", (1, 4, 7)),
        ("East", (3, 6, 9)),
        ("South", (1, 2, 3)),
        ("North", (7, 8, 9)),
    )
    for (name, expected_nodes) in boundary_nodes
        @assert Bcube.boundary_index(mesh, name; required = true) > 0
        faces = Bcube.boundary_faces(mesh, name)
        @assert length(faces) == 2 && all(face -> face in Bcube.outer_faces(mesh), faces)
        for face in faces, node in face_to_node[face]
            @assert node in expected_nodes
        end
        report(name, faces)
    end
    return 0
end
