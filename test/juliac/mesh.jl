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

    # Check the face numbering and adjacency of two first-order cell types.
    mixed = small_mixed_mesh()
    mixed_c2f = Bcube.connectivities_indices(mixed, :c2f)
    mixed_f2n = Bcube.connectivities_indices(mixed, :f2n)
    mixed_f2c = Bcube.connectivities_indices(mixed, :f2c)
    @assert ncells(mixed) == 2 && Bcube.nfaces(mixed) == 6
    @assert mixed_c2f[1] == [1, 2, 3, 4] && mixed_c2f[2] == [5, 6, 2]
    @assert mixed_f2c[2] == [1, 2]
    for face in 1:6
        report("mixed face nodes " * string(face), mixed_f2n[face])
        report("mixed face cells " * string(face), mixed_f2c[face])
    end

    quadratic = small_quadratic_mixed_mesh()
    quadratic_f2n = Bcube.connectivities_indices(quadratic, :f2n)
    quadratic_f2c = Bcube.connectivities_indices(quadratic, :f2c)
    @assert Bcube.nfaces(quadratic) == 6
    @assert quadratic_f2n[2] == [2, 3, 7] && quadratic_f2c[2] == [1, 2]
    for face in 1:6
        @assert length(quadratic_f2n[face]) == 3
        report("quadratic face nodes " * string(face), quadratic_f2n[face])
    end
    report("quadratic shared face cells", quadratic_f2c[2])

    # The first-order pyramid and tetrahedron meet at a triangular face.
    arity = mixed_arity_mesh()
    arity_f2n = Bcube.connectivities_indices(arity, :f2n)
    arity_f2c = Bcube.connectivities_indices(arity, :f2c)
    @assert ncells(arity) == 2 && Bcube.nfaces(arity) == 8
    @assert length(arity_f2n[1]) == 4
    @assert arity_f2n[2] == [1, 2, 5] && arity_f2c[2] == [1, 2]
    for face in 1:8
        report("mixed arity face nodes " * string(face), arity_f2n[face])
    end
    report("mixed arity shared face cells", arity_f2c[2])
    return 0
end
