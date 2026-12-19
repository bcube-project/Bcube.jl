@testset "mesh" begin
    m = basic_mesh()

    @testset "Face construction" begin
        tetrahedron = Tetra10_t()
        tetrahedron_coordinates = (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.5, 0.0, 0.0),
            (0.5, 0.5, 0.0),
            (0.0, 0.5, 0.0),
            (0.0, 0.0, 0.5),
            (0.5, 0.0, 0.5),
            (0.0, 0.5, 0.5),
        )
        tetrahedron_nodes = [Node(coordinates) for coordinates in tetrahedron_coordinates]
        quadratic_mesh =
            Mesh(tetrahedron_nodes, [tetrahedron], Connectivity([10], collect(1:10)))
        expected_faces = (
            (1, 3, 2, 7, 6, 5),
            (1, 2, 4, 5, 9, 8),
            (2, 3, 4, 6, 10, 9),
            (3, 1, 4, 7, 8, 10),
        )
        @test faces(quadratic_mesh) == fill(Tri6_t(), 4)
        @test connectivities_indices(quadratic_mesh, :c2f)[1] == [1, 2, 3, 4]
        for (face, expected_nodes) in enumerate(expected_faces)
            @test connectivities_indices(quadratic_mesh, :f2n)[face] ==
                  collect(expected_nodes)
        end
    end

    @test topodim(m) === 2
    @test spacedim(m) === 2
    @test topodim(m, :cell) === 2
    @test topodim(m, :face) === 1
    @test topodim(m, :edge) === 1
    @test topodim(m, :node) === 0
    @test topodim(m, :vertex) === 0

    @test get_nodes(m)[6] == get_nodes(m, 6)
    @test get_nodes(m, 7) == Node([2.0, 0.0])

    @test connectivities_indices(m, :c2n) == indices(connectivities(m, :c2n))

    #test iterator
    c2n = indices(connectivities(m, :c2n))
    c = cells(m)
    for (i, (_c, _c2n)) in enumerate(zip(c, c2n))
        i == 1 ? (@test (i, _c, _c2n) == (1, Quad4_t(), [1, 2, 6, 5])) : nothing
        i == 2 ? (@test (i, _c, _c2n) == (2, Quad4_t(), [2, 3, 7, 6])) : nothing
        i == 3 ? (@test (i, _c, _c2n) == (3, Tri3_t(), [3, 4, 7])) : nothing
    end

    #test get_coords
    @test get_coords.(get_nodes(m, c2n[2])) ==
          [[1.0, 1.0], [2.0, 1.0], [2.0, 0.0], [1.0, 0.0]]

    # test cell->face connectivities
    c2f = indices(connectivities(m, :c2f))
    @test from(connectivities(m, :c2f)) === :cell
    @test to(connectivities(m, :c2f)) === :face
    @test by(connectivities(m, :c2f)) === nothing
    @test nlayers(connectivities(m, :c2f)) === nothing
    @test c2f[1] == [1, 2, 3, 4] && c2f[2] == [5, 6, 7, 2] && c2f[3] == [8, 9, 6]

    # test face->cell connectivities
    f2c = indices(connectivities(m, :f2c))
    @test from(connectivities(m, :f2c)) === :face
    @test to(connectivities(m, :f2c)) === :cell
    @test by(connectivities(m, :f2c)) === nothing
    @test nlayers(connectivities(m, :f2c)) === nothing
    @test f2c[1] == [1] &&
          f2c[2] == [1, 2] &&
          f2c[3] == [1] &&
          f2c[4] == [1] &&
          f2c[5] == [2] &&
          f2c[6] == [2, 3] &&
          f2c[7] == [2] &&
          f2c[8] == [3] &&
          f2c[9] == [3]

    # test face->node connectivities
    f2n = indices(connectivities(m, :f2n))
    @test from(connectivities(m, :f2n)) === :face
    @test to(connectivities(m, :f2n)) === :node
    @test by(connectivities(m, :f2n)) === nothing
    @test nlayers(connectivities(m, :f2n)) === nothing

    @test f2n[1] == [1, 2] &&
          f2n[2] == [2, 6] &&
          f2n[3] == [6, 5] &&
          f2n[4] == [5, 1] &&
          f2n[5] == [2, 3] &&
          f2n[6] == [3, 7] &&
          f2n[7] == [7, 6] &&
          f2n[8] == [3, 4] &&
          f2n[9] == [4, 7]

    f = faces(m)
    @test all([typeof(x) === Bar2_t for x in f])

    # test face orientation
    @test oriented_cell_side(c[1], c2n[1], f2n[2]) === 2   # low-level interface
    @test oriented_cell_side(c[2], c2n[2], f2n[2]) === -4
    @test oriented_cell_side(m, 1, 2) === 2                # high-level interface
    @test oriented_cell_side(m, 1, 2) === 2
    @test oriented_cell_side(m, 1, 9) === 0

    # Inner and outer faces
    @test inner_faces(m) == [2, 6]
    @test outer_faces(m) == [1, 3, 4, 5, 7, 8, 9]

    c2c = connectivity_cell2cell_by_faces(m)
    @test c2c[1] == [2] && c2c[2] == [1, 3] && c2c[3] == [2]

    # Test connectivity cell2cell by nodes
    # Checked using `Set` because order is not relevant
    mesh = rectangle_mesh(4, 4)
    c2c = connectivity_cell2cell_by_nodes(mesh)
    @test Set(c2c[1]) == Set([4, 2, 5])
    @test Set(c2c[2]) == Set([1, 4, 5, 3, 6])
    @test Set(c2c[3]) == Set([6, 2, 5])
    @test Set(c2c[4]) == Set([1, 2, 5, 7, 8])
    @test Set(c2c[5]) == Set([1, 2, 4, 6, 8, 9, 3, 7])
    @test Set(c2c[6]) == Set([9, 3, 5, 8, 2])
    @test Set(c2c[7]) == Set([4, 8, 5])
    @test Set(c2c[8]) == Set([5, 6, 9, 7, 4])
    @test Set(c2c[9]) == Set([6, 5, 8])

    # Reading a mesh containing a bc without nodes
    # (for instance, a mesh that has been partitioned by gmsh)
    nodes = [Bcube.Node([0.0]), Bcube.Node([1.0])]
    celltypes = [Bcube.Bar2_t()]
    cell2node = Bcube.Connectivity([2], [1, 2])
    bc_nodes = Dict("xmin" => [1], "xmax" => [2], "EMPTY_BC" => Int[])
    mesh = Bcube.Mesh(nodes, celltypes, cell2node; bc_nodes)
    empty_position = boundary_index(mesh, "EMPTY_BC")
    @test empty_position == 1
    @test boundary_names(mesh) == ("EMPTY_BC", "xmax", "xmin")
    @test Bcube.boundary_names(mesh, empty_position) == "EMPTY_BC"
    @test Bcube.boundary_nodes(mesh, "EMPTY_BC") == Int[]
    @test Bcube.boundary_faces(mesh, "EMPTY_BC") == Int[]
    @test Bcube.boundary_faces(mesh)[empty_position] == Int[]
    @test boundary_index(mesh, "unknown") === nothing
    @test boundary_index(mesh, "EMPTY_BC"; required = true) == empty_position
    @test boundary_index(mesh, Bcube.BoundaryName("EMPTY_BC"); required = true) ==
          empty_position
    @test_throws KeyError boundary_index(mesh, "unknown"; required = true)
    @test_throws KeyError boundary_index(
        mesh,
        Bcube.BoundaryName("unknown");
        required = true,
    )
    @test_throws KeyError boundary_index(mesh, "xmin\0"; required = true)
    @test_throws KeyError Bcube.boundary_faces(mesh, "unknown")
    @test_throws ArgumentError Bcube.Mesh(
        nodes,
        celltypes,
        cell2node;
        bc_nodes = Dict("xmin\0" => [1]),
    )

    @test_throws ArgumentError Bcube.Mesh(
        nodes,
        celltypes,
        cell2node;
        bc_nodes = Dict(repeat("é", 17) => [1]),
    )
    @test boundary_index(mesh, repeat("é", 17)) === nothing
    @test boundary_index(mesh, "xmin\0") === nothing
    bc_faces = Dict("given" => [2], "empty_faces" => Int[])
    with_faces = Bcube.Mesh(nodes, celltypes, cell2node; bc_faces)
    @test boundary_names(with_faces) == ("empty_faces", "given")
    @test boundary_faces(with_faces, "given") == [2]
    @test isempty(boundary_nodes(with_faces, "given"))
    @test isempty(boundary_faces(with_faces, "empty_faces"))

    calculated = Bcube.Mesh(nodes, celltypes, cell2node; bc_nodes, bc_faces)
    @test boundary_names(calculated) == ("EMPTY_BC", "empty_faces", "given", "xmax", "xmin")
    @test isempty(boundary_faces(calculated, "given"))
    @test length(boundary_faces(calculated, "xmin")) == 1
    @test_throws AssertionError Bcube.Mesh(
        nodes,
        celltypes,
        cell2node;
        bc_nodes,
        bc_faces,
        buildboundaryfaces = true,
    )

    legacy_names = Dict(-4 => "xmin", 17 => "xmax", 91 => "EMPTY_BC")
    legacy = Bcube.Mesh(
        nodes,
        celltypes,
        cell2node;
        bc_names = legacy_names,
        bc_nodes = Dict(-4 => [1], 17 => [2]),
        buildboundaryfaces = true,
    )
    @test boundary_names(legacy) == boundary_names(mesh)
    @test boundary_nodes(legacy, "xmin") == boundary_nodes(mesh, "xmin")
    @test isempty(boundary_faces(legacy, "EMPTY_BC"))
    legacy_faces = Bcube.Mesh(
        nodes,
        celltypes,
        cell2node;
        bc_names = Dict(17 => "given", 91 => "empty_faces"),
        bc_faces = Dict(17 => [2]),
    )
    @test boundary_names(legacy_faces) == boundary_names(with_faces)
    @test boundary_faces(legacy_faces, "given") == [2]

    without_faces = Bcube.Mesh(nodes, celltypes, cell2node; buildfaces = false)
    @test !Bcube.has_faces(without_faces)
    @test isempty(boundary_names(without_faces))
    @test isempty(boundary_faces(without_faces))

    moved = Bcube.translate(mesh, [3.0])
    @test boundary_names(moved) == boundary_names(mesh)
    @test boundary_nodes(mesh) === mesh.bc_nodes
    @test boundary_faces(mesh) === mesh.bc_faces
    for position in 1:nboundaries(mesh)
        @test boundary_nodes(moved, position) == boundary_nodes(mesh, position)
        @test boundary_faces(moved, position) == boundary_faces(mesh, position)
    end
    @test Bcube.get_coords(first(get_nodes(moved))) == [3.0]
    @test Bcube.get_coords(first(get_nodes(mesh))) == [0.0]
end
