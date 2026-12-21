@testset "PointFinder" begin
    # `PointFinder` makes no assumption on the compared types (`== missing` returns `missing`),
    # so the results are compared with `isequal`.
    @testset "find_cell_index" begin
        mesh = rectangle_mesh(4, 3)
        pf = Bcube.PointFinder(mesh)

        # A point inside a cell is located in this cell. On this picked mesh, the
        # two points below respectively lie in the second (bottom-left) and in
        # the fifth (bottom-right) cells.
        @test isequal(Bcube.find_cell_index(pf, [0.5, 1.0 / 3.0]), 2)
        @test isequal(Bcube.find_cell_index(pf, SA[0.5, 2.0 / 3.0]), 5)

        # The center of a cell is always located in this cell
        for (icell, xc) in enumerate(Bcube.get_cell_centers(mesh))
            @test isequal(Bcube.find_cell_index(pf, xc), icell)
        end
    end

    @testset "point outside the mesh" begin
        mesh = rectangle_mesh(4, 3)

        # Strict strategy : a point outside the mesh belongs to no cell
        pf_strict = Bcube.PointFinder(mesh; strategy = Bcube.StrictPointFinderStrategy())
        @test ismissing(Bcube.find_cell_index(pf_strict, [2.0, 0.5]))
        @test ismissing(Bcube.find_cell_point(pf_strict, [2.0, 0.5]))

        # Closest strategy : a point outside the mesh falls back on the closest cell
        pf_closest = Bcube.PointFinder(mesh; strategy = Bcube.ClosestPointFinderStrategy())
        @test isequal(Bcube.find_cell_index(pf_closest, [2.0, 0.25]), 3)
    end

    @testset "find_cell_point" begin
        mesh = rectangle_mesh(4, 3)
        pf = Bcube.PointFinder(mesh)
        x = [0.5, 1.0 / 3.0]

        cpoint = Bcube.find_cell_point(pf, x)
        @test cpoint isa CellPoint
        @test get_coords(cpoint) == x
        @test cellindex(Bcube.get_cellinfo(cpoint)) == 2
    end

    @testset "interpolate_at_point" begin
        mesh = rectangle_mesh(4, 3)
        pf = Bcube.PointFinder(mesh)

        # The linear field x + 2y is exactly represented by the P1 projection
        U = TrialFESpace(FunctionSpace(:Lagrange, 1), mesh)
        u = FEFunction(U)
        f(x) = x[1] + 2x[2]
        projection_l2!(u, PhysicalFunction(f), Measure(CellDomain(mesh), 2))

        x = [0.25, 0.75]
        @test Bcube.interpolate_at_point(pf, x, u) ≈ f(x)

        # Several operators can be interpolated at once, a tuple is then returned
        u1, u2 = Bcube.interpolate_at_point(pf, x, u, 3 * u)
        @test u1 ≈ f(x)
        @test u2 ≈ 3f(x)
    end
end
