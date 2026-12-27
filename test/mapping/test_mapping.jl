@testset "mapping" begin

    # bmxam: For Jacobians we should have two type of tests : one using 'rand' checking analytical formulae,
    # and another one using "known" cells (for instance Square of side 2) and checking "expected" value:
    # "I known the area of a Square of side 2 is 4". I don't feel like writing the second type of tests right now
    @testset "one cell mesh" begin
        icell = 1
        tol = 1e-15

        # Line order 1
        xmin = -(1.0 + rand())
        xmax = 1.0 + rand()
        mesh = one_cell_mesh(:line; xmin, xmax, order = 1)
        c2n = connectivities_indices(mesh, :c2n)
        ctype = cells(mesh)[icell]
        cnodes = get_nodes(mesh, c2n[icell])
        @test isapprox_arrays(mapping(ctype, cnodes, [-1.0]), [xmin]; rtol = tol)
        @test isapprox_arrays(mapping(ctype, cnodes, [1.0]), [xmax]; rtol = tol)
        @test isapprox_arrays(
            mapping_jacobian(ctype, cnodes, rand(1)),
            @SVector[(xmax - xmin) / 2.0];
            rtol = tol,
        )
        @test isapprox(
            mapping_det_jacobian(ctype, cnodes, rand(1)),
            (xmax - xmin) / 2.0,
            rtol = tol,
        )
        @test isapprox_arrays(mapping_inv(ctype, cnodes, xmin), SA[-1.0], rtol = tol)
        @test isapprox_arrays(mapping_inv(ctype, cnodes, xmax), SA[1.0], rtol = tol)

        # Line order 2 -> no mapping yet, uncomment when mapping is available
        #mesh = scale(one_cell_mesh(:line; order = 2), rand())
        #c2n = connectivities_indices(mesh,:c2n)
        #ct = cells(mesh)[icell]
        #n = get_nodes(mesh, c2n[icell])
        #@test mapping(n, ct, [-1.]) == get_coords(n[1])
        #@test mapping(n, ct, [ 1.]) == get_coords(n[2])
        #@test mapping(n, ct, [ 0.]) == get_coords(n[3])

        # Triangle order 1
        xmin, ymin = -rand(2)
        xmax, ymax = rand(2)
        mesh = one_cell_mesh(:triangle; xmin, xmax, ymin, ymax, order = 1)
        c2n = connectivities_indices(mesh, :c2n)
        ctype = cells(mesh)[icell]
        cnodes = get_nodes(mesh, c2n[icell])
        x1 = [xmin, ymin]
        x2 = [xmax, ymin]
        x3 = [xmin, ymax]
        @test isapprox(mapping(ctype, cnodes, [0.0, 0.0]), x1, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [1.0, 0.0]), x2, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [0.0, 1.0]), x3, rtol = eps())
        @test isapprox_arrays(
            mapping_jacobian(ctype, cnodes, rand(2)),
            SA[
                (xmax-xmin) 0.0
                0.0 (ymax-ymin)
            ],
        )
        @test isapprox(
            mapping_det_jacobian(ctype, cnodes, rand(2)),
            (xmax - xmin) * (ymax - ymin),
            rtol = eps(),
        )
        @test isapprox_arrays(mapping_inv(ctype, cnodes, x1), SA[0.0, 0.0]; rtol = tol)
        @test isapprox_arrays(mapping_inv(ctype, cnodes, x2), SA[1.0, 0.0]; rtol = tol)
        @test isapprox_arrays(mapping_inv(ctype, cnodes, x3), SA[0.0, 1.0]; rtol = tol)

        # Triangle order 2
        xmin, ymin = -rand(2)
        xmax, ymax = rand(2)
        mesh = one_cell_mesh(:triangle; xmin, xmax, ymin, ymax, order = 2)
        c2n = connectivities_indices(mesh, :c2n)
        ctype = cells(mesh)[icell]
        cnodes = get_nodes(mesh, c2n[icell])
        x1 = [xmin, ymin]
        x2 = [xmax, ymin]
        x3 = [xmin, ymax]
        x4 = (x1 + x2) / 2
        x5 = (x2 + x3) / 2
        x6 = (x3 + x1) / 2
        @test isapprox(mapping(ctype, cnodes, [0.0, 0.0]), x1, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [1.0, 0.0]), x2, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [0.0, 1.0]), x3, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [0.5, 0.0]), x4, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [0.5, 0.5]), x5, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [0.0, 0.5]), x6, rtol = eps())
        @test isapprox(
            mapping_det_jacobian(ctype, cnodes, rand(2)),
            (xmax - xmin) * (ymax - ymin),
        )

        # Quad order 1
        xmin, ymin = -rand(2)
        xmax, ymax = rand(2)
        mesh = one_cell_mesh(:quad; xmin, xmax, ymin, ymax, order = 1)
        c2n = connectivities_indices(mesh, :c2n)
        ctype = cells(mesh)[icell]
        cnodes = get_nodes(mesh, c2n[icell])
        x1 = [xmin, ymin]
        x2 = [xmax, ymin]
        x3 = [xmax, ymax]
        x4 = [xmin, ymax]
        @test isapprox(mapping(ctype, cnodes, [-1.0, -1.0]), x1, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [1.0, -1.0]), x2, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [1.0, 1.0]), x3, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [-1.0, 1.0]), x4, rtol = eps())
        @test isapprox(
            mapping_jacobian(ctype, cnodes, rand(2)),
            SA[
                (xmax-xmin) 0.0
                0.0 (ymax-ymin)
            ] / 2.0,
        )
        @test isapprox(
            mapping_det_jacobian(ctype, cnodes, rand(2)),
            (xmax - xmin) * (ymax - ymin) / 4.0,
            rtol = tol,
        )
        @test isapprox_arrays(mapping_inv(ctype, cnodes, x1), SA[-1.0, -1.0]; rtol = tol)
        @test isapprox_arrays(mapping_inv(ctype, cnodes, x2), SA[1.0, -1.0]; rtol = tol)
        @test isapprox_arrays(mapping_inv(ctype, cnodes, x3), SA[1.0, 1.0]; rtol = tol)
        @test isapprox_arrays(mapping_inv(ctype, cnodes, x4), SA[-1.0, 1.0]; rtol = tol)
        J = ForwardDiff.jacobian(y -> Bcube.mapping_inv(ctype, cnodes, y), x1)
        Δ = (xmin - xmax) * (ymax - ymin)
        @test J[1, 1] ≈ -2 * (ymax - ymin) / Δ
        @test J[2, 2] ≈ 2 * (xmin - xmax) / Δ

        θ = π / 5
        s = 3
        t = SA[-1, 2]
        R(θ) = SA[cos(θ) -sin(θ); sin(θ) cos(θ)]
        mesh = one_cell_mesh(:quad)
        mesh = transform(mesh, x -> R(θ) * (s .* x .+ t)) # scale, translate and rotate
        c = CellInfo(mesh, 1)
        cnodes = nodes(c)
        ctype = celltype(c)
        @test all(mapping_jacobian_inv(ctype, cnodes, SA[0.0, 0.0]) .≈ R(-θ) ./ s)

        # Quad order 2
        xmin, ymin = -rand(2)
        xmax, ymax = rand(2)
        mesh = one_cell_mesh(:quad; xmin, xmax, ymin, ymax, order = 2)
        c2n = connectivities_indices(mesh, :c2n)
        ctype = cells(mesh)[icell]
        cnodes = get_nodes(mesh, c2n[icell])
        x1 = [xmin, ymin]
        x2 = [xmax, ymin]
        x3 = [xmax, ymax]
        x4 = [xmin, ymax]
        x5 = (x1 + x2) / 2
        x6 = (x2 + x3) / 2
        x7 = (x3 + x4) / 2
        x8 = (x4 + x1) / 2
        x9 = [(xmin + xmax) / 2, (ymin + ymax) / 2]
        @test isapprox(mapping(ctype, cnodes, [-1.0, -1.0]), x1, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [1.0, -1.0]), x2, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [1.0, 1.0]), x3, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [-1.0, 1.0]), x4, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [0.0, -1.0]), x5, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [1.0, 0.0]), x6, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [0.0, 1.0]), x7, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [-1.0, 0.0]), x8, rtol = eps())
        @test isapprox(mapping(ctype, cnodes, [0.0, 0.0]), x9, rtol = eps())
        @test isapprox(
            mapping_det_jacobian(ctype, cnodes, rand(2)),
            (xmax - xmin) * (ymax - ymin) / 4.0,
            rtol = 1000eps(),
        )

        # Quad order 3
        xmin, ymin = -rand(2)
        xmax, ymax = rand(2)
        mesh = one_cell_mesh(:quad; xmin, xmax, ymin, ymax, order = 3)
        c2n = connectivities_indices(mesh, :c2n)
        ctype = cells(mesh)[icell]
        cnodes = get_nodes(mesh, c2n[icell])
        tol = 1e-15
        @test isapprox(mapping(ctype, cnodes, [-1.0, -1.0]), cnodes[1].x, rtol = tol)
        @test isapprox(mapping(ctype, cnodes, [1.0, -1.0]), cnodes[2].x, rtol = tol)
        @test isapprox(mapping(ctype, cnodes, [1.0, 1.0]), cnodes[3].x, rtol = tol)
        @test isapprox(mapping(ctype, cnodes, [-1.0, 1.0]), cnodes[4].x, rtol = tol)
        @test isapprox(mapping(ctype, cnodes, [-1.0 / 3.0, -1.0]), cnodes[5].x, rtol = tol)
        @test isapprox(mapping(ctype, cnodes, [1.0 / 3.0, -1.0]), cnodes[6].x, rtol = tol)
        @test isapprox(mapping(ctype, cnodes, [1.0, -1.0 / 3.0]), cnodes[7].x, rtol = tol)
        @test isapprox(mapping(ctype, cnodes, [1.0, 1.0 / 3.0]), cnodes[8].x, rtol = tol)
        @test isapprox(mapping(ctype, cnodes, [1.0 / 3, 1.0]), cnodes[9].x, rtol = tol)
        @test isapprox(mapping(ctype, cnodes, [-1.0 / 3, 1.0]), cnodes[10].x, rtol = tol)
        @test isapprox(mapping(ctype, cnodes, [-1.0, 1.0 / 3.0]), cnodes[11].x, rtol = tol)
        @test isapprox(mapping(ctype, cnodes, [-1.0, -1.0 / 3.0]), cnodes[12].x, rtol = tol)
        @test isapprox(
            mapping(ctype, cnodes, [-1.0 / 3.0, -1.0 / 3.0]),
            cnodes[13].x,
            rtol = tol,
        )
        @test isapprox(
            mapping(ctype, cnodes, [1.0 / 3.0, -1.0 / 3.0]),
            cnodes[14].x,
            rtol = tol,
        )
        @test isapprox(
            mapping(ctype, cnodes, [1.0 / 3.0, 1.0 / 3.0]),
            cnodes[15].x,
            rtol = tol,
        )
        @test isapprox(
            mapping(ctype, cnodes, [-1.0 / 3.0, 1.0 / 3.0]),
            cnodes[16].x,
            rtol = tol,
        )
        @test isapprox(
            mapping_det_jacobian(ctype, cnodes, rand(2)),
            (xmax - xmin) * (ymax - ymin) / 4.0,
            rtol = 1000eps(),
        )

        # Hexa order 1
        mesh = one_cell_mesh(
            :hexa;
            xmin = 1.0,
            xmax = 2.0,
            ymin = 1.0,
            ymax = 2.0,
            zmin = 1.0,
            zmax = 2.0,
        )
        c2n = connectivities_indices(mesh, :c2n)
        icell = 1
        ctype = cells(mesh)[icell]
        cnodes = get_nodes(mesh, c2n[icell])
        F = mapping(ctype, cnodes)
        @test isapprox_arrays(F([-1.0, -1.0, -1.0]), [1.0, 1.0, 1.0])
        @test isapprox_arrays(F([1.0, -1.0, -1.0]), [2.0, 1.0, 1.0])
        @test isapprox_arrays(F([1.0, 1.0, -1.0]), [2.0, 2.0, 1.0])
        @test isapprox_arrays(F([-1.0, 1.0, -1.0]), [1.0, 2.0, 1.0])
        @test isapprox_arrays(F([-1.0, -1.0, 1.0]), [1.0, 1.0, 2.0])
        @test isapprox_arrays(F([1.0, -1.0, 1.0]), [2.0, 1.0, 2.0])
        @test isapprox_arrays(F([1.0, 1.0, 1.0]), [2.0, 2.0, 2.0])
        @test isapprox_arrays(F([-1.0, 1.0, 1.0]), [1.0, 2.0, 2.0])

        mesh = one_cell_mesh(
            :hexa;
            xmin = -1,
            xmax = 2,
            ymin = -3,
            ymax = 4,
            zmin = -5,
            zmax = 6,
        )
        cnodes = get_nodes(mesh)
        ctype = first(Bcube.cells(mesh))
        x = [1.0, 2.0, 3.0]
        ξ = Bcube.mapping_inv(ctype, cnodes, x)
        @test norm(x - Bcube.mapping(ctype, cnodes, ξ)) < 1e-9

        # Hexa order 2
        # Very trivial test for now. To be improved.
        mesh = one_cell_mesh(
            :hexa;
            xmin = 1.0,
            xmax = 2.0,
            ymin = 1.0,
            ymax = 2.0,
            zmin = 1.0,
            zmax = 2.0,
            order = 2,
        )
        c2n = connectivities_indices(mesh, :c2n)
        icell = 1
        ctype = cells(mesh)[icell]
        cnodes = get_nodes(mesh, c2n[icell])
        F = mapping(ctype, cnodes)
        @test isapprox_arrays(F([-1.0, -1.0, -1.0]), [1.0, 1.0, 1.0])
        @test isapprox_arrays(F([1.0, -1.0, -1.0]), [2.0, 1.0, 1.0])
        @test isapprox_arrays(F([1.0, 1.0, -1.0]), [2.0, 2.0, 1.0])
        @test isapprox_arrays(F([-1.0, 1.0, -1.0]), [1.0, 2.0, 1.0])
        @test isapprox_arrays(F([-1.0, -1.0, 1.0]), [1.0, 1.0, 2.0])
        @test isapprox_arrays(F([1.0, -1.0, 1.0]), [2.0, 1.0, 2.0])
        @test isapprox_arrays(F([1.0, 1.0, 1.0]), [2.0, 2.0, 2.0])
        @test isapprox_arrays(F([-1.0, 1.0, 1.0]), [1.0, 2.0, 2.0])

        # Penta6
        mesh = one_cell_mesh(
            :penta;
            xmin = 1.0,
            xmax = 2.0,
            ymin = 1.0,
            ymax = 2.0,
            zmin = 1.0,
            zmax = 2.0,
        )
        c2n = connectivities_indices(mesh, :c2n)
        icell = 1
        ctype = cells(mesh)[icell]
        cnodes = get_nodes(mesh, c2n[icell])
        F = mapping(ctype, cnodes)
        @test isapprox_arrays(F([0.0, 0.0, -1.0]), [1.0, 1.0, 1.0])
        @test isapprox_arrays(F([1.0, 0.0, -1.0]), [2.0, 1.0, 1.0])
        @test isapprox_arrays(F([0.0, 1.0, -1.0]), [1.0, 2.0, 1.0])
        @test isapprox_arrays(F([0.0, 0.0, 1.0]), [1.0, 1.0, 2.0])
        @test isapprox_arrays(F([1.0, 0.0, 1.0]), [2.0, 1.0, 2.0])
        @test isapprox_arrays(F([0.0, 1.0, 1.0]), [1.0, 2.0, 2.0])

        # Pyra5
        mesh = one_cell_mesh(
            :pyra;
            xmin = 1.0,
            xmax = 2.0,
            ymin = 1.0,
            ymax = 2.0,
            zmin = 1.0,
            zmax = 3.0,
        )
        c2n = connectivities_indices(mesh, :c2n)
        icell = 1
        ctype = cells(mesh)[icell]
        cnodes = get_nodes(mesh, c2n[icell])
        F = mapping(ctype, cnodes)
        @test isapprox_arrays(F([-1.0, -1.0, 0.0]), [1.0, 1.0, 1.0])
        @test isapprox_arrays(F([1.0, -1.0, 0.0]), [2.0, 1.0, 1.0])
        @test isapprox_arrays(F([1.0, 1.0, 0.0]), [2.0, 2.0, 1.0])
        @test isapprox_arrays(F([-1.0, 1.0, 0.0]), [1.0, 2.0, 1.0])
        @test isapprox_arrays(F([0.0, 0.0, 1.0]), [1.5, 1.5, 3.0])

        # Tetra4
        @testset "tetra4" begin
            function test_mapping_inv_tetra(cnodes)
                ctype = Bcube.Tetra4_t()
                cshape = Bcube.Tetra()

                # All vertex must be mapped on their corresponding ref vertex
                for (n, ξηζ) in zip(cnodes, get_coords(cshape))
                    @test all(abs.(Bcube.mapping_inv(ctype, cnodes, n.x) - ξηζ) .< 1e-15)
                end
                # Center must stay the center
                @test all(
                    abs.(
                        Bcube.mapping_inv(ctype, cnodes, Bcube.center(ctype, cnodes)) -
                        Bcube.center(cshape),
                    ) .< 1e-15,
                )
            end

            cnodes = (
                Node([0.0, 0.0, 0.0]),
                Node([1.0, 0.0, 0.0]),
                Node([0.0, 1.0, 0.0]),
                Node([0.0, 0.0, 1.0]),
            )
            test_mapping_inv_tetra(cnodes)

            # Translate
            cnodes = map(n -> Node(n.x + [2.0, -3.0, 7.0]), cnodes)

            test_mapping_inv_tetra(cnodes)

            # Random
            cnodes = (
                Node([4.30468, 4.72917, 1.43255]),
                Node([5.32734, 6.14463, 2.15847]),
                Node([7.92359, 6.70335, 4.44187]),
                Node([0.165131, 5.84658, 9.81018]),
            )
            test_mapping_inv_tetra(cnodes)
        end

        @testset "tetra10" begin
            ctype = Tetra10_t()
            cnodes = map(
                Node,
                (
                    get_coords(Tetra())...,
                    SA[0.5, -0.125, 0.0],
                    SA[0.5, 0.5, 0.0],
                    SA[0.0, 0.5, 0.0],
                    SA[0.0, 0.0, 0.5],
                    SA[0.5, 0.0, 0.5],
                    SA[0.0, 0.5, 0.5],
                ),
            )
            ξ = SA[0.25, 0.125, 0.125]
            x = SA[0.25, 0.0625, 0.125]
            @test mapping(ctype, cnodes, ξ) ≈ x
            @test mapping_jacobian(ctype, cnodes, ξ) ≈ SA[
                1.0 0.0 0.0
                -0.125 1.125 0.125
                0.0 0.0 1.0
            ]
            @test mapping_inv(ctype, cnodes, x) ≈ ξ atol = 1e-6
        end
    end

    @testset "basic mesh" begin
        # Create mesh
        mesh = basic_mesh()

        # Get cell -> node connectivity from mesh
        c2n = connectivities_indices(mesh, :c2n)

        # Test mapping on quad '2'
        icell = 2
        cnodes = get_nodes(mesh, c2n[icell])
        ctype = cells(mesh)[icell]
        center = sum(y -> get_coords(y), cnodes) / length(cnodes)
        @test isapprox_arrays(mapping(ctype, cnodes, [-1.0, -1.0]), get_coords(cnodes[1]))
        @test isapprox_arrays(mapping(ctype, cnodes, [1.0, -1.0]), get_coords(cnodes[2]))
        @test isapprox_arrays(mapping(ctype, cnodes, [1.0, 1.0]), get_coords(cnodes[3]))
        @test isapprox_arrays(mapping(ctype, cnodes, [-1.0, 1.0]), get_coords(cnodes[4]))
        @test isapprox_arrays(mapping(ctype, cnodes, [0.0, 0.0]), center)
        @test isapprox(mapping_det_jacobian(ctype, cnodes, rand(2)), 0.25, rtol = eps())

        @test isapprox_arrays(
            mapping_inv(ctype, cnodes, get_coords(cnodes[1])),
            [-1.0, -1.0],
        )
        @test isapprox_arrays(
            mapping_inv(ctype, cnodes, get_coords(cnodes[2])),
            [1.0, -1.0],
        )
        @test isapprox_arrays(mapping_inv(ctype, cnodes, get_coords(cnodes[3])), [1.0, 1.0])
        @test isapprox_arrays(
            mapping_inv(ctype, cnodes, get_coords(cnodes[4])),
            [-1.0, 1.0],
        )
        @test isapprox_arrays(mapping_inv(ctype, cnodes, center), [0.0, 0.0])
        x = get_coords(cnodes[1])
        @test isapprox(
            mapping(ctype, cnodes, mapping_inv(ctype, cnodes, x)),
            x,
            rtol = eps(eltype(x)),
        )

        # Test mapping on triangle '3'
        icell = 3
        cnodes = get_nodes(mesh, c2n[icell])
        ctype = cells(mesh)[icell]
        center = sum(y -> get_coords(y), cnodes) / length(cnodes)
        @test isapprox_arrays(mapping(ctype, cnodes, [0.0, 0.0]), get_coords(cnodes[1]))
        @test isapprox_arrays(mapping(ctype, cnodes, [1.0, 0.0]), get_coords(cnodes[2]))
        @test isapprox_arrays(mapping(ctype, cnodes, [0.0, 1.0]), get_coords(cnodes[3]))
        @test isapprox(
            mapping(ctype, cnodes, [1 / 3, 1 / 3]),
            center,
            rtol = eps(eltype(center)),
        )
        @test isapprox(mapping_det_jacobian(ctype, cnodes, 0.0), 1.0, rtol = eps())

        @test isapprox_arrays(mapping_inv(ctype, cnodes, get_coords(cnodes[1])), [0.0, 0.0])
        @test isapprox_arrays(mapping_inv(ctype, cnodes, get_coords(cnodes[2])), [1.0, 0.0])
        @test isapprox_arrays(mapping_inv(ctype, cnodes, get_coords(cnodes[3])), [0.0, 1.0])
        @test isapprox(
            mapping_inv(ctype, cnodes, center),
            [1 / 3, 1 / 3],
            rtol = 10 * eps(eltype(x)),
        )
        x = get_coords(cnodes[1])
        @test isapprox(
            mapping(ctype, cnodes, mapping_inv(ctype, cnodes, x)),
            x,
            rtol = eps(eltype(x)),
        )
    end

    function _check_face_parametrization(mesh)
        c2n = connectivities_indices(mesh, :c2n)
        f2n = connectivities_indices(mesh, :f2n)
        f2c = connectivities_indices(mesh, :f2c)

        cellTypes = cells(mesh)
        faceTypes = faces(mesh)

        for kface in inner_faces(mesh)

            # Face nodes, type and shape
            ftype = faceTypes[kface]
            fshape = shape(ftype)
            fnodes = get_nodes(mesh, f2n[kface])
            Fface = mapping(ftype, fnodes)

            # Neighbor cell i
            i = f2c[kface][1]
            xᵢ = get_nodes(mesh, c2n[i])
            ctᵢ = cellTypes[i]
            shapeᵢ = shape(ctᵢ)
            Fᵢ = mapping(ctᵢ, xᵢ)
            sideᵢ = cell_side(ctᵢ, c2n[i], f2n[kface])
            fpᵢ = mapping_face(shapeᵢ, sideᵢ) # mapping face-ref -> cell_i-ref

            # Neighbor cell j
            j = f2c[kface][2]
            xⱼ = get_nodes(mesh, c2n[j])
            ctⱼ = cellTypes[j]
            shapeⱼ = shape(ctⱼ)
            Fⱼ = mapping(ctⱼ, xⱼ)
            sideⱼ = cell_side(ctⱼ, c2n[j], f2n[kface])
            # This part is a bit tricky : we want the face parametrization (face-ref -> cell-ref) on
            # side `j`. For this, we need to know the permutation between the vertices of `kface` and the
            # vertices of the `sideⱼ`-th face of cell `j`. However all the information we have for entities,
            # namely `fnodes` and `faces2nodes(ctⱼ, sideⱼ)` refer to the nodes, not the vertices. So we need
            # to retrieve the number of vertices of the face and then restrict the arrays to these vertices.
            # (by the way, we use that the vertices appears necessarily in first)
            # We could simplify the expressions below by introducing the notion of "vertex" in Entity, for
            # instance with `nvertices` and `faces2vertices`.
            #
            # Some additional explanations:
            # c2n[j] = global index of the nodes of cell j
            # faces2nodes(ctⱼ, sideⱼ) = local index of the nodes of face sideⱼ of cell j
            # c2n[j][faces2nodes(ctⱼ, sideⱼ)] = global index of the nodes of face sideⱼ of cell j
            # f2n[kface] = global index of the nodes of face `kface`
            # indexin(a, b) = location of elements of `a` in `b`
            nv = length(faces2nodes(shapeⱼ, sideⱼ)) # number of vertices of the face
            iglob_vertices_of_face_of_cell_j =
                [c2n[j][faces2nodes(ctⱼ, sideⱼ)[l]] for l in 1:nv]
            g2l = indexin(f2n[kface][1:nv], iglob_vertices_of_face_of_cell_j)
            fpⱼ = mapping_face(shapeⱼ, sideⱼ, g2l)

            # High-level API
            faceInfo = FaceInfo(mesh, kface)

            # Note that in the following for-loop :
            # `length(fnodes) > length(get_coords(fshape))`
            # for high-order (>1) entities. Then, high-order
            # nodes are not tested.
            # TODO : test high-order nodes (mid-face node, ...)
            for (ξface, fnode) in zip(get_coords(fshape), fnodes)
                @test isapprox(Fface(ξface), fnode.x)
                @test isapprox(Fᵢ(fpᵢ(ξface)), fnode.x)
                @test isapprox(Fⱼ(fpⱼ(ξface)), fnode.x)

                # High-level API tests
                fpt_ref = FacePoint(ξface, faceInfo, ReferenceDomain())
                fpt_phy = change_domain(fpt_ref, PhysicalDomain())

                cpt_ref_i = side_n(fpt_ref)
                cpt_ref_j = side_p(fpt_ref)

                cpt_phy_i = change_domain(cpt_ref_i, PhysicalDomain())
                cpt_phy_j = change_domain(cpt_ref_j, PhysicalDomain())

                @test isapprox(get_coords(fpt_phy), fnode.x)
                @test isapprox(get_coords(cpt_ref_i), fpᵢ(ξface))
                @test isapprox(get_coords(cpt_ref_j), fpⱼ(ξface))
                @test isapprox(get_coords(cpt_phy_i), Fᵢ(fpᵢ(ξface)))
                @test isapprox(get_coords(cpt_phy_j), Fⱼ(fpⱼ(ξface)))
            end
        end
    end

    @testset "face parametrization" begin
        # Here we test the face parametrization

        # Two Quad9 side-by-side
        mesh = rectangle_mesh(3, 2; order = 2)
        _check_face_parametrization(mesh)

        # For two Hexa8 side-by-side
        mesh = hexa_mesh(3, 2, 2)
        _check_face_parametrization(mesh)
    end
end
