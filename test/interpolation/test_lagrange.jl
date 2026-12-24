Σ = sum

"""
    test_lagrange_shape_function(shape, degree)

Test if the lagrange shape functions are zeros on all nodes except on "their" corresponding node.
"""
function test_lagrange_shape_function(shape, degree)
    @testset "Degree=$degree" begin
        fs = FunctionSpace(:Lagrange, degree)
        expected = zeros(get_ndofs(fs, shape))
        for (i, ξ) in enumerate(get_coords(fs, shape))
            expected .= 0.0
            expected[i] = 1.0
            result = shape_functions(fs, shape, ξ)
            !all(isapprox.(result, expected, atol = 5eps())) &&
                (@show degree, result, expected)
            @test all(isapprox.(result, expected, atol = 5eps()))
        end

        if typeof(shape) ∈ (Line, Square, Cube)
            # `QuadratureLobatto` is only available for `Line`, `Square`, `Cube` for now
            quad = QuadratureRule(shape, Quadrature(QuadratureLobatto(), Val(2)))
            ξquad = get_nodes(quad)
            λref = [shape_functions(fs, shape, ξ) for ξ in ξquad]
            λtest = shape_functions(fs, quad)
            @test all(map(≈, λtest, λref))

            ∇λref = [∂λξ_∂ξ(fs, shape, ξ) for ξ in ξquad]
            ∇λtest = ∂λξ_∂ξ(fs, quad)
            @test all(map(≈, ∇λtest, ∇λref))

            @test isa(Bcube.is_collocated(fs, quad), Bcube.IsNotCollocatedStyle)
            if degree > 0
                @test isa(
                    Bcube.is_collocated(
                        fs,
                        QuadratureRule(shape, Quadrature(QuadratureUniform(), Val(degree))),
                    ),
                    Bcube.IsCollocatedStyle,
                )
            end
        end
    end
end

@testset "Lagrange" begin
    @testset "Line" begin
        shape = Line()

        @test get_coords(FunctionSpace(:Lagrange, 0), shape) == (SA[0.0],)
        @test get_coords(FunctionSpace(:Lagrange, 1), shape) == (SA[-1.0], SA[1.0])
        @test get_coords(FunctionSpace(:Lagrange, 2), shape) == (SA[-1.0], SA[0.0], SA[1.0])

        for deg in 0:2
            test_lagrange_shape_function(shape, deg)
        end

        fs = FunctionSpace(:Lagrange, 0)
        λ = shape_functions(fs, shape)
        ∇λ = ∂λξ_∂ξ(fs, shape)
        @test λ(π)[1] ≈ 1.0
        @test ∇λ(π)[1] ≈ 0.0
        λ = Bcube.shape_functions_vec(fs, Val(1), shape, [0.0])
        @test λ == [1.0]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape)
        @test λ[1]([0.0]) == 1.0
        λ = Bcube.shape_functions_vec(fs, Val(2), shape)
        @test λ[1]([0.0]) == [1.0, 0.0]
        @test λ[2]([0.0]) == [0.0, 1.0]

        fs = FunctionSpace(:Lagrange, 1)
        λ = shape_functions(fs, shape)
        ∇λ = ∂λξ_∂ξ(fs, shape)
        @test λ(-1) ≈ [1.0, 0.0]
        @test λ(1) ≈ [0.0, 1.0]
        @test Σ(λ(π)) ≈ 1.0
        @test ∇λ(π) ≈ [-1.0 / 2.0, 1.0 / 2.0]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape, [0.0])
        @test λ == [0.5, 0.5]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape)
        @test λ[1]([0.0]) == 0.5
        @test λ[2]([0.0]) == 0.5

        fs = FunctionSpace(:Lagrange, 2)
        λ = shape_functions(fs, shape)
        ∇λ = ∂λξ_∂ξ(fs, shape)
        @test λ(-1) ≈ [1.0, 0.0, 0.0]
        @test λ(0) ≈ [0.0, 1.0, 0.0]
        @test λ(1) ≈ [0.0, 0.0, 1.0]
        @test Σ(λ(π)) ≈ 1.0
        @test ∇λ(0.0) ≈ [-1.0 / 2.0, 0.0, 1.0 / 2.0]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape, [0.0])
        @test λ == [0.0, 1.0, 0.0]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape)
        @test λ[1]([0.0]) == 0.0
        @test λ[2]([0.0]) == 1.0
        @test λ[3]([0.0]) == 0.0

        # Tests for gradients of shape functions expressed on local element
        # TODO: the part below should be moved to test_ref2loc
        mesh = Mesh([Node([0.0]), Node([1.0])], [Bar2_t()], Connectivity([2], [1, 2]))
        cellTypes = cells(mesh)
        ctype = cellTypes[1]
        c2n = connectivities_indices(mesh, :c2n)
        cnodes = get_nodes(mesh, c2n[1])
        Finv = Bcube.mapping_inv(ctype, cnodes)

        fs = FunctionSpace(:Lagrange, 1)
        ∇λ = x -> ∂λξ_∂x(fs, Val(1), ctype, cnodes, Finv(x))
        @test ∇λ(0.5) ≈ reshape([-1.0, 1.0], (2, 1))

        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 0), Line()) == SA[1]
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 1), Line()) == SA[]
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 2), Line()) == SA[2]
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 3), Line()) == SA[2, 3]
    end

    @testset "Triangle" begin
        shape = Triangle()
        @test get_coords(FunctionSpace(:Lagrange, 0), shape) ≈ (SA[1.0 / 3, 1.0 / 3],)
        @test get_coords(FunctionSpace(:Lagrange, 1), shape) ==
              (SA[0.0, 0.0], SA[1.0, 0.0], SA[0.0, 1.0])
        @test get_coords(FunctionSpace(:Lagrange, 2), shape) == (
            SA[0.0, 0.0],
            SA[1.0, 0.0],
            SA[0.0, 1.0],
            SA[0.5, 0.0],
            SA[0.5, 0.5],
            SA[0.0, 0.5],
        )
        @test get_coords(FunctionSpace(:Lagrange, 3), shape) == (
            SA[0.0, 0.0],
            SA[1.0, 0.0],
            SA[0.0, 1.0],
            SA[1 / 3, 0.0],
            SA[2 / 3, 0.0],
            SA[2 / 3, 1 / 3],
            SA[1 / 3, 2 / 3],
            SA[0.0, 2 / 3],
            SA[0.0, 1 / 3],
            SA[1 / 3, 1 / 3],
        )

        fs = FunctionSpace(:Lagrange, 0)
        λ = x -> shape_functions(fs, shape, x)
        ∇λ = x -> ∂λξ_∂ξ(fs, shape, x)
        @test λ([π, ℯ])[1] ≈ 1.0
        @test ∇λ([π, ℯ]) ≈ [0.0 0.0]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape, [1.0 / 3.0, 1.0 / 3.0])
        @test λ == [1.0]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape)
        @test λ[1]([1.0 / 3.0, 1.0 / 3.0]) == 1.0

        fs = FunctionSpace(:Lagrange, 1)
        λ = x -> shape_functions(fs, shape, x)
        ∇λ = x -> ∂λξ_∂ξ(fs, shape, x)
        @test λ([0, 0]) ≈ [1.0, 0.0, 0.0]
        @test λ([1, 0]) ≈ [0.0, 1.0, 0.0]
        @test λ([0, 1]) ≈ [0.0, 0.0, 1.0]
        @test Σ(λ([π, ℯ])) ≈ 1.0
        @test ∇λ([π, ℯ]) ≈ [
            -1.0 -1.0
            1.0 0.0
            0.0 1.0
        ]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape, [1.0 / 3.0, 1.0 / 3.0])
        @test λ ≈ [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape)
        @test λ[1]([1.0 / 3.0, 1.0 / 3.0]) ≈ 1.0 / 3.0
        @test λ[2]([1.0 / 3.0, 1.0 / 3.0]) ≈ 1.0 / 3.0
        @test λ[3]([1.0 / 3.0, 1.0 / 3.0]) ≈ 1.0 / 3.0

        fs = FunctionSpace(:Lagrange, 2)
        λ = x -> shape_functions(fs, shape, x)
        ∇λ = x -> ∂λξ_∂ξ(fs, shape, x)
        @test λ([0, 0])[1:3] ≈ [1.0, 0.0, 0.0]
        @test λ([1, 0])[1:3] ≈ [0.0, 1.0, 0.0]
        @test λ([0, 1])[1:3] ≈ [0.0, 0.0, 1.0]
        @test Σ(λ([π, ℯ])) ≈ 1.0
        @test ∇λ([0, 0]) ≈ [
            -3.0 -3.0
            -1.0 0.0
            0.0 -1.0
            4.0 0.0
            0.0 0.0
            0.0 4.0
        ]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape, [1.0 / 3.0, 1.0 / 3])
        @test λ ≈ [
            -0.11111111111111112,
            -0.11111111111111112,
            -0.11111111111111112,
            0.44444444444444453,
            0.4444444444444444,
            0.44444444444444453,
        ]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape)
        @test λ[1]([1.0 / 3.0, 1.0 / 3.0]) ≈ -0.111111111111111
        @test λ[2]([1.0 / 3.0, 1.0 / 3.0]) ≈ -0.111111111111111
        @test λ[3]([1.0 / 3.0, 1.0 / 3.0]) ≈ -0.111111111111111
        @test λ[4]([1.0 / 3.0, 1.0 / 3.0]) ≈ 0.444444444444444
        @test λ[5]([1.0 / 3.0, 1.0 / 3.0]) ≈ 0.444444444444444
        @test λ[6]([1.0 / 3.0, 1.0 / 3.0]) ≈ 0.444444444444444

        for deg in 0:3
            test_lagrange_shape_function(shape, deg)
        end

        # Tests for gradients of shape functions expressed on local element
        # Mesh with only one triangle of order 1 : S1,S2,S3
        S1 = [-1.0, -1.0]
        S2 = [1.0, -2.0]
        S3 = [-1.0, 1.0]

        mesh =
            Mesh([Node(S1), Node(S2), Node(S3)], [Tri3_t()], Connectivity([3], [1, 2, 3]))
        cellTypes = cells(mesh)
        ctype = cellTypes[1]
        c2n = connectivities_indices(mesh, :c2n)
        n = get_nodes(mesh, c2n[1])

        vol =
            0.5 * abs((S2[1] - S1[1]) * (S3[2] - S1[2]) - (S3[1] - S1[1]) * (S2[2] - S1[1]))

        fs = FunctionSpace(:Lagrange, 1)
        ∇λ = x -> ∂λξ_∂x(fs, Val(1), ctype, n, x)
        @test ∇λ([0, 0])[1, :] ≈ (0.5 / vol) * ([S2[2] - S3[2], S3[1] - S2[1]])
        @test ∇λ([0, 0])[2, :] ≈ (0.5 / vol) * ([S3[2] - S1[2], S1[1] - S3[1]])
        @test ∇λ([0, 0])[3, :] ≈ (0.5 / vol) * ([S1[2] - S2[2], S2[1] - S1[1]])

        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 0), Triangle()) == SA[1]
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 1), Triangle()) == SA[]
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 2), Triangle()) == SA[]
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 3), Triangle()) == SA[10]
    end

    @testset "Square" begin
        shape = Square()
        @test get_coords(FunctionSpace(:Lagrange, 0), shape) == (SA[0.0, 0.0],)
        @test get_coords(FunctionSpace(:Lagrange, 1), shape) ==
              (SA[-1.0, -1.0], SA[1.0, -1.0], SA[-1.0, 1.0], SA[1.0, 1.0])
        @test get_coords(FunctionSpace(:Lagrange, 2), shape) == (
            SA[-1.0, -1.0],
            SA[0.0, -1.0],
            SA[1.0, -1.0],
            SA[-1.0, 0.0],
            SA[0.0, 0.0],
            SA[1.0, 0.0],
            SA[-1.0, 1.0],
            SA[0.0, 1.0],
            SA[1.0, 1.0],
        )

        for deg in 0:3
            test_lagrange_shape_function(shape, deg)
        end

        fs = FunctionSpace(:Lagrange, 0)
        λ = x -> shape_functions(fs, shape, x)
        ∇λ = x -> ∂λξ_∂ξ(fs, shape, x)
        @test λ([π, ℯ])[1] ≈ 1.0
        @test ∇λ([π, ℯ])[1, :] ≈ [0.0, 0.0]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape, [0.0, 0.0])
        @test λ == [1.0]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape)
        @test λ[1]([0.0, 0.0]) == 1.0

        fs = FunctionSpace(:Lagrange, 1)
        λ = ξ -> shape_functions(fs, shape, ξ)
        ∇λ = ξ -> ∂λξ_∂ξ(fs, shape, ξ)
        @test λ([-1, -1])[1] ≈ 1.0
        @test λ([1, -1])[2] ≈ 1.0
        @test λ([1, 1])[4] ≈ 1.0
        @test λ([-1, 1])[3] ≈ 1.0
        @test Σ(λ([π, ℯ])) ≈ 1.0
        @test ∇λ([0, 0])[1, :] ≈ [-1.0, -1.0] ./ 4.0
        @test ∇λ([0, 0])[2, :] ≈ [1.0, -1.0] ./ 4.0
        @test ∇λ([0, 0])[4, :] ≈ [1.0, 1.0] ./ 4.0
        @test ∇λ([0, 0])[3, :] ≈ [-1.0, 1.0] ./ 4.0
        λ = Bcube.shape_functions_vec(fs, Val(1), shape, [0.0, 0.0])
        @test λ == [0.25, 0.25, 0.25, 0.25]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape)
        @test λ[1]([0.0, 0.0]) == 0.25
        @test λ[2]([0.0, 0.0]) == 0.25
        @test λ[3]([0.0, 0.0]) == 0.25
        @test λ[4]([0.0, 0.0]) == 0.25
        λ = Bcube.shape_functions_vec(fs, Val(2), shape)
        @test λ[1]([0.0, 0.0]) == [0.25, 0.0]
        @test λ[2]([0.0, 0.0]) == [0.25, 0.0]
        @test λ[3]([0.0, 0.0]) == [0.25, 0.0]
        @test λ[4]([0.0, 0.0]) == [0.25, 0.0]
        @test λ[5]([0.0, 0.0]) == [0.0, 0.25]
        @test λ[6]([0.0, 0.0]) == [0.0, 0.25]
        @test λ[7]([0.0, 0.0]) == [0.0, 0.25]
        @test λ[8]([0.0, 0.0]) == [0.0, 0.25]

        fs = FunctionSpace(:Lagrange, 2)
        λ = ξ -> shape_functions(fs, shape, ξ)
        @test λ([-1, -1])[1] ≈ 1.0
        @test λ([1, -1])[3] ≈ 1.0
        @test λ([1, 1])[9] ≈ 1.0
        @test λ([-1, 1])[7] ≈ 1.0
        @test Σ(λ([π, ℯ])) ≈ 1.0
        λ = Bcube.shape_functions_vec(fs, Val(1), shape, [0.0, 0.0])
        @test λ == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        λ = Bcube.shape_functions_vec(fs, Val(1), shape)
        @test λ[1]([0.0, 0.0]) == 0.0
        @test λ[2]([0.0, 0.0]) == 0.0
        @test λ[3]([0.0, 0.0]) == 0.0
        @test λ[4]([0.0, 0.0]) == 0.0
        @test λ[5]([0.0, 0.0]) == 1.0
        @test λ[6]([0.0, 0.0]) == 0.0
        @test λ[7]([0.0, 0.0]) == 0.0
        @test λ[8]([0.0, 0.0]) == 0.0
        @test λ[9]([0.0, 0.0]) == 0.0

        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 0), Square()) == SA[1]
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 1), Square()) == SA[]
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 2), Square()) == SA[5]
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 3), Square()) ==
              SA[6, 7, 10, 11]
    end

    @testset "Cube" begin
        for deg in 0:2
            test_lagrange_shape_function(Cube(), deg)
        end

        @test Bcube.idof_by_face(FunctionSpace(:Lagrange, 0), Cube()) ==
              (SA[], SA[], SA[], SA[], SA[], SA[])

        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 0), Cube()) == SA[1]
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 1), Cube()) == SA[]
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 2), Cube()) == SA[14]
    end

    @testset "Tetra" begin
        for deg in 0:2
            test_lagrange_shape_function(Tetra(), deg)
        end

        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 0), Tetra()) == SA[1]
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 1), Tetra()) == SA[]

        # get_coords
        fs = FunctionSpace(:Lagrange, 0)
        @test Bcube.get_coords(fs, Tetra()) ≈ (center(Tetra()),)
        fs = FunctionSpace(:Lagrange, 1)
        @test Bcube.get_coords(fs, Tetra()) == get_coords(Tetra())

        # get_ndofs
        @test get_ndofs(FunctionSpace(:Lagrange, 0), Tetra()) == 1
        @test get_ndofs(FunctionSpace(:Lagrange, 1), Tetra()) == 4

        # idof_by_vertex
        @test Bcube.idof_by_vertex(FunctionSpace(:Lagrange, 0), Tetra()) ==
              ntuple(i -> SA[], nvertices(Tetra()))
        @test Bcube.idof_by_vertex(FunctionSpace(:Lagrange, 1), Tetra()) ==
              (SA[1], SA[2], SA[3], SA[4])

        # idof_by_edge, idof_by_edge_with_bounds
        @test Bcube.idof_by_edge(FunctionSpace(:Lagrange, 0), Tetra()) ==
              ntuple(i -> SA[], nedges(Tetra()))
        @test Bcube.idof_by_edge(FunctionSpace(:Lagrange, 1), Tetra()) ==
              ntuple(i -> SA[], nedges(Tetra()))
        @test Bcube.idof_by_edge_with_bounds(FunctionSpace(:Lagrange, 0), Tetra()) ==
              ntuple(i -> SA[], nedges(Tetra()))
        @test Bcube.idof_by_edge_with_bounds(FunctionSpace(:Lagrange, 1), Tetra()) ==
              (SA[1, 2], SA[2, 3], SA[3, 1], SA[1, 4], SA[2, 4], SA[3, 4])

        # idof_by_face, idof_by_face_with_bounds
        @test Bcube.idof_by_face(FunctionSpace(:Lagrange, 0), Tetra()) ==
              ntuple(i -> SA[], nfaces(Tetra()))
        @test Bcube.idof_by_face(FunctionSpace(:Lagrange, 1), Tetra()) ==
              ntuple(i -> SA[], nfaces(Tetra()))
        @test Bcube.idof_by_face_with_bounds(FunctionSpace(:Lagrange, 0), Tetra()) ==
              ntuple(i -> SA[], nfaces(Tetra()))
        @test Bcube.idof_by_face_with_bounds(FunctionSpace(:Lagrange, 1), Tetra()) ==
              (SA[1, 3, 2], SA[1, 2, 4], SA[2, 3, 4], SA[3, 1, 4])

        # ∂λξ_∂ξ
        fs = FunctionSpace(:Lagrange, 0)
        ∇λ = ∂λξ_∂ξ(fs, Tetra(), SA[0.1, 0.1, 0.1])
        @test ∇λ ≈ [0.0 0.0 0.0]
        fs = FunctionSpace(:Lagrange, 1)
        ∇λ = ∂λξ_∂ξ(fs, Tetra(), SA[0.0, 0.0, 0.0])
        @test ∇λ ≈ [-1 -1 -1; 1 0 0; 0 1 0; 0 0 1]

        fs = FunctionSpace(:Lagrange, 2)
        shape = Tetra()
        @test get_ndofs(fs, shape) == 10
        @test Bcube.get_coords(fs, shape) == (
            get_coords(shape)...,
            SA[0.5, 0.0, 0.0],
            SA[0.5, 0.5, 0.0],
            SA[0.0, 0.5, 0.0],
            SA[0.0, 0.0, 0.5],
            SA[0.5, 0.0, 0.5],
            SA[0.0, 0.5, 0.5],
        )
        @test Bcube.idof_by_vertex(fs, shape) == (SA[1], SA[2], SA[3], SA[4])
        @test Bcube.idof_by_edge(fs, shape) == (SA[5], SA[6], SA[7], SA[8], SA[9], SA[10])
        @test Bcube.idof_by_edge_with_bounds(fs, shape) == (
            SA[1, 2, 5],
            SA[2, 3, 6],
            SA[3, 1, 7],
            SA[1, 4, 8],
            SA[2, 4, 9],
            SA[3, 4, 10],
        )
        @test Bcube.idof_by_face(fs, shape) == ntuple(i -> SA[], nfaces(shape))
        @test Bcube.idof_by_face_with_bounds(fs, shape) == (
            SA[1, 3, 2, 7, 6, 5],
            SA[1, 2, 4, 5, 9, 8],
            SA[2, 3, 4, 6, 10, 9],
            SA[3, 1, 4, 7, 8, 10],
        )
        @test Bcube.idof_by_volume(fs, shape) == SA[]
        @test ∂λξ_∂ξ(fs, shape, SA[0.0, 0.0, 0.0]) ≈ SA[
            -3 -3 -3
            -1 0 0
            0 -1 0
            0 0 -1
            4 0 0
            0 0 0
            0 4 0
            0 0 4
            0 0 0
            0 0 0
        ]
    end

    @testset "Prism" begin
        for deg in 0:1
            test_lagrange_shape_function(Prism(), deg)
        end

        shape = Prism()
        for deg in 1:3
            fs = FunctionSpace(:Lagrange, deg)
            coords = get_coords(fs, shape)
            idofs = Bcube.idof_by_vertex(fs, shape)
            @test map(ids -> coords[only(ids)], idofs) == get_coords(shape)
        end

        # The "reference" results below are obtained "by hand" (with drawings)

        # Lagrange 1 - idof_by_edge, idof_by_edge_with_bounds
        fs = FunctionSpace(:Lagrange, 1)
        @test Bcube.idof_by_edge(fs, shape) == ntuple(_ -> SA[], nedges(shape))
        idofs = Bcube.idof_by_edge_with_bounds(fs, Bcube.Prism())
        @test idofs ==
              ([1, 2], [2, 3], [3, 1], [1, 4], [2, 5], [3, 6], [4, 5], [5, 6], [6, 4])
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 1), Bcube.Prism()) == SA[]

        # Lagrange 2 - idof_by_edge, idof_by_edge_with_bounds
        fs = FunctionSpace(:Lagrange, 2)
        idofs = Bcube.idof_by_edge(fs, Bcube.Prism())
        @test idofs == ([4], [5], [6], [7], [8], [9], [16], [17], [18])
        idofs = Bcube.idof_by_edge_with_bounds(fs, Bcube.Prism())
        @test idofs == (
            [1, 2, 4],
            [2, 3, 5],
            [3, 1, 6],
            [1, 7, 13],
            [2, 8, 14],
            [3, 9, 15],
            [13, 14, 16],
            [14, 15, 17],
            [15, 13, 18],
        )
        @test Bcube.idof_by_volume(fs, Bcube.Prism()) == SA[]

        # Lagrange 2 - idof_by_face, idof_by_face_with_bounds, get_coords
        fs = FunctionSpace(:Lagrange, 2)
        idofs = Bcube.idof_by_face_with_bounds(fs, Bcube.Prism())
        @test idofs == (
            [1, 2, 4, 7, 8, 10, 13, 14, 16],
            [2, 3, 5, 8, 9, 11, 14, 15, 17],
            [3, 1, 6, 9, 7, 12, 15, 13, 18],
            [1, 2, 3, 4, 5, 6],
            [13, 14, 15, 16, 17, 18],
        )

        idofs = Bcube.idof_by_face(fs, Bcube.Prism())
        @test idofs[1][1] == 10
        @test idofs[2][1] == 11
        @test idofs[3][1] == 12
        @test length(idofs[4]) == 0
        @test length(idofs[5]) == 0

        @test Bcube.get_coords(FunctionSpace(:Lagrange, 2), Bcube.Prism()) == (
            SA[0.0, 0.0, -1.0],
            SA[1.0, 0.0, -1.0],
            SA[0.0, 1.0, -1.0],
            SA[0.5, 0.0, -1.0],
            SA[0.5, 0.5, -1.0],
            SA[0.0, 0.5, -1.0],
            SA[0.0, 0.0, 0.0],
            SA[1.0, 0.0, 0.0],
            SA[0.0, 1.0, 0.0],
            SA[0.5, 0.0, 0.0],
            SA[0.5, 0.5, 0.0],
            SA[0.0, 0.5, 0.0],
            SA[0.0, 0.0, 1.0],
            SA[1.0, 0.0, 1.0],
            SA[0.0, 1.0, 1.0],
            SA[0.5, 0.0, 1.0],
            SA[0.5, 0.5, 1.0],
            SA[0.0, 0.5, 1.0],
        )

        # Lagrange 3 - idof_by_face, idof_by_face_with_bounds (checked graphically)
        fs = FunctionSpace(:Lagrange, 3)
        idofs = Bcube.idof_by_face_with_bounds(fs, Bcube.Prism())
        @test idofs == (
            [1, 2, 4, 5, 11, 12, 14, 15, 21, 22, 24, 25, 31, 32, 34, 35],
            [2, 3, 6, 7, 12, 13, 16, 17, 22, 23, 26, 27, 32, 33, 36, 37],
            [3, 1, 8, 9, 13, 11, 18, 19, 23, 21, 28, 29, 33, 31, 38, 39],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [31, 32, 33, 34, 35, 36, 37, 38, 39, 40],
        )

        idofs = Bcube.idof_by_face(fs, Bcube.Prism())
        @test idofs == ([14, 15, 24, 25], [16, 17, 26, 27], [18, 19, 28, 29], [10], [40])
    end

    @testset "Pyramid" begin
        # get_ndofs
        @test get_ndofs(FunctionSpace(:Lagrange, 0), Pyramid()) == 1
        @test get_ndofs(FunctionSpace(:Lagrange, 1), Pyramid()) == 5

        # shape functions degree 0
        fs = FunctionSpace(:Lagrange, 0)
        @test shape_functions(fs, Pyramid(), SA[0.1, 0.1, 0.1]) == [1.0]

        # shape functions degree 1 - test at vertices
        fs = FunctionSpace(:Lagrange, 1)
        for (i, ξ) in enumerate(Bcube.get_coords(fs, Pyramid()))
            result = shape_functions(fs, Pyramid(), ξ)
            expected = zeros(5)
            expected[i] = 1.0
            @test isapprox(result, expected; atol = 5eps())
        end
        @test isapprox(
            sum(shape_functions(fs, Pyramid(), SA[0.1, 0.2, 0.3])),
            1.0;
            atol = 5eps(),
        )

        # ∂λξ_∂ξ degree 0
        fs = FunctionSpace(:Lagrange, 0)
        ∇λ = ∂λξ_∂ξ(fs, Pyramid(), SA[0.1, 0.1, 0.1])
        @test ∇λ ≈ [0.0 0.0 0.0]

        # get_coords
        fs = FunctionSpace(:Lagrange, 0)
        @test Bcube.get_coords(fs, Pyramid()) ≈ (center(Pyramid()),)
        fs = FunctionSpace(:Lagrange, 1)
        @test Bcube.get_coords(fs, Pyramid()) == get_coords(Pyramid())

        # idof_by_vertex
        @test Bcube.idof_by_vertex(FunctionSpace(:Lagrange, 0), Pyramid()) ==
              ntuple(i -> SA[], nvertices(Pyramid()))
        @test Bcube.idof_by_vertex(FunctionSpace(:Lagrange, 1), Pyramid()) ==
              (SA[1], SA[2], SA[3], SA[4], SA[5])

        # idof_by_edge, idof_by_edge_with_bounds
        @test Bcube.idof_by_edge(FunctionSpace(:Lagrange, 0), Pyramid()) ==
              ntuple(i -> SA[], nedges(Pyramid()))
        @test Bcube.idof_by_edge(FunctionSpace(:Lagrange, 1), Pyramid()) ==
              ntuple(i -> SA[], nedges(Pyramid()))
        @test Bcube.idof_by_edge_with_bounds(FunctionSpace(:Lagrange, 0), Pyramid()) ==
              ntuple(i -> SA[], nedges(Pyramid()))
        @test Bcube.idof_by_edge_with_bounds(FunctionSpace(:Lagrange, 1), Pyramid()) == (
            SA[1, 2],
            SA[2, 3],
            SA[3, 4],
            SA[4, 1],
            SA[1, 5],
            SA[2, 5],
            SA[3, 5],
            SA[4, 5],
        )

        # idof_by_face, idof_by_face_with_bounds
        @test Bcube.idof_by_face(FunctionSpace(:Lagrange, 0), Pyramid()) ==
              ntuple(i -> SA[], nfaces(Pyramid()))
        @test Bcube.idof_by_face(FunctionSpace(:Lagrange, 1), Pyramid()) ==
              ntuple(i -> SA[], nfaces(Pyramid()))
        @test Bcube.idof_by_face_with_bounds(FunctionSpace(:Lagrange, 0), Pyramid()) ==
              ntuple(i -> SA[], nfaces(Pyramid()))
        @test Bcube.idof_by_face_with_bounds(FunctionSpace(:Lagrange, 1), Pyramid()) ==
              (SA[1, 4, 3, 2], SA[1, 2, 5], SA[2, 3, 5], SA[3, 4, 5], SA[4, 1, 5])

        # Bcube.idof_by_volume
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 0), Pyramid()) == SA[1]
        @test Bcube.idof_by_volume(FunctionSpace(:Lagrange, 1), Pyramid()) == SA[]
    end
end
