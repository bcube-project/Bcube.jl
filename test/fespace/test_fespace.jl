@testset "FESpace" begin
    @testset "Misc." begin
        mesh = one_cell_mesh(:line)
        U = TrialFESpace(FunctionSpace(:Lagrange, 1), mesh, Dict("xmin" => 3.0); size = 2)
        @test Bcube.is_continuous(U)
        @test !Bcube.is_discontinuous(U)
        @test Bcube.get_ncomponents(U) == 2
        bctag = first(Bcube.get_dirichlet_boundary_tags(U))
        cInfo = Bcube.CellInfo(mesh, 1)
        cPoint = Bcube.CellPoint([0.0], cInfo, Bcube.ReferenceDomain())
        f_diri_t = Bcube.get_dirichlet_values(U, bctag)(0.0)
        @test Bcube.materialize(f_diri_t, cPoint) == 3.0
    end

    @testset "Dirichlet boundary names" begin
        mesh = one_cell_mesh(:line)
        fSpace = FunctionSpace(:Lagrange, 1)
        time_function = t -> PhysicalFunction(x -> t)
        data = Dict{String, Any}("xmax" => time_function, "xmin" => 3.0)
        U = TrialFESpace(fSpace, mesh, data)
        names = Bcube.get_dirichlet_boundary_tags(U)

        @test names isa Vector{Bcube.BoundaryName}
        @test names == Bcube.get_dirichlet_boundary_tags(TestFESpace(U))
        @test Bcube.get_dirichlet_values(U, "xmax") === time_function
        xmin = Bcube.static_boundary_name("xmin")
        cPoint = Bcube.CellPoint([0.0], Bcube.CellInfo(mesh, 1), Bcube.ReferenceDomain())
        @test Bcube.materialize(Bcube.get_dirichlet_values(U, xmin)(0.0), cPoint) == 3.0

        @test_throws AssertionError TrialFESpace(fSpace, mesh, Dict("unknown" => 0.0))

        empty_names = Bcube.get_dirichlet_boundary_tags(TrialFESpace(fSpace, mesh))
        @test empty_names isa Vector{Bcube.BoundaryName}
        @test isempty(empty_names)
    end

    @testset "Sparsity pattern" begin
        # The test consists in assembling the ~most complex bilinear form possible
        # and to check that the non-zeros elements are all in the "built" sparsity
        # pattern.
        mesh = rectangle_mesh(9, 4)
        dΩ = Measure(CellDomain(mesh), 3)
        U1 = TrialFESpace(FunctionSpace(:Lagrange, 2), mesh)
        V1 = TestFESpace(U1)
        U2 = TrialFESpace(FunctionSpace(:Lagrange, 1), mesh)
        V2 = TestFESpace(U2)
        U = MultiFESpace(U1, U2)
        V = MultiFESpace(V1, V2)
        a1((u1, u2), (v1, v2)) = ∫(u1 * v1 + u1 * v2 + u2 * v1 + u2 * v2)dΩ
        A = assemble_bilinear(a1, U, V)
        A.nzval .= 1.0
        J = Bcube.build_jacobian_sparsity_pattern(U, mesh)
        D = J - A
        @test all(D.nzval .> 0.0) # test that non-zeros elements of "A" are included in "J"

        function f(q, ∇q, v, ∇v)
            u1, u2 = q
            ∇u1, ∇u2 = ∇q
            v1, v2 = v
            ∇v1, ∇v2 = ∇v
            return u1 * v1 + u2 ⋅ v2 + u2 ⋅ ∇v1 + ∇u1 ⋅ v2
        end
        mesh = rectangle_mesh(3, 4)
        dΩ = Measure(CellDomain(mesh), 3)
        U1 = TrialFESpace(FunctionSpace(:Lagrange, 2), mesh)
        V1 = TestFESpace(U1)
        U2 = TrialFESpace(FunctionSpace(:Lagrange, 1), mesh; size = 2)
        V2 = TestFESpace(U2)
        U = MultiFESpace(U1, U2)
        V = MultiFESpace(V1, V2)
        a2(q, v) = ∫(f ∘ (q, map(∇, q), v, map(∇, v)))dΩ
        A = assemble_bilinear(a2, U, V)
        A.nzval .= 1.0
        J = Bcube.build_jacobian_sparsity_pattern(U, mesh)
        D = J - A
        @test all(D.nzval .> 0.0) # test that non-zeros elements of "A" are included in "J"
    end

    @testset "Dof numbering" begin
        # Geometrically check that, for a mesh of two hexa side by side, the dof numbering
        # is correct (up to degree 5). Note that for degree ≤ 2, the numbering is built topologically
        # only, and for degree ≥ 3 it is built geometrically
        mesh = hexa_mesh(3, 2, 2; xmax = 2, zmax = 0.5)
        max_degree = VERSION ≥ v"1.12" ? 5 : 2 # TODO on Julia 1.10, degrees ≥ 3 takes forever to build...
        @test all(
            degree -> begin
                fs = FunctionSpace(:Lagrange, degree)
                U = TrialFESpace(fs, mesh)
                space = parent(U)
                res = Bcube.check_numbering(space, mesh; exit_on_error = false)
                return res.n_errors == 0
            end,
            0:max_degree,
        )
        # Same but in 2D for the "basic mesh"
        mesh = Bcube.basic_mesh()
        @test all(
            degree -> begin
                fs = FunctionSpace(:Lagrange, degree)
                U = TrialFESpace(fs, mesh)
                space = parent(U)
                res = Bcube.check_numbering(space, mesh; exit_on_error = false)
                return res.n_errors == 0
            end,
            0:3,
        )
    end
end
