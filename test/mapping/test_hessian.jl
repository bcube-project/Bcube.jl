function compare_hessian(; Ω, ℋ_exact, reverse_normals, tol)
    ε = reverse_normals ? -1.0 : 1.0

    ν_op = ε * Bcube.CellNormal()
    ℋ_op = ∇ₛ(ν_op)
    differences = Bcube.map_element(Ω) do cinfo
        ctype = Bcube.get_element_type(cinfo)
        cnodes = Bcube.get_element_nodes(cinfo)
        ξ = Bcube.center(Bcube.shape(ctype))
        cpoint = Bcube.CellPoint(ξ, cinfo, Bcube.ReferenceDomain())

        xc = Bcube.center(ctype, cnodes)

        ℋ_op_cell = Bcube.materialize(ℋ_op, cinfo)
        ℋ_op_point = Bcube.materialize(ℋ_op_cell, cpoint)

        _ℋ_exact = ℋ_exact(xc)

        return norm(_ℋ_exact .- ℋ_op_point, Inf)
    end

    return all(differences .< tol)
end

function test_parabola()
    function ℋ_exact(x)
        u = x[1]
        normal_scale_squared = 1 + 4u^2

        return (-2 / normal_scale_squared^(5 / 2)) * SA[
            1 (2u)
            (2u) (4u^2)
        ]
    end

    nx = 10
    mesh_flat = line_mesh(nx; xmin = SA[-1.0, 0.0], xmax = SA[1.0, 1.0], order = 2)
    mesh = transform(mesh_flat, x -> SA[x[1], x[1] ^ 2])
    Ω = CellDomain(mesh)
    reverse_normals = false
    tol = 1e-14
    @test compare_hessian(; Ω, ℋ_exact, reverse_normals, tol) == true
end

function test_paraboloid()
    function ℋ_exact(x)
        u, v = x[1], x[2]
        s = u^2 + v^2
        normal_scale_squared = 1 + 4s

        xx = 1 + 8v^2 * (1 + 2s)
        yy = 1 + 8u^2 * (1 + 2s)
        xy = -8u * v * (1 + 2s)

        return (-2 / normal_scale_squared^(5 / 2)) * SA[
            xx xy (2u)
            xy yy (2v)
            (2u) (2v) (4s)
        ]
    end

    nx = 5
    ny = 4
    mesh_flat = rectangle_mesh(
        nx,
        ny;
        P00 = [-1.0, -1.0, 0.0],
        P10 = [1.0, -1.0, 0.0],
        P01 = [-1.0, 1.0, 0.0],
        P11 = [1.0, 1.0, 0.0],
        order = 2,
    )
    mesh = transform(mesh_flat, x -> SA[x[1], x[2], x[1] ^ 2 + x[2] ^ 2])
    Ω = CellDomain(mesh)
    reverse_normals = false
    tol = 1e-14
    @test compare_hessian(; Ω, ℋ_exact, reverse_normals, tol) == true
end

function test_circle()
    function ℋ_exact(x)
        x2 = x[1]^2
        y2 = x[2]^2
        return SA[
            y2 (-x[1]*x[2])
            (-x[1]*x[2]) x2
        ] ./ (x2 + y2)^(3 / 2)
    end

    nθ = 1000
    mesh = circle_mesh(nθ; order = 2)
    tol = 2.5e-6
    Ω = CellDomain(mesh, 1:10:100)
    reverse_normals = true # because normals are computed as `-e_r` on the circle
    @test compare_hessian(; Ω, ℋ_exact, reverse_normals, tol) == true
end

@testset "Hessian (gradient of CellNormal)" begin
    test_circle()
    test_parabola()
    test_paraboloid()
end
