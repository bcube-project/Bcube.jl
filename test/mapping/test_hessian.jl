module DambreakCircleCovariance
using Bcube
using LinearAlgebra
using StaticArrays

function test_paraboloid()
    function ℋ(x)
        u = x[1]
        v = x[2]
        s = u^2+v^2
        return SA[(-2*(1+4v^2)) (8u*v) (4u); (8u*v) (-2*(1+4u^2)) (4v); (4u) (4v) (-4s)] ./ (1+4s)^(3/2)
    end

    mesh = rectangle_mesh(10, 10; P00=[-1., -1., 0.], P10=[1., -1., 0.], P01=[-1., 1., 0.], P11=[1., 1., 0.], order=2)

end

function test_circle()

    function ℋ(x)
        x2 = x[1]^2
        y2 = x[2]^2
        return SA[
            y2 (-x[1]*x[2])
            (-x[1]*x[2]) x2
        ] ./ (x2 + y2)^(3 / 2)
    end

    nθ = 1000
    mesh = circle_mesh(nθ; order=2)
    xcenters = get_coords.(get_cell_centers(mesh))

    for icell in (1, 10, 100)
        cinfo = Bcube.CellInfo(mesh, icell)
        ξ = SA[0.0] # the center is the most precise point
        ctype = Bcube.get_element_type(cinfo)
        cnodes = Bcube.get_element_nodes(cinfo)
        xc = xcenters[icell]

        op = Bcube.materialize(∇ₛ(Bcube.CellNormal()), cinfo)

        ℋ_ana = ℋ(xc)
        ℋ_discrete = Bcube.cell_hessian(ctype, cnodes, ξ)

        display(Bcube.materialize(op, Bcube.CellPoint(SA[0.], cinfo, Bcube.ReferenceDomain())))
        display(ℋ_discrete)

        @show norm(ℋ_ana .- ℋ_discrete)
        @show norm(ℋ_ana .- ℋ_discrete, Inf) ≤ 2.5e-6
    end

end

test_circle()
end