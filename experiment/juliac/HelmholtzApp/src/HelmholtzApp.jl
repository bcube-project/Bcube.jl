module HelmholtzApp
using Bcube
using LinearAlgebra

function @main(args::Vector{String})
    n = isempty(args) ? 21 : parse(Int, args[1])
    mesh = rectangle_mesh(n, n)
    fs = FunctionSpace(:Lagrange, 1)
    U = TrialFESpace(fs, mesh, Dict((length(args) < 2 ? "xmin" : args[2]) => 0.0))
    V = TestFESpace(U)
    dΩ = Measure(CellDomain(mesh), Quadrature(3))
    a(u, v) = ∫(∇(u) ⋅ ∇(v))dΩ
    b(u, v) = ∫(u ⋅ v)dΩ
    A = assemble_bilinear(a, U, V)
    B = assemble_bilinear(b, U, V)
    println(Core.stdout, "DOFs = ", size(A, 1), ", traces = ", tr(A), ", ", tr(B))
    return 0
end
end
