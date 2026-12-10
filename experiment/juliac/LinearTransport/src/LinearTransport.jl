module LinearTransport
using Bcube
using LinearAlgebra

const VELOCITY = [1.0, 0.0]
function upwind(ui, uj, normal)
    speed = VELOCITY ⋅ normal
    return speed > 0 ? speed * ui : speed * uj
end

function @main(args::Vector{String})
    n = isempty(args) ? 41 : parse(Int, args[1])
    steps = length(args) < 2 ? 100 : parse(Int, args[2])
    Δt = 2.0 / n
    mesh = rectangle_mesh(n, n; xmin = -1.0, xmax = 1.0, ymin = -1.0, ymax = 1.0,
                          bnd_names = ("West", "East", "South", "North"))
    fs = FunctionSpace(:Taylor, 0)
    U = TrialFESpace(fs, mesh, :discontinuous)
    V = TestFESpace(U)
    u = FEFunction(U)

    Γ = InteriorFaceDomain(mesh)
    Γ_in = BoundaryFaceDomain(mesh, "West")
    Γ_out = BoundaryFaceDomain(mesh, ("North", "East", "South"))
    dΩ = Measure(CellDomain(mesh), 1)
    dΓ = Measure(Γ, 1)
    dΓ_in = Measure(Γ_in, 1)
    dΓ_out = Measure(Γ_out, 1)
    nΓ = get_face_normals(Γ)
    nΓ_in = get_face_normals(Γ_in)
    nΓ_out = get_face_normals(Γ_out)

    mass(u, v) = ∫(u ⋅ v)dΩ
    convection(u, v) = ∫((VELOCITY * u) ⋅ ∇(v))dΩ
    flux = upwind ∘ (side⁻(u), side⁺(u), side⁻(nΓ))
    flux_out = upwind ∘ (side⁻(u), 0.0, side⁻(nΓ_out))
    l_Γ(v) = ∫(flux * jump(v))dΓ
    l_Γ_out(v) = ∫(flux_out * side⁻(v))dΓ_out
    function l_Γ_in(v, t)
        bc = PhysicalFunction(x -> VELOCITY .* cos(3 * x[2]) * sin(4 * t))
        return ∫(side⁻(bc) ⋅ side⁻(nΓ_in) * side⁻(v))dΓ_in
    end

    M = assemble_bilinear(mass, U, V)
    C = assemble_bilinear(convection, U, V)
    mass_diagonal = diag(M)  # Taylor degree zero gives a diagonal mass matrix.
    B = M + Δt * C
    b_Γ = zeros(get_ndofs(V))
    t = 0.0

    for _ in 1:steps
        fill!(b_Γ, 0.0)
        assemble_linear!(b_Γ, l_Γ, V)
        let time = t
            assemble_linear!(b_Γ, v -> l_Γ_in(v, time), V)
        end
        assemble_linear!(b_Γ, l_Γ_out, V)
        x = (B * get_dof_values(u) - Δt * b_Γ) ./ mass_diagonal
        set_dof_values!(u, x)
        t += Δt
    end

    solution = get_dof_values(u)
    println(Core.stdout, "DOFs = ", length(solution), ", time = ", t)
    println(Core.stdout, "Norm = ", norm(solution), ", min = ", minimum(solution),
            ", max = ", maximum(solution))
    return 0
end
end
