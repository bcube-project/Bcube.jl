include("fixtures.jl")
include("report.jl")

using LinearAlgebra: ⋅

const VELOCITY = [1.0, 0.0]
"""
    upwind(ui, uj, normal)

Return the scalar transport flux oriented along the face normal.
"""
function upwind(ui, uj, normal)
    speed = VELOCITY ⋅ normal
    return speed > 0 ? speed * ui : speed * uj
end

function @main(args::Vector{String})
    mesh = small_rectangle()
    U = discontinuous_space(mesh)
    V = TestFESpace(U)
    u = FEFunction(U)
    set_dof_values!(u, collect(1.0:16.0))

    Γ = InteriorFaceDomain(mesh)
    Γ_in = BoundaryFaceDomain(mesh, "West")
    Γ_out = BoundaryFaceDomain(mesh, ("North", "East", "South"))
    dΩ = Measure(CellDomain(mesh), 3)
    dΓ = Measure(Γ, 3)
    dΓ_in = Measure(Γ_in, 3)
    dΓ_out = Measure(Γ_out, 3)
    nΓ = get_face_normals(Γ)
    nΓ_in = get_face_normals(Γ_in)
    nΓ_out = get_face_normals(Γ_out)

    convection(u, v) = ∫((VELOCITY * u) ⋅ ∇(v))dΩ
    flux = upwind ∘ (side⁻(u), side⁺(u), side⁻(nΓ))
    flux_out = upwind ∘ (side⁻(u), 0.0, side⁻(nΓ_out))
    l_Γ(v) = ∫(flux * jump(v))dΓ
    l_Γ_out(v) = ∫(flux_out * side⁻(v))dΓ_out
    function l_Γ_in(v, t)
        bc = PhysicalFunction(x -> VELOCITY .* cos(3 * x[2]) * sin(4 * t))
        return ∫(side⁻(bc) ⋅ side⁻(nΓ_in) * side⁻(v))dΓ_in
    end

    volume = assemble_bilinear(convection, U, V)
    interior = assemble_linear(l_Γ, V)
    inflow = assemble_linear(v -> l_Γ_in(v, 0.25), V)
    outflow = assemble_linear(l_Γ_out, V)

    @assert size(volume) == (16, 16) && any(!iszero, volume)
    @assert length(interior) == length(inflow) == length(outflow) == 16
    @assert any(!iszero, interior) && isapprox(sum(interior), 0.0; atol = 1e-12)
    @assert sum(inflow) < 0 && sum(outflow) > 0
    report("volume", Matrix(volume))
    report("interior flux", interior)
    report("inflow", inflow)
    report("outflow", outflow)
    return 0
end
