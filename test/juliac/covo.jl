include("fixtures.jl")
include("report.jl")

# Adapted from BcubeTutorials.jl/src/covo/covo.jl.
# Copyright (c) 2023 bcube-project. MIT license, see LICENSE at the repository root.
using LinearAlgebra
using StaticArrays

const degree = 1 # FunctionSpace degree
const degquad = 2 * degree + 1
const γ = 1.4
const β = 0.2 # vortex intensity
const r = 287.15 # Perfect gaz constant
const T₀ = 300 # mean-flow temperature
const M₀ = 0.5 # mean-flow mach number
const ρ₀ = 1.0 # mean-flow density
const xvc = 0.0 # x-center of vortex
const yvc = 0.0 # y-center of vortex
const Rc = 0.005 # Charasteristic vortex radius
const c₀ = √(γ * r * T₀) # Sound velocity
const U₀ = M₀ * c₀ # mean-flow velocity
const V₀ = 0.0 # mean-flow velocity
const l = 0.05 # half-width of the domain

"""
    compute_residual(solution, V, params)

Assemble the volume, interior-face and two periodic-face residuals.
"""
function compute_residual(solution, V, params)
    u = get_fe_functions(solution)

    (; dΩ, dΓ, dΓ_perio_x, dΓ_perio_y) = params

    # face normals for each face domain (lazy, no computation at this step)
    nΓ = get_face_normals(dΓ)
    nΓ_perio_x = get_face_normals(dΓ_perio_x)
    nΓ_perio_y = get_face_normals(dΓ_perio_y)

    # flux residuals from faces for all variables
    function l(v)
        ∫(flux_Ω(u, v))dΩ +
        -∫(flux_Γ(u, v, nΓ))dΓ +
        -∫(flux_Γ(u, v, nΓ_perio_x))dΓ_perio_x +
        -∫(flux_Γ(u, v, nΓ_perio_y))dΓ_perio_y
    end

    return assemble_linear(l, V)
end

flux_Ω(u, v) = volume_flux ∘ (u, map(∇, v))
"""
    volume_flux(u, ∇v)

Contract the physical fluxes of the four fields with the test gradients.
"""
function volume_flux(u, ∇v)
    ρ, ρu, ρE, ϕ = u
    ∇λ_ρ, ∇λ_ρu, ∇λ_ρE, ∇λ_ϕ = ∇v

    vel = ρu ./ ρ
    ρuu = ρu * transpose(vel)
    p   = pressure(ρ, ρu, ρE, γ)

    flux_ρ  = ρu
    flux_ρu = ρuu + p * I
    flux_ρE = (ρE + p) .* vel
    flux_ϕ  = ϕ .* vel

    return ∇λ_ρ ⋅ flux_ρ + ∇λ_ρu ⊡ flux_ρu + ∇λ_ρE ⋅ flux_ρE + ∇λ_ϕ ⋅ flux_ϕ
end

flux_Γ(u, v, n) = flux_roe ∘ (side⁻(u), side⁺(u), jump(v), side⁻(n))

function flux_roe(ui, uj, δv, nij)
    nx, ny = nij
    ρ1, ρu1, ρE1, ϕ1 = ui
    ρ2, ρu2, ρE2, ϕ2 = uj
    δλ_ρ1, δλ_ρu1, δλ_ρE1, δλ_ϕ1 = δv
    ρux1, ρuy1 = ρu1
    ρux2, ρuy2 = ρu2

    # Closure
    u1 = ρux1 / ρ1
    v1 = ρuy1 / ρ1
    u2 = ρux2 / ρ2
    v2 = ρuy2 / ρ2
    p1 = pressure(ρ1, ρu1, ρE1, γ)
    p2 = pressure(ρ2, ρu2, ρE2, γ)

    H2 = (γ / (γ - 1)) * p2 / ρ2 + (u2 * u2 + v2 * v2) / 2.0
    H1 = (γ / (γ - 1)) * p1 / ρ1 + (u1 * u1 + v1 * v1) / 2.0

    R = √(ρ1 / ρ2)
    invR1 = 1.0 / (R + 1)
    uAv = (R * u1 + u2) * invR1
    vAv = (R * v1 + v2) * invR1
    Hav = (R * H1 + H2) * invR1
    cAv = √(abs((γ - 1) * (Hav - (uAv * uAv + vAv * vAv) / 2.0)))
    ecAv = (uAv * uAv + vAv * vAv) / 2.0

    λ1 = nx * uAv + ny * vAv
    λ3 = λ1 + cAv
    λ4 = λ1 - cAv

    d1 = ρ1 - ρ2
    d2 = ρ1 * u1 - ρ2 * u2
    d3 = ρ1 * v1 - ρ2 * v2
    d4 = ρE1 - ρE2

    # computation of the centered part of the flux
    flu11 = nx * ρ2 * u2 + ny * ρ2 * v2
    flu21 = nx * p2 + flu11 * u2
    flu31 = ny * p2 + flu11 * v2
    flu41 = H2 * flu11

    # Temp variables
    rc1 = (γ - 1) / cAv
    rc2 = (γ - 1) / cAv / cAv
    uq41 = ecAv / cAv + cAv / (γ - 1)
    uq42 = nx * uAv + ny * vAv

    fdc1 = max(λ1, 0.0) * (d1 + rc2 * (-ecAv * d1 + uAv * d2 + vAv * d3 - d4))
    fdc2 = max(λ1, 0.0) * ((nx * vAv - ny * uAv) * d1 + ny * d2 - nx * d3)
    fdc3 =
        max(λ3, 0.0) * (
            (-uq42 * d1 + nx * d2 + ny * d3) / 2.0 +
            rc1 * (ecAv * d1 - uAv * d2 - vAv * d3 + d4) / 2.0
        )
    fdc4 =
        max(λ4, 0.0) * (
            (uq42 * d1 - nx * d2 - ny * d3) / 2.0 +
            rc1 * (ecAv * d1 - uAv * d2 - vAv * d3 + d4) / 2.0
        )

    duv1 = fdc1 + (fdc3 + fdc4) / cAv
    duv2 = uAv * fdc1 + ny * fdc2 + (uAv / cAv + nx) * fdc3 + (uAv / cAv - nx) * fdc4
    duv3 = vAv * fdc1 - nx * fdc2 + (vAv / cAv + ny) * fdc3 + (vAv / cAv - ny) * fdc4
    duv4 =
        ecAv * fdc1 +
        (ny * uAv - nx * vAv) * fdc2 +
        (uq41 + uq42) * fdc3 +
        (uq41 - uq42) * fdc4

    v₁₂ = 0.5 * ((u1 + u2) * nx + (v1 + v2) * ny)
    fluxϕ = max(0.0, v₁₂) * ϕ1 + min(0.0, v₁₂) * ϕ2

    return (
        δλ_ρ1 * (flu11 + duv1) +
        δλ_ρu1 ⋅ (SA[flu21 + duv2, flu31 + duv3]) +
        δλ_ρE1 * (flu41 + duv4) +
        δλ_ϕ1 * (fluxϕ)
    )
end

function pressure(ρ::Number, ρu::AbstractVector, ρE::Number, γ)
    vel = ρu ./ ρ
    ρuu = ρu * transpose(vel)
    p = (γ - 1) * (ρE - tr(ρuu) / 2)
    return p
end

function covo!(q, dΩ, mass)

    # Intermediate vars
    Cₚ = γ * r / (γ - 1)

    r²(x) = ((x[1] .- xvc) .^ 2 + (x[2] .- yvc) .^ 2) ./ Rc^2
    # Temperature
    T(x) = T₀ .- β^2 * U₀^2 / (2 * Cₚ) .* exp.(-r²(x))
    # Velocity
    ux(x) = U₀ .- β * U₀ / Rc .* (x[2] .- yvc) .* exp.(-r²(x) ./ 2)
    uy(x) = V₀ .+ β * U₀ / Rc .* (x[1] .- xvc) .* exp.(-r²(x) ./ 2)
    # Density
    ρ(x) = ρ₀ .* (T(x) ./ T₀) .^ (1.0 / (γ - 1))
    # momentum
    ρu(x) = SA[ρ(x) * ux(x), ρ(x) * uy(x)]
    # Energy
    ρE(x) = ρ(x) * ((Cₚ / γ) .* T(x) + (ux(x) .^ 2 + uy(x) .^ 2) ./ 2)
    # Passive scalar
    ϕ(x) = Rc^2 * r²(x) < 0.01 ? exp(-r²(x) ./ 2) : 0.0

    f = map(PhysicalFunction, (ρ, ρu, ρE, ϕ))
    map(get_fe_functions(q), f, mass) do field, initial_condition, factorized_mass
        projection_l2!(field, initial_condition, dΩ; mass = factorized_mass)
    end
    return nothing
end

"""
    small_triquad()

Split the left column of the periodic rectangle into triangles. The east
and west boundaries pair quadrangles with triangles.
"""
function small_triquad()
    rectangle = small_rectangle(; half_width = l)
    triangle = Bcube.Tri3_t()
    quadrangle = Bcube.Quad4_t()
    cell_types = Union{typeof(triangle), typeof(quadrangle)}[
        triangle,
        triangle,
        quadrangle,
        triangle,
        triangle,
        quadrangle,
    ]
    cell_nodes = Bcube.Connectivity(
        [3, 3, 4, 3, 3, 4],
        [1, 2, 5, 1, 5, 4, 2, 3, 6, 5, 4, 5, 8, 4, 8, 7, 5, 6, 9, 8],
    )
    bc_nodes = Dict{String, Vector{Int}}()
    bc_nodes["West"] = [1, 4, 7]
    bc_nodes["East"] = [3, 6, 9]
    bc_nodes["South"] = [1, 2, 3]
    bc_nodes["North"] = [7, 8, 9]
    return Bcube.Mesh(Bcube.get_nodes(rectangle), cell_types, cell_nodes; bc_nodes)
end

"""
    check_covo(mesh, label, expected_dofs)

Report the mass matrix, projected state, residual and one Euler update
for the given periodic mesh.
"""
function check_covo(mesh, label, expected_dofs)
    U_sca = discontinuous_space(mesh)
    U_vec = discontinuous_space(mesh; size = 2)
    V_sca = TestFESpace(U_sca)
    V_vec = TestFESpace(U_vec)
    U = MultiFESpace(U_sca, U_vec, U_sca, U_sca)
    V = MultiFESpace(V_sca, V_vec, V_sca, V_sca)
    u = FEFunction(U)

    # Define measures for cell and interior face integrations
    dΩ = Measure(CellDomain(mesh), degquad)
    dΓ = Measure(InteriorFaceDomain(mesh), degquad)

    # Declare periodic boundary conditions and
    # create associated domains and measures
    periodicBCType_x = PeriodicBCType(Translation(SA[-2l, 0.0]), ("East",), ("West",))
    periodicBCType_y = PeriodicBCType(Translation(SA[0.0, 2l]), ("South",), ("North",))
    Γ_perio_x = BoundaryFaceDomain(mesh, periodicBCType_x)
    Γ_perio_y = BoundaryFaceDomain(mesh, periodicBCType_y)
    dΓ_perio_x = Measure(Γ_perio_x, degquad)
    dΓ_perio_y = Measure(Γ_perio_y, degquad)

    params = (dΩ = dΩ, dΓ = dΓ, dΓ_perio_x = dΓ_perio_x, dΓ_perio_y = dΓ_perio_y)

    # Select the sparse solver directly so the factorization type is concrete.
    scalar_mass = lu(Bcube.build_mass_matrix(U_sca, V_sca, dΩ))
    vector_mass = lu(Bcube.build_mass_matrix(U_vec, V_vec, dΩ))
    covo!(u, dΩ, (scalar_mass, vector_mass, scalar_mass, scalar_mass))
    mass = Bcube.build_mass_matrix(U, V, dΩ)
    residual = compute_residual(u, V, params)
    projected = get_dof_values(u)

    @assert size(mass) == (expected_dofs, expected_dofs)
    @assert length(projected) == length(residual) == expected_dofs
    @assert isapprox(sum(mass), 5 * (2l)^2; atol = 1e-12)
    @assert length(Bcube.indices(Γ_perio_x)) == length(Bcube.indices(Γ_perio_y)) == 2
    @assert any(!iszero, residual)
    # Use the benchmark CFL and the cell width of the underlying grid.
    time_step = 0.1 * l / (((1 + β) * U₀ + c₀) * (2 * degree + 1))
    updated = projected .+ time_step .* (lu(mass) \ residual)
    @assert any(!iszero, updated .- projected)

    report(label * " multifield mass", Matrix(mass))
    report(label * " projected initial state", projected)
    report(label * " residual", residual)
    report(label * " Euler update", updated)
end

function @main(args::Vector{String})
    check_covo(small_rectangle(; half_width = l), "Quad", 80)
    check_covo(small_triquad(), "TriQuad", 100)
    return 0
end
