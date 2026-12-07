abstract type AbstractBCType end

struct DirichletBCType <: AbstractBCType end

struct NeumannBCType <: AbstractBCType end

struct PeriodicBCType{T <: AbstractAffineTransformation, T2, T3, T4} <: AbstractBCType
    transformation::T
    labels_master::T2
    labels_slave::T3
    tol::T4
end
@inline transformation(perio::PeriodicBCType) = perio.transformation
@inline labels_master(perio::PeriodicBCType) = perio.labels_master
@inline labels_slave(perio::PeriodicBCType) = perio.labels_slave
@inline get_tolerance(perio::PeriodicBCType) = perio.tol

function PeriodicBCType(
    transformation::AbstractAffineTransformation,
    label_master::Union{String, BoundaryName},
    label_slave::Union{String, BoundaryName},
    tol = 1e-9,
)
    return PeriodicBCType(transformation, (label_master,), (label_slave,), tol)
end

function PeriodicBCType(
    transformation::AbstractAffineTransformation,
    labels_master::Tuple{
        Union{String, BoundaryName},
        Vararg{Union{String, BoundaryName}, N},
    },
    labels_slave::Tuple{
        Union{String, BoundaryName},
        Vararg{Union{String, BoundaryName}, N},
    },
    tol = 1e-9,
) where {N}
    master = map(static_boundary_name, labels_master)
    slave = map(static_boundary_name, labels_slave)
    return PeriodicBCType{
        typeof(transformation),
        typeof(master),
        typeof(slave),
        typeof(tol),
    }(
        transformation,
        master,
        slave,
        tol,
    )
end

abstract type AbstractBoundaryCondition end

"""
    Structure representing a boundary condition. Its purpose is to be attached to geometric entities
    (nodes, faces, ...).
"""
struct BoundaryCondition{T, F} <: AbstractBoundaryCondition
    type::T # Dirichlet, Neumann, other? For the moment, this property is entirely free
    func::F # This is a function depending on space and time : func(x,t)
end
@inline apply(bnd::BoundaryCondition, x, t) = bnd.func(x, t)
@inline apply(bnd::BoundaryCondition, x) = bnd.func(x, 0.0)

@inline type(bnd::BoundaryCondition) = bnd.type
