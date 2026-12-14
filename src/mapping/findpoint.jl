abstract type AbstractPointFinderStrategy end
struct StrictPointFinderStrategy <: AbstractPointFinderStrategy end
struct ClosestPointFinderStrategy <: AbstractPointFinderStrategy end

struct PointFinder{T, M, S, C}
    tree::T
    mesh::M
    strategy::S
    c2c_n::C
end

"""
    PointFinder(mesh::AbstractMesh; strategy::AbstractPointFinderStrategy = ClosestPointFinderStrategy())

A `PointFinder` helps locating some arbitrary coordinates on a `Mesh`.
Given some coordinates `x`, the cell containing this point can be identified,
and a corresponding `CellPoint` can be built to evaluate `Bcube` lazy operators.

# Example
```julia
using Bcube

mesh = rectangle_mesh(10, 10)
pf = Bcube.PointFinder(mesh)
x = rand(2) # coordinates of a point in the (x, y) plane

icell = Bcube.find_cell_index(pf, x) # index of the cell containing x
cpoint = Bcube.find_cell_point(pf, x) # `CellPoint` corresponding to x

u = FEFunction(TrialFESpace(FunctionSpace(:Lagrange, 1), mesh))
Bcube.interpolate_at_point(pf, x, u) # interpolate u at x
```
"""
function PointFinder(
    mesh::AbstractMesh;
    strategy::AbstractPointFinderStrategy = ClosestPointFinderStrategy(),
)
    xc0 = get_cell_centers(mesh)
    xc = reshape(
        [xc0[n][idim] for n in 1:length(xc0) for idim in 1:spacedim(mesh)],
        spacedim(mesh),
        length(xc0),
    )
    tree = KDTree(xc; leafsize = 10)
    c2c_n = connectivity_cell2cell_by_nodes(mesh)
    PointFinder{typeof(tree), typeof(mesh), typeof(strategy), typeof(c2c_n)}(
        tree,
        mesh,
        strategy,
        c2c_n,
    )
end

"""
    find_cell_index(pf::PointFinder, x)

Return the index of the mesh cell containing the physical point `x`.

The search is performed with a kd-tree on the cell centers: the closest cell center is
tested first, then its neighbors (cells sharing a node), with `is_point_in_cell`. If none
of these cells contains `x`, the result depends on the strategy of `pf`:

* `ClosestPointFinderStrategy` (default): the index of the closest cell center is returned,
  even if `x` lies outside of this cell (and possibly outside of the mesh);
* `StrictPointFinderStrategy`: `missing` is returned.

See also [`find_cell_point`](@ref) and [`interpolate_at_point`](@ref).
"""
function find_cell_index(pf::PointFinder, x)
    idxs, dists = knn(pf.tree, x, 1)
    cellids = [idxs[1], pf.c2c_n[idxs[1]]...]
    for icell in cellids
        cinfo = CellInfo(pf.mesh, icell)
        cpoint = CellPoint(x, cinfo, PhysicalDomain())
        is_point_in_cell(cinfo, cpoint) && (return icell)
    end
    isa(pf.strategy, ClosestPointFinderStrategy) && (return idxs[1])
    return missing
end

"""
    find_cell_point(pf::PointFinder, x)

Build the `CellPoint` corresponding to the physical point `x`, i.e. the one attached to
the cell returned by [`find_cell_index`](@ref). The coordinates are kept as provided in
the `PhysicalDomain`.

Return `missing` if the strategy of `pf` is `StrictPointFinderStrategy` and `x` does not
belong to any cell of the mesh.
"""
function find_cell_point(pf::PointFinder, x)
    icell = find_cell_index(pf, x)
    ismissing(icell) && (return missing)
    CellPoint(x, CellInfo(pf.mesh, icell), Bcube.PhysicalDomain())
end

"""
    interpolate_at_point(pf::PointFinder, x::AbstractArray{<:Number}, u::Vararg{AbstractLazy, N})

Evaluate the lazy operator(s) `u` at the physical point `x`, using the `CellPoint` built by
[`find_cell_point`](@ref). Each operator is first materialized on the cell owning `x`, and
then evaluated on the cell point. This is for instance convenient to evaluate a `FEFunction`
or a `PhysicalFunction` at an arbitrary location.

If a single operator is provided, its value is returned. If several operators are provided,
a tuple containing the value of each of them is returned.

Return `missing` if no `CellPoint` can be built (see [`find_cell_point`](@ref)).
"""
function interpolate_at_point(
    pf::PointFinder,
    x::AbstractArray{<:Number},
    u::Vararg{AbstractLazy, N},
) where {N}
    cpoint = find_cell_point(pf, x)
    ismissing(cpoint) && (return missing)
    uᵢ = materialize(u, get_cellinfo(cpoint))
    return materialize(uᵢ, cpoint)
end

"""
    is_point_in_cell(cinfo, cpoint)

Indicate if `cpoint` lies inside the cell `cinfo`.

# Dev notes
This function triggers a call to `mapping_inv`. But `mapping_inv` may throw a `DomainError`
if the algorithm fails (bad convergence, ...).
Hence if a `DomainError` is catched during the evaluation of `change_domain`, it is assumed
that the point is outside the cell. If it's an other error type, an error is thrown.
"""
function is_point_in_cell(cinfo, cpoint)
    try
        cpoint_ref = change_domain(cpoint, ReferenceDomain())
        return is_point_in_shape(shape(celltype(cinfo)), get_coords(cpoint_ref))
    catch err
        @assert err isa DomainError
    end
    return false
end
