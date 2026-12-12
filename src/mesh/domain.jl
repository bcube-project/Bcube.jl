abstract type AbstractSubDomain end

"""
A `SubDomain` groups a collection of mesh elements (cells, faces, …) that share
the same `elementType`.

The `indices` field stores the original mesh indices of
those elements. The optional `tag` can be used to differentiate multiple
sub‑domains of the same element type (e.g., for coloring or labeling). This
structure is primarily intended for internal organization of mesh entities
belonging to a `Domain`.
"""
struct SubDomain{A, E, I} <: AbstractSubDomain
    tag::A
    elementType::E
    indices::I
    offset::Int
end
get_tag(sdom::SubDomain) = sdom.tag
get_indices(sdom::SubDomain) = sdom.indices
get_element_type(sdom::SubDomain) = sdom.elementType
get_offset(sdom::SubDomain) = sdom.offset

"""
    build_subdomains_by_celltypes(mesh, indices)

Construct sub‑domains of a mesh grouped by cell type.

# Arguments
- `mesh`: the mesh from which cells are taken.
- `indices`: a collection of cell indices to be considered.

# Returns
A collection of `SubDomain` objects, each containing:
- a tag to identify groups of `SubDomain` (`tag=1` by default),
- the cell type,
- the list of indices belonging to that type.
"""
function build_subdomains_by_celltypes(mesh, indices)
    build_subdomains_by_celltypes(get_bcube_backend(mesh), mesh, indices)
end

function build_subdomains_by_celltypes(::AbstractBcubeBackend, mesh, indices)
    return group_subdomains(cells(mesh)[indices], indices)
end

"""
    group_subdomains(element_types::AbstractVector, indices)

Group the indices by their corresponding element types. Return a vector of
`SubDomain`s tagged with `1`, ordered by first occurrence of each type. Each
group preserves the input order of its indices. Its offset is the number of
indices in the preceding groups.

JuliaC needs the collection type to be known independently of the number of
groups. For example, `tuple(unique(element_types)...)` produces
`(Quad4_t(),)` for a nonempty selection of quadrangles, but inference yields
`Tuple{Vararg{Quad4_t}}` since an empty selection can produce `()`.
The unknown tuple length prevents JuliaC from resolving the following `map`.
The vector retains the same type for either selection.
"""
function group_subdomains(element_types::AbstractVector{E}, indices) where {E}
    types = E[]
    I = eltype(indices)
    groups = Vector{I}[]
    for (element_type, index) in zip(element_types, indices)
        position = findfirst(candidate -> candidate == element_type, types)
        if position === nothing
            push!(types, element_type)
            push!(groups, [index])
        else
            push!(groups[position], index)
        end
    end

    offset = 0
    subdomains = Vector{SubDomain{Int, E, Vector{I}}}(undef, length(types))
    for position in eachindex(types)
        group = groups[position]
        subdomains[position] =
            SubDomain{Int, E, Vector{I}}(1, types[position], group, offset)
        offset += length(group)
    end
    return subdomains
end

"""
    domain_tags(subdomains, backend::AbstractBcubeBackend)

Return the distinct tags in first-occurrence order. CPU groups created by
`group_subdomains` all have tag `1`. A range represents both zero and one tag
with the same type.
"""
domain_tags(subdomains, ::AbstractBcubeBackend) = tuple(unique(map(get_tag, subdomains))...)
function domain_tags(subdomains::Vector{<:SubDomain{Int}}, ::BcubeBackendCPUSerial)
    return 1:Int(!isempty(subdomains))
end

"""
    build_subdomains_by_facetypes(mesh, indices)

Construct sub‑domains of a mesh grouped by face type (including adjacent cell types).

# Arguments
- `mesh`: the mesh containing the faces.
- `indices`: a collection of face indices to be considered.

# Returns
A collection of `SubDomain` objects, each containing:
- a tag to identify groups of `SubDomain` (`tag=1` by default),
- a tuple `(face_type, cell_type₁, cell_type₂)` describing the face and its neighboring cells,
- the list of indices belonging to that tuple.
"""
function build_subdomains_by_facetypes(mesh, indices)
    build_subdomains_by_facetypes(get_bcube_backend(mesh), mesh, indices)
end

function build_subdomains_by_facetypes(::AbstractBcubeBackend, mesh, indices)
    facetypes = faces(mesh)
    celltypes = cells(mesh)
    face_cells = connectivities_indices(mesh, :f2c)
    F, C = eltype(facetypes), eltype(celltypes)
    # Each face in a Mesh has one or two adjacent cells.
    types = Vector{Union{Tuple{F, C}, Tuple{F, C, C}}}(undef, length(indices))
    for (position, face) in enumerate(indices)
        adjacent_cells = face_cells[face]
        @assert 1 ≤ length(adjacent_cells) ≤ 2 "A face must have one or two adjacent cells"
        face_type = facetypes[face]
        first_cell = celltypes[adjacent_cells[1]]
        if length(adjacent_cells) == 1
            types[position] = (face_type, first_cell)
        else
            types[position] = (face_type, first_cell, celltypes[adjacent_cells[2]])
        end
    end
    return group_subdomains(types, indices)
end

"""
    build_subdomains_periodic_by_facetypes(mesh, perio_cache)

Construct sub‑domains for periodic boundaries, grouped by face type (including adjacent cell types).

# Arguments
- `mesh`: the mesh on which the periodic boundary is defined.
- `perio_cache`: a cache tuple returned by `compute_periodicity`, containing at least
  `bnd_f2c` (boundary face to cell connectivity) and `bnd_ftypes` (boundary face types).

# Returns
A vector of `SubDomain` objects, grouped in order of first occurrence of
the tuple `(face_type, cell_type₁, cell_type₂)`. Each group has tag `1`
and contains indices into the periodic face cache.
"""
function build_subdomains_periodic_by_facetypes(mesh, perio_cache)
    (; bnd_f2c, bnd_ftypes) = perio_cache
    celltypes = cells(mesh)
    indices = eachindex(bnd_ftypes)
    F, C = eltype(bnd_ftypes), eltype(celltypes)
    types = Vector{Tuple{F, C, C}}(undef, length(indices))
    for index in indices
        types[index] = (
            bnd_ftypes[index],
            celltypes[bnd_f2c[index, 1]],
            celltypes[bnd_f2c[index, 2]],
        )
    end
    return group_subdomains(types, indices)
end

"""
An `AbstractDomain` designates any set of entities from a mesh. For instance a set of
cells, a set of faces etc.
"""
abstract type AbstractDomain{M <: AbstractMesh} end

@inline get_subdomains(domain::AbstractDomain) = domain.subdomains
@inline get_mesh(domain::AbstractDomain) = domain.mesh
function get_nelements(domain::AbstractDomain)
    mapreduce(length ∘ get_indices, +, get_subdomains(domain))
end
function indices(domain::AbstractDomain)
    reduce(vcat, map(get_indices, get_subdomains(domain)))
end
@inline topodim(::AbstractDomain) = error("undefined")
@inline codimension(d::AbstractDomain) = topodim(get_mesh(d)) - topodim(d)
LazyOperators.pretty_name(domain::AbstractDomain) = "AbstractDomain"
get_unique_tags(domains::AbstractDomain) = domains.uniqueTags

"""
    get_bcube_backend(domain::AbstractDomain)

Return the Bcube backend associated with the mesh underlying the given `AbstractDomain`.
"""
function get_bcube_backend(domain::AbstractDomain)
    get_bcube_backend(get_mesh(domain))
end

function get_subdomains(domain::AbstractDomain, tag, f = sdom -> get_tag(sdom) == tag)
    filter(f, get_subdomains(domain))
end

abstract type AbstractCellDomain{M, I} <: AbstractDomain{M} end

"""
A `CellDomain` is a representation of the cells of a mesh. It's primary
purpose is to represent a domain to integrate over.

# Constructors
* `CellDomain(mesh::Mesh)`
* `CellDomain(mesh::Mesh, indices)`

# Examples
```julia-repl
julia> mesh = rectangle_mesh(10, 10)
julia> Ω_all = CellDomain(mesh)
julia> selectedCells = [1,3,5,6]
julia> Ω_selected = CellDomain(mesh, selectedCells)
```

!!! tip
    To create a `CellDomain` from a geometrical criterion, use first [`identify_cells`](@ref)
    to obtain the corresponding indices.
"""
struct CellDomain{M, SD, T} <: AbstractCellDomain{M, I}
    mesh::M
    subdomains::SD
    uniqueTags::T
end
@inline topodim(d::CellDomain) = topodim(get_mesh(d))

CellDomain(mesh::AbstractMesh, indices) = CellDomain(parent(mesh), indices)
CellDomain(mesh::AbstractMesh) = CellDomain(mesh, 1:ncells(mesh))
function CellDomain(mesh::Mesh, indices::AbstractVector{<:Integer})
    build_cell_domain(mesh, indices)
end

function build_cell_domain(mesh, indices)
    subdomains = build_subdomains_by_celltypes(mesh, indices)
    tags = domain_tags(subdomains, get_bcube_backend(mesh))
    CellDomain(mesh, subdomains, tags)
end

LazyOperators.pretty_name(domain::CellDomain) = "CellDomain"

abstract type AbstractFaceDomain{M} <: AbstractDomain{M} end

struct InteriorFaceDomain{M, SD, T} <: AbstractFaceDomain{M}
    mesh::M
    subdomains::SD
    uniqueTags::T
end
@inline topodim(d::InteriorFaceDomain) = topodim(get_mesh(d)) - 1
InteriorFaceDomain(mesh::AbstractMesh) = InteriorFaceDomain(parent(mesh))
InteriorFaceDomain(mesh::Mesh) = InteriorFaceDomain(mesh, inner_faces(mesh))
function InteriorFaceDomain(mesh::Mesh, indices::AbstractVector{<:Integer})
    subdomains = build_subdomains_by_facetypes(mesh, indices)
    tags = domain_tags(subdomains, get_bcube_backend(mesh))
    InteriorFaceDomain(mesh, subdomains, tags)
end
LazyOperators.pretty_name(domain::InteriorFaceDomain) = "InteriorFaceDomain"

struct AllFaceDomain{M, SD, T} <: AbstractFaceDomain{M}
    mesh::M
    subdomains::SD
    uniqueTags::T
end
@inline topodim(d::AllFaceDomain) = topodim(get_mesh(d)) - 1
AllFaceDomain(mesh::AbstractMesh) = AllFaceDomain(mesh, 1:nfaces(mesh))
function AllFaceDomain(mesh::AbstractMesh, indices)
    subdomains = build_subdomains_by_facetypes(mesh, indices)
    tags = domain_tags(subdomains, get_bcube_backend(mesh))
    AllFaceDomain(mesh, subdomains, tags)
end
LazyOperators.pretty_name(domain::AllFaceDomain) = "AllFaceDomain"

struct BoundaryFaceDomain{M, BC, L, C, SD, T} <: AbstractFaceDomain{M}
    mesh::M
    bc::BC
    labels::L
    cache::C
    subdomains::SD
    uniqueTags::T
end
@inline get_mesh(d::BoundaryFaceDomain) = d.mesh
@inline topodim(d::BoundaryFaceDomain) = topodim(get_mesh(d)) - 1
@inline bctype(::BoundaryFaceDomain{M, BC}) where {M, BC} = BC
@inline get_bc(d::BoundaryFaceDomain) = d.bc
@inline get_cache(d::BoundaryFaceDomain) = d.cache
LazyOperators.pretty_name(domain::BoundaryFaceDomain) = "BoundaryFaceDomain"

indices(d::BoundaryFaceDomain) = get_cache(d)

function BoundaryFaceDomain(mesh::Mesh, bc::PeriodicBCType)
    cache = compute_periodicity(
        mesh,
        labels_master(bc),
        labels_slave(bc),
        transformation(bc),
        get_tolerance(bc),
    )
    labels = BoundaryName[]
    for label in (labels_master(bc)..., labels_slave(bc)...)
        label in labels || push!(labels, label)
    end
    subdomains = build_subdomains_periodic_by_facetypes(mesh, cache)
    tags = domain_tags(subdomains, get_bcube_backend(mesh))
    BoundaryFaceDomain{
        typeof(mesh),
        typeof(bc),
        typeof(labels),
        typeof(cache),
        typeof(subdomains),
        typeof(tags),
    }(
        mesh,
        bc,
        labels,
        cache,
        subdomains,
        tags,
    )
end

function indices(d::BoundaryFaceDomain{M, <:PeriodicBCType}) where {M}
    return eachindex(get_cache(d).bnd_ftypes)
end

"""
    compute_periodicity(mesh, labels1, labels2, A, tol = 1e-9)

Find periodic face connectivities such as :
(faces of `labels2`) = A(faces of `labels1`)

`A` is the geometric transformation (translation, rotation) between the
two limits in relation.
"""
function compute_periodicity(mesh, labels1, labels2, A, tol = 1e-9)
    # Smoke test : it's easy to set a wrong transformation and the error obtained later on is hard to debug
    @assert length(A(get_coords(first(get_nodes(mesh))))) == spacedim(mesh) "Input periodic transformation does not respect mesh space dimensions"

    # Get cell -> node connectivity
    c2n = connectivities_indices(mesh, :c2n)

    # Get face -> node connectivity
    f2n = connectivities_indices(mesh, :f2n)

    # Get face -> cell connectivity
    f2c = connectivities_indices(mesh, :f2c)

    # Boundary faces
    bndfaces1 = vcat(map(label -> boundary_faces(mesh, label), labels1)...)
    bndfaces2 = vcat(map(label -> boundary_faces(mesh, label), labels2)...)
    nbnd2 = length(bndfaces2)

    # Allocate result
    bnd_f2n1 = [zero(f2n[iface]) for iface in bndfaces1]
    bnd_f2n2 = [zero(f2n[iface]) for iface in bndfaces2]
    bnd_f2c = zeros(Int, nbnd2, 2) # Adjacent cells for each bnd face
    facetypes = faces(mesh)
    bnd_ftypes = Vector{eltype(facetypes)}(undef, nbnd2)

    # Loop over bnd faces
    for (i, iface) in enumerate(bndfaces2)
        icell = f2c[iface][1]
        fnodesᵢ = get_nodes(mesh, f2n[iface])
        #sideᵢ = cell_side(celltypes[icell], c2n[icell], f2n[iface])
        Mᵢ = center(fnodesᵢ)
        # compute a characteristic length :
        Δxᵢ = distance(center(get_nodes(mesh, c2n[icell])), Mᵢ)
        Δxᵢ *= sqrt(spacedim(mesh))
        isfind = false
        dmin = Inf

        for (j, jface) in enumerate(bndfaces1)
            jcell = f2c[jface][1]
            fnodesⱼ = get_nodes(mesh, f2n[jface])
            #sideⱼ = cell_side(celltypes[jcell], c2n[jcell], f2n[jface])
            Mⱼ = center(fnodesⱼ)

            # compute image point
            Mⱼ_bis = Node(A(get_coords(Mⱼ)))

            # Centers must be identical
            d = norm(get_coords(Mᵢ) .- get_coords(Mⱼ_bis))
            dmin = min(dmin, d)
            if d ≤ tol * Δxᵢ
                bnd_f2n1[i] = f2n[iface]
                bnd_f2n2[i] = f2n[jface]

                bnd_ftypes[i] = facetypes[iface]

                bnd_f2c[i, 1] = icell
                bnd_f2c[i, 2] = jcell

                # Stop looking for face in relation
                isfind = true
                break
            end
        end
        if isfind === false
            error(
                "Could not match periodic face $iface. " *
                "Closest distance $dmin exceeds the threshold $(tol * Δxᵢ). " *
                "Required tolerance: $(dmin / Δxᵢ).",
            )
        end
    end

    bnd_f2f = zeros(eltype(bndfaces2), length(f2c))
    for (i, iface) in enumerate(bndfaces2)
        bnd_f2f[iface] = i
    end

    # node to node relation
    bnd_n2n = zeros(eltype(bndfaces2), length(f2c))
    for (_f2c, _f2n1, _f2n2) in zip(bnd_f2c, bnd_f2n1, bnd_f2n2)
        # distance between face center and adjacent cell center
        Δx = distance(center(get_nodes(mesh, c2n[_f2c[1]])), center(get_nodes(mesh, _f2n1)))
        Δx *= sqrt(spacedim(mesh))

        for i in _f2n1
            isfind = false
            Mᵢ = get_nodes(mesh, i)
            dmin = Inf
            for j in _f2n2
                Mⱼ = get_nodes(mesh, j)
                # compute image point
                Mⱼ_bis = Node(A(get_coords(Mⱼ)))
                d = norm(get_coords(Mᵢ) .- get_coords(Mⱼ_bis))
                dmin = min(dmin, d)
                if d ≤ tol * Δx
                    bnd_n2n[i] = j
                    bnd_n2n[j] = i
                    # Stop looking for face in relation
                    isfind = true
                    break
                end
            end
            if !isfind
                error(
                    "Could not match periodic node $i. " *
                    "Closest distance $dmin exceeds the threshold $(tol * Δx). " *
                    "Required tolerance: $(dmin / Δx).",
                )
            end
        end
    end

    bnd_f2n1 = Connectivity(bnd_f2n1)
    bnd_f2n2 = Connectivity(bnd_f2n2)

    # Retain only relevant faces
    return (;
        bnd_f2f,
        bnd_f2n1,
        bnd_f2n2,
        bnd_f2c,
        bnd_ftypes,
        bnd_n2n,
        bndfaces1,
        bndfaces2,
        tol,
    )
end

"""
    BoundaryFaceDomain(mesh)
    BoundaryFaceDomain(mesh, label::String)
    BoundaryFaceDomain(mesh, labels::Tuple{String, Vararg{String}})
    BoundaryFaceDomain(mesh::Mesh, bc::PeriodicBCType)

Build a `BoundaryFaceDomain` corresponding to the boundaries designated by one
or several labels (=names).

If no label is provided, all the `BoundaryFaceDomain` corresponds
to all the boundary faces.
"""
function BoundaryFaceDomain(
    mesh::Mesh,
    labels::Tuple{Union{String, BoundaryName}, Vararg{Union{String, BoundaryName}}},
)
    names = map(static_boundary_name, labels)
    bndfaces = vcat(map(name -> boundary_faces(mesh, name), names)...)
    cache = bndfaces
    bc = nothing
    subdomains = build_subdomains_by_facetypes(mesh, bndfaces)
    tags = domain_tags(subdomains, get_bcube_backend(mesh))
    BoundaryFaceDomain{
        typeof(mesh),
        typeof(bc),
        typeof(names),
        typeof(cache),
        typeof(subdomains),
        typeof(tags),
    }(
        mesh,
        bc,
        names,
        cache,
        subdomains,
        tags,
    )
end
function BoundaryFaceDomain(mesh::AbstractMesh, label::Union{String, BoundaryName})
    BoundaryFaceDomain(mesh, (label,))
end
function BoundaryFaceDomain(mesh::AbstractMesh)
    labels = values(boundary_names(mesh))
    @assert length(labels) > 0 "The mesh must include at least one boundary name in order to create a BoundaryFaceDomain."
    BoundaryFaceDomain(mesh, labels)
end
function BoundaryFaceDomain(mesh::AbstractMesh, args...; kwargs...)
    parent_mesh = parent(mesh)
    parent_mesh === mesh && throw(MethodError(BoundaryFaceDomain, (mesh, args...)))
    return BoundaryFaceDomain(parent_mesh, args...; kwargs...)
end

"""
    abstract type AbstractDomainIndex

# Devs notes
All subtypes should implement the following functions:
- `get_element_type(::AbstractDomainIndex)`
"""
abstract type AbstractDomainIndex end

abstract type AbstractCellInfo <: AbstractDomainIndex end

struct CellInfo{C <: AbstractEntityType, N, CN} <: AbstractCellInfo
    icell::Int
    ctype::C
    nodes::N # List/array of the cell `Node`s
    c2n::CN # Global indices of the nodes composing the cell
end
function CellInfo(icell, ctype, nodes, c2n)
    CellInfo{typeof(ctype), typeof(nodes), typeof(c2n)}(icell, ctype, nodes, c2n)
end
@inline cellindex(c::CellInfo) = c.icell
@inline celltype(c::CellInfo) = c.ctype
@inline nodes(c::CellInfo) = c.nodes
@inline get_nodes_index(c::CellInfo) = c.c2n
get_element_type(c::CellInfo) = celltype(c)
get_element_index(c::CellInfo) = cellindex(c)

""" Legacy constructor for CellInfo : no information about node indices """
CellInfo(icell, ctype, nodes) = CellInfo(icell, ctype, nodes, nothing)

"""
    CellInfo(mesh, icell)

DEBUG constructor for `icell`-th cell of `mesh`. For performance issues, don't use this version
in production.
"""
function CellInfo(mesh, icell)
    c2n = connectivities_indices(mesh, :c2n)
    _c2n = c2n[icell]
    celltypes = cells(mesh)

    return CellInfo(icell, celltypes[icell], get_nodes(mesh, _c2n), _c2n)
end

abstract type AbstractCellSide <: AbstractDomainIndex end

struct CellSide{C, N, CN} <: AbstractCellSide
    icell::Int
    iside::Int
    ctype::C
    nodes::N
    c2n::CN
end
function CellSide(icell, iside, ctype, nodes, c2n)
    CellSide{typeof(ctype), typeof(nodes), typeof(c2n)}(icell, iside, ctype, nodes, c2n)
end
@inline cellindex(c::CellSide) = c.icell
@inline cellside(c::CellSide) = c.iside
@inline celltype(c::CellSide) = c.ctype
@inline nodes(c::CellSide) = c.nodes
@inline cell2nodes(c::CellSide) = c.c2n
get_element_type(c::CellSide) = celltype(c)
get_element_index(c::CellSide) = cellindex(c)

abstract type AbstractFaceInfo <: AbstractDomainIndex end

"""
    FaceInfo{CN<:CellInfo,CP<:Union{CellInfo,Nothing},FT,FN,F2N,I}

Type describing a face as the common side of two adjacent cells.
`CellInfo` of cells from both sides is stored with
the local side index of the face relative to each adjacent cell.

`iface` is the mesh-face-index (and not the domain-face-index).

# Remark:
- For boundary face with no periodic condition, positive cell side info
are duplicate from the negative ones.
- For performance reason (type stability), nodes and type of the face
is stored explicitely in `FaceInfo` even if it could have been
computed by collecting info from the side of the negative or positive cells.
- For GPU compatibility, it has been necessary to introduce two additional type
parameters, namely `CSN` and `CSP` whereas in practice `CSN == CSP == Int`
(bmxam : I've done multiple tests and this is the only solution I have for now.
But I don't understand this solution and this might not be necessary)
"""
struct FaceInfo{CN <: CellInfo, CP <: Union{CellInfo, Nothing}, CSN, CSP, FT, FN, F2N, I} <:
       AbstractFaceInfo
    cellinfo_n::CN
    cellinfo_p::CP
    cellside_n::CSN
    cellside_p::CSP
    faceType::FT
    faceNodes::FN
    f2n::F2N
    iface::I
end

"""
    FaceInfo(
        cellinfo_n::CellInfo,
        cellinfo_p::CellInfo,
        faceType,
        faceNodes,
        f2n::AbstractVector,
        iface,
    )

Face info constructor. Cell sides are computed automatically.
"""
function FaceInfo(
    cellinfo_n::CellInfo,
    cellinfo_p::Union{CellInfo, Nothing},
    faceType,
    faceNodes,
    f2n::AbstractVector,
    iface,
)
    cellside_n = cell_side(celltype(cellinfo_n), get_nodes_index(cellinfo_n), f2n)
    if isa(cellinfo_p, CellInfo)
        cellside_p = cell_side(celltype(cellinfo_p), get_nodes_index(cellinfo_p), f2n)
    else
        cellside_p = nothing
    end
    # Rq bmxam : I have to comment this block for GPU compatibility
    #    if cellside_n === nothing || cellside_p === nothing
    #        printstyled("\n=== ERROR in FaceInfo ===\n"; color = :red)
    #        @show cellside_n
    #        @show cellside_p
    #        @show celltype(cellinfo_n)
    #        @show get_nodes_index(cellinfo_n)
    #        @show celltype(cellinfo_p)
    #        @show get_nodes_index(cellinfo_p)
    #        @show faceType
    #        @show faceNodes
    #        @show f2n
    #        error("Invalid cellside in `FaceInfo`")
    #    end
    FaceInfo(
        cellinfo_n,
        cellinfo_p,
        cellside_n,
        cellside_p,
        faceType,
        faceNodes,
        f2n,
        iface,
    )
end

"""
DEBUG `FaceInfo` constructor for `kface`-th cell of `mesh`. For performance issues, don't use this
version in production.
"""
function FaceInfo(mesh::Mesh, kface::Int)
    f2n = connectivities_indices(mesh, :f2n)
    f2c = connectivities_indices(mesh, :f2c)

    _f2n = f2n[kface]
    fnodes = get_nodes(mesh, _f2n)
    ftype = faces(mesh)[kface]

    cellinfo_n = CellInfo(mesh, f2c[kface][1])
    hasOppositeSide = length(f2c[kface]) > 1
    cellinfo_p = hasOppositeSide ? CellInfo(mesh, f2c[kface][2]) : nothing

    return FaceInfo(cellinfo_n, cellinfo_p, ftype, fnodes, _f2n, kface)
end

nodes(faceInfo::FaceInfo) = faceInfo.faceNodes
facetype(faceInfo::FaceInfo) = faceInfo.faceType
faceindex(faceInfo::FaceInfo) = faceInfo.iface
get_cellinfo_n(faceInfo::FaceInfo) = faceInfo.cellinfo_n
function get_cellinfo_p(faceInfo::FaceInfo)
    assert_has_opposite_side(faceInfo)
    faceInfo.cellinfo_p
end
@inline get_nodes_index(faceInfo::FaceInfo) = faceInfo.f2n
get_cell_side_n(faceInfo::FaceInfo) = faceInfo.cellside_n
function get_cell_side_p(faceInfo::FaceInfo)
    assert_has_opposite_side(faceInfo)
    faceInfo.cellside_p
end
get_element_type(f::FaceInfo) = facetype(f)
get_element_index(f::FaceInfo) = faceindex(f)

"""
Return the opposite side of the `FaceInfo` : cellside "n" because cellside "p"

Only defined for `FaceInfo` with two `CellInfo`
"""
function opposite_side(fInfo::FaceInfo)
    assert_has_opposite_side(fInfo)
    return FaceInfo(
        get_cellinfo_p(fInfo),
        get_cellinfo_n(fInfo),
        get_cell_side_p(fInfo),
        get_cell_side_n(fInfo),
        facetype(fInfo),
        nodes(fInfo),
        get_nodes_index(fInfo),
        faceindex(fInfo),
    )
end

"""
    has_opposite_side(fInfo::FaceInfo)

Indicate if the `FaceInfo` has an opposite side, i.e if the corresponding face has two sides.

For instance all internal mesh faces have two sides, while boundary faces (not periodic) have
only one side.
"""
has_opposite_side(fInfo::FaceInfo{<:CellInfo, <:CellInfo}) = true
has_opposite_side(fInfo::FaceInfo{<:CellInfo, Nothing}) = false

function assert_has_opposite_side(
    fInfo::FaceInfo,
    msg::String = "Cannot materialize on Side⁺ of a FaceInfo that does not have an opposite side",
)
    @assert has_opposite_side(fInfo) "$(msg)"
end

"""
    get_face_normals(::AbstractFaceDomain)
    get_face_normals(::Measure{<:AbstractFaceDomain})

Return a LazyOperator representing a face normal
"""
get_face_normals(::AbstractFaceDomain) = FaceNormal()

"""
    get_cell_normals(::AbstractMesh)
    get_cell_normals(::AbstractCellDomain)
    get_cell_normals(::Measure{<:AbstractCellDomain})

Return a LazyOperator representing a cell normal in the context of hypersurfaces (see [`cell_normal`](@ref) for more details)

"""
function get_cell_normals(domain::AbstractCellDomain)
    mesh = get_mesh(domain)
    @assert topodim(mesh) < spacedim(mesh) "get_cell_normals on a CellDomain has only sense when dealing with hypersurface, maybe you confused it with get_face_normals?"
    return CellNormal()
end

get_cell_normals(mesh::Mesh) = get_cell_normals(CellDomain(mesh))

abstract type AbstractDomainIterator{D <: AbstractDomain} end
get_domain(iter::AbstractDomainIterator) = iter.domain
Base.iterate(::AbstractDomainIterator) = error("to be defined")
Base.iterate(::AbstractDomainIterator, state) = error("to be defined")
Base.eltype(::AbstractDomainIterator) = error("to be defined")
Base.length(iter::AbstractDomainIterator) = length(indices(get_domain(iter)))
Base.firstindex(::AbstractDomainIterator) = 1
Base.getindex(::AbstractDomainIterator, i) = error("to be defined")

struct DomainIterator{D <: AbstractDomain} <: AbstractDomainIterator{D}
    domain::D
end

Base.eltype(::DomainIterator{<:AbstractCellDomain}) = CellInfo
Base.eltype(::DomainIterator{<:AbstractFaceDomain}) = FaceInfo

function Base.iterate(iter::DomainIterator, i::Integer = 1)
    a = getindex(iter, i)
    if a === nothing
        return nothing
    else
        return a, i + 1
    end
end

function Base.getindex(iter::DomainIterator, i)
    domain = get_domain(iter)
    offset = 0
    for subdomain in get_subdomains(domain)
        if i ≤ offset + length(get_indices(subdomain))
            return _get_index(domain, subdomain, i - offset)
        else
            offset += length(get_indices(subdomain))
        end
    end
    return nothing
end

"""
A `DomainIteratorByTags` is a helper to iterate over a `Domain` by iterating
over groups of `SubDomain`s sharing the same tag. This helps applying type-stable
operations on the elements of the `Domain`.
"""
struct DomainIteratorByTags{D <: AbstractDomain} <: AbstractDomainIterator{D}
    domain::D
end

Base.eltype(::DomainIteratorByTags) = SubDomain

Base.length(iter::DomainIteratorByTags) = length(get_unique_tags(iter.domain))

function Base.iterate(iter::DomainIteratorByTags, i::Integer = 1)
    domain = get_domain(iter)
    tags = get_unique_tags(domain)
    if i > length(tags)
        return nothing
    else
        return get_subdomains(domain, tags[i]), i + 1
    end
end

function Base.getindex(iter::DomainIteratorByTags, i)
    domain = get_domain(iter)
    offset = 0
    for subdomain in get_subdomains(domain)
        if i ≤ offset + length(get_indices(subdomain))
            return _get_index(domain, subdomain, i - offset)
        else
            offset += length(get_indices(subdomain))
        end
    end
    return nothing
end

struct SubDomainIterator{D <: AbstractDomain, SD <: AbstractSubDomain} <:
       AbstractDomainIterator{D}
    domain::D
    subdomain::SD
end

Base.eltype(a::SubDomainIterator) = eltype(a[1])
Base.length(iter::SubDomainIterator) = length(get_indices(iter.subdomain))

function Base.iterate(iter::SubDomainIterator, i::Integer = 1)
    if i > length(get_indices(iter.subdomain))
        return nothing
    else
        return _get_index(iter.domain, iter.subdomain, i), i + 1
    end
end

function Base.getindex(iter::SubDomainIterator, i)
    indexDomain = get_offset(iter.subdomain) + i
    _get_index(iter.domain, iter.subdomain, i), indexDomain, i
end

"""
Get `i`th element of the subdomain.
"""
function _get_index(domain::D, subdomain, i::Integer) where {D <: AbstractCellDomain}
    mesh = get_mesh(domain)
    ctype = get_element_type(subdomain)
    icell = get_indices(subdomain)[i]
    _get_cellinfo(mesh, ctype, icell)
end
function _get_cellinfo(mesh::M, ctype, icell) where {M <: AbstractMesh}
    c2n = connectivities_indices(mesh, :c2n)
    n_nodes = Val(nnodes(ctype))
    _c2n = c2n[icell, n_nodes]
    cnodes = get_nodes(mesh, _c2n)
    CellInfo(icell, ctype, cnodes, _c2n)
end

function _get_index(domain::D, subdomain, i::Integer) where {D <: AbstractFaceDomain}
    iface = get_indices(subdomain)[i]
    mesh = get_mesh(domain)
    f2n = connectivities_indices(mesh, :f2n)

    ftype, = get_element_type(subdomain)
    cellinfo1, cellinfo2 = _get_face_cellinfo(domain, subdomain, iface)

    n_fnodes = Val(nnodes(ftype))
    _f2n = f2n[iface, n_fnodes]
    fnodes = get_nodes(mesh, _f2n)
    FaceInfo(cellinfo1, cellinfo2, ftype, fnodes, _f2n, iface)
end

"""
    _get_face_cellinfo(domain::AbstractFaceDomain, subdomain, iface)

For a given face (of an `AbstractFaceDomain`), return the two `CellInfo` from
the negative and the positive side of the face, as well as a boolean indicating
if the face really has two sides ( `false` for a BoundaryFaceDomain not periodic
for instance).
"""
function _get_face_cellinfo(domain::InteriorFaceDomain, subdomain, iface)
    mesh = get_mesh(domain)
    icell1, icell2 = connectivities_indices(mesh, :f2c)[iface]
    _, ctype1, ctype2 = get_element_type(subdomain)
    cellinfo1 = _get_cellinfo(mesh, ctype1, icell1)
    cellinfo2 = _get_cellinfo(mesh, ctype2, icell2)
    return cellinfo1, cellinfo2
end

function _get_face_cellinfo(domain::BoundaryFaceDomain, subdomain, iface::Integer)
    mesh = get_mesh(domain)
    f2c = connectivities_indices(mesh, :f2c)
    icell1, = f2c[iface]
    _, ctype1, = get_element_type(subdomain)
    cellinfo1 = _get_cellinfo(mesh, ctype1, icell1)
    return cellinfo1, nothing
end

function _get_index(
    domain::BoundaryFaceDomain{M, <:PeriodicBCType},
    subdomain,
    i::Integer,
) where {M}
    mesh = get_mesh(domain)
    c2n = connectivities_indices(mesh, :c2n)
    iface = get_indices(subdomain)[i]
    ftype, ctype1, ctype2 = get_element_type(subdomain)

    # TODO : add a specific API for the domain cache:
    perio_cache = get_cache(domain)
    perio_trans = transformation(get_bc(domain))

    icell1 = perio_cache.bnd_f2c[iface, 1]
    icell2 = perio_cache.bnd_f2c[iface, 2]

    cellinfo1 = _get_cellinfo(mesh, ctype1, icell1)

    nnodes_j = Val(nnodes(ctype2))
    _c2n_j = c2n[icell2, nnodes_j]
    cnodes_j = get_nodes(mesh, _c2n_j) # to be removed when function barrier is used
    cnodes_j_perio = map(node -> Node(perio_trans(get_coords(node))), cnodes_j)

    # Build c2n for cell j with nodes indices taken from cell i
    # for those that are shared on the periodic BC:
    _c2n_j_perio =
        map(k -> (perio_cache.bnd_n2n[k] == 0) ? k : perio_cache.bnd_n2n[k], _c2n_j)
    cellinfo2 = CellInfo(icell2, ctype2, cnodes_j_perio, _c2n_j_perio)

    # # Face info
    nnodes_f = Val(nnodes(ftype))
    fnodes = get_nodes(mesh, perio_cache.bnd_f2n1[iface, nnodes_f])
    cside_i = cell_side(
        celltype(cellinfo1),
        get_nodes_index(cellinfo1),
        perio_cache.bnd_f2n1[iface, nnodes_f],
    )
    cside_j = cell_side(celltype(cellinfo2), _c2n_j, perio_cache.bnd_f2n2[iface, nnodes_f])
    _f2n = perio_cache.bnd_f2n1[iface, nnodes_f]

    return FaceInfo(
        cellinfo1,
        cellinfo2,
        cside_i,
        cside_j,
        ftype,
        fnodes,
        _f2n,
        perio_cache.bndfaces1[iface],
    )
end

"""
    identify_cells(mesh::Mesh, f::Function, all_nodes = true)

Identify the cells verifying a given geometrical criteria.

Return the cells indices. The function `f` takes one argument : x, a spatial coordinate.

If `all_nodes` is `true`, then all cells verifying `f(x_i)==true` where `x_i` are the cell
nodes are selected. On the contrary, if `all_nodes` is `false`, all cells with at least one
node verifying the criteria are selected.
"""
function identify_cells(mesh::Mesh, f::Function, all_nodes = true)
    c2n = connectivities_indices(mesh, :c2n)
    criteria(nodes_coords) = all_nodes ? all(f.(nodes_coords)) : any(f.(nodes_coords))
    I_cells =
        findall(icell -> criteria(get_coords.(get_nodes(mesh, c2n[icell]))), 1:ncells(mesh))
    return I_cells
end

"""
    domain_to_mesh(::AbstractDomain; kwargs...)

Convert an `AbstractDomain` to a `Mesh`.

For an `AbstractCellDomain`, The new boundary faces, if any, obtained by selecting a portion of the original mesh are
tagged with the value of the keyword argument `clipped_bnd_name`.

For a `BoundaryFaceDomain`, the new boundary faces (with respect to this domain) are tagged.
"""
domain_to_mesh(::AbstractDomain; kwargs...) = error("not implemented yet")

function domain_to_mesh(domain::CellDomain; clipped_bnd_name = "CLIPPED_BND")
    # Note : `_o2n` means "old to new" while `_n2o` means "new to old"

    # Alias
    mesh = get_mesh(domain)
    I_cells_n2o = indices(domain)
    @assert length(I_cells_n2o) > 0 "No cells in domain : `indices(domain)` is empty"
    c2n = connectivities_indices(mesh, :c2n)
    f2c = connectivities_indices(mesh, :f2c)
    f2n = connectivities_indices(mesh, :f2n)

    # Build a boolean array indicating if a given cell belongs to the new mesh
    # (could use sparse vector, but is it necessary for Bool?)
    hasCell = zeros(Bool, ncells(mesh))
    hasCell[I_cells_n2o] .= true

    # Build the node correspondances new -> old and old -> new
    n2c, k = inverse_connectivity(c2n)
    inv_k = invperm(k)
    I_nodes_n2o = findall(inode -> any(view(hasCell, n2c[inv_k[inode]])), 1:nnodes(mesh))
    I_nodes_o2n = zeros(eltype(I_nodes_n2o), nnodes(mesh))
    I_nodes_o2n[I_nodes_n2o] .= collect(1:length(I_nodes_n2o))

    # Build a boolean array indicating if a given node belongs to the new mesh
    # (could use sparse vector, but is it necessary for Bool?)
    hasNode = zeros(Bool, nnodes(mesh))
    hasNode[I_nodes_n2o] .= true

    # Cell connectivity and types
    _c2n_new = [I_nodes_o2n[c2n[icell]] for icell in I_cells_n2o]
    c2n_new = Connectivity([length(x) for x in _c2n_new], vcat(_c2n_new...))
    ctypes = cells(mesh)[I_cells_n2o]

    # Keep only boundary nodes present in the extracted mesh.
    bc_nodes = Dict{String, Vector{Int}}()
    for (position, name) in enumerate(boundary_names(mesh))
        retained_nodes = filter(inode -> hasNode[inode], boundary_nodes(mesh, position))
        isempty(retained_nodes) || (bc_nodes[name] = I_nodes_o2n[retained_nodes])
    end

    # Assign boundary condition to nodes that were not boundary nodes in the old mesh
    # but are bnd nodes in the new mesh
    exterior_nodes = Int[]
    _inner_faces = inner_faces(mesh)
    for iface in _inner_faces
        icells = f2c[iface]
        # If the face has only neighbor cell from the new mesh, it means
        # that it is a boundary face
        if count(view(hasCell, icells)) == 1
            push!(exterior_nodes, f2n[iface]...)
        end
    end
    haskey(bc_nodes, clipped_bnd_name) &&
        throw(ArgumentError("Duplicate boundary name: $clipped_bnd_name"))
    bc_nodes[clipped_bnd_name] = unique(I_nodes_o2n[exterior_nodes])

    metadata = ParentMeshMetaData(I_nodes_n2o, I_cells_n2o)
    return Mesh(get_nodes(mesh)[I_nodes_n2o], ctypes, c2n_new; bc_nodes, metadata)
end

function domain_to_mesh(domain::AbstractFaceDomain)
    # Unpack the domain
    mesh = get_mesh(domain)
    kfaces = indices(domain)

    @assert topodim(mesh) >= 2

    _f2n = connectivities_indices(mesh, :f2n)
    f2n = [_f2n[kface] for kface in kfaces]

    # Within the loop below, we:
    # - identify the subset of nodes needed for the new mesh
    # - build the node loc -> glo mapping simultaneously
    # - construct the "c2n" with the new (local) numbering
    tag = zeros(Bool, nnodes(mesh))
    offset = 1
    loc2glo = zeros(Int, nnodes(mesh)) # overdimensionned
    glo2loc = zero(loc2glo)
    for inodes in f2n
        for inode in inodes
            if !tag[inode]
                tag[inode] = true
                loc2glo[offset] = inode
                offset += 1
            end
        end
    end
    loc2glo = loc2glo[1:(offset - 1)]
    glo2loc[loc2glo] .= collect(1:length(loc2glo))

    # New "c2n" with updated nodes
    c2n = Connectivity(length.(f2n), glo2loc[reduce(vcat, f2n)])

    # "Cell" types
    ctypes = faces(mesh)[kfaces]

    # Nodes
    nodes = get_nodes(mesh)[loc2glo]

    # Metadata
    metadata = ParentMeshMetaData(loc2glo, kfaces)

    # Finished if not a BoundaryFaceDomain
    (domain isa BoundaryFaceDomain) || return return Mesh(nodes, ctypes, c2n; metadata)

    # Empty bc
    bc_nodes = Dict{String, Vector{Int}}()

    for (position, bnd_name) in enumerate(boundary_names(mesh))
        # If the boundary is already part of the domain, we skip it
        static_boundary_name(bnd_name) ∈ domain.labels && continue

        _bc_nodes = Int[]
        sizehint!(_bc_nodes, length(loc2glo))

        for iface in boundary_faces(mesh, position)
            for inode in _f2n[iface]
                g2l = glo2loc[inode]
                # If the local number of this node is >0, it means that it belongs
                # to the mesh we want to extract
                (g2l > 0) && push!(_bc_nodes, g2l)
            end
        end

        if length(_bc_nodes) > 0
            bc_nodes[bnd_name] = _bc_nodes
        end
    end

    # New mesh
    return Mesh(nodes, ctypes, c2n; bc_nodes, metadata)
end

"""
    foreach_element(f, domain::AbstractDomain)

Apply the in-place function `f` to every element of `domain`.

The iteration proceeds over all `subdomains`, grouped by their tags.
For each subdomain the lower‑level `foreach_element` overload is invoked,
ensuring that `f` receives the appropriate element information.

# Arguments
- `f(element, indexDomain, indexSubDomain)`: Callable to be applied
  to each element. `f` must capture the variables that are modified
  during the loop.
- `domain::AbstractDomain`: The domain whose elements are processed.

# Returns
`nothing`.
"""
function foreach_element(f::F, domain::AbstractDomain) where {F <: Function}
    _foreach_element(f, domain, get_bcube_backend(domain))
end

function _foreach_element(
    f::F,
    domain::AbstractDomain,
    backend::AbstractBcubeBackend,
) where {F <: Function}
    for subdomains in DomainIteratorByTags(domain)
        for subdomain in subdomains
            _foreach_element(f, domain, subdomain, backend)
        end
    end
    return nothing
end

function _foreach_element(
    f::F,
    domain::D,
    subdomain::SD,
    backend::AbstractBcubeBackend,
) where {F <: Function, D <: AbstractDomain, SD <: Bcube.SubDomain}
    indices = Bcube.get_indices(subdomain)
    iter_subdomain = SubDomainIterator(domain, subdomain)
    for i in eachindex(indices)
        f(iter_subdomain[i]...)
    end
    return nothing
end

"""
    _foreach_element(f, domain::AbstractFaceDomain, subdomain::SubDomain, backend::BcubeBackendCPUSerial)

Select the concrete face and adjacent cell types once per group before
iterating over its faces. Retain the group indices, tag and offset.
"""
@generated function _foreach_element(
    f::F,
    domain::AbstractFaceDomain,
    subdomain::SubDomain{A, E, I},
    backend::BcubeBackendCPUSerial,
) where {F <: Function, A, E, I}
    # Invoke the existing iterator with a concrete group while bypassing
    # this face-specific overload.
    generic_signature = Tuple{F, AbstractDomain, SubDomain, AbstractBcubeBackend}
    fallback = :(invoke(_foreach_element, $generic_signature, f, domain, subdomain, backend))
    isconcretetype(E) && return fallback

    # A tuple can contain unions in individual positions. Enumerate their
    # concrete combinations so JuliaC can resolve each loop.
    cases = Expr[]
    for tuple_type in Base.uniontypes(E)
        tuple_type isa DataType && tuple_type <: Tuple || return fallback
        member_types = map(tuple_type.parameters) do parameter
            parameter isa Type ? Base.uniontypes(parameter) : ()
        end
        all(types -> !isempty(types) && all(isconcretetype, types), member_types) ||
            return fallback
        for members in Iterators.product(member_types...)
            concrete_type = Tuple{members...}
            push!(
                cases,
                quote
                    if element_type isa $concrete_type
                        group = SubDomain(
                            get_tag(subdomain),
                            element_type::$concrete_type,
                            get_indices(subdomain),
                            get_offset(subdomain),
                        )
                        return invoke(_foreach_element, $generic_signature, f, domain, group, backend)
                    end
                end,
            )
        end
    end
    return quote
        element_type = get_element_type(subdomain)
        $(cases...)
        error("Face group does not match its declared element type")
    end
end

"""
    map_element(f, domain::AbstractDomain)

Apply the out-of-place function `f` to each element of `domain` and return an array
whose size is equal to the number of elements of `domain`.

The iteration proceeds over all `subdomains`, grouped by their tags, using the backend of the domain.
For each subdomain, the lower‑level `map_element` overload is invoked, ensuring that
`f` receives the appropriate element information.

# Arguments
- `f`: Callable to be applied to each element.
- `domain::AbstractDomain`: The domain whose elements are processed.

# Returns
An array containing the results of applying `f` to each element, with length equal to the number of elements in `domain`.
"""
function map_element(f, domain::AbstractDomain)
    _map_element(f, domain, get_bcube_backend(domain))
end

function _map_element(f, domain::AbstractDomain, backend::AbstractBcubeBackend)
    mapreduce(vcat, DomainIteratorByTags(domain)) do subdomains
        mapreduce(vcat, subdomains) do subdomain
            _map_element(f, domain, subdomain, backend)
        end
    end
end

function _map_element(
    f::F,
    domain::D,
    subdomain::SD,
    backend::AbstractBcubeBackend,
) where {F, D <: AbstractDomain, SD <: AbstractSubDomain}
    map(f, SubDomainIterator(domain, subdomain))
end
