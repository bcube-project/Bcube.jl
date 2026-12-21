"""
# Implementation
All subtypes should implement the following functions:
* `Base.parent(AbstractMesh)` (default should be `Base.parent(m::MyMesh) = m`)
"""
abstract type AbstractMesh{topoDim, spaceDim} end

topodim(::AbstractMesh{topoDim, spaceDim}) where {topoDim, spaceDim} = topoDim
spacedim(::AbstractMesh{topoDim, spaceDim}) where {topoDim, spaceDim} = spaceDim

function topodim(::AbstractMesh{topoDim}, label::Symbol) where {topoDim}
    if label == :node || label == :vertex
        return 0
    elseif label == :edge
        return 1
    elseif label == :face
        return topoDim - 1
    elseif label == :cell
        return topoDim
    else
        throw(ArgumentError("Expected label :node,:vertex,:edge,:face or :cell"))
    end
end

@inline boundary_names(mesh::AbstractMesh) = boundary_names(parent(mesh))
@inline get_nodes(mesh::AbstractMesh) = get_nodes(parent(mesh))
@inline ncells(mesh::AbstractMesh) = ncells(parent(mesh))

abstract type AbstractMeshConnectivity end

"""
Type parameters details:
* `C` is the indices type
* `F` is a symbol standing for "from"
* `T` is a symbol standing for "to"
* `B::Union{Symbol,Nothing}` is a symbol (or Nothing) standing for "by"
* `L::Union{Int,Nothing}` is nLayers type

# Dev notes
`from`, `to`, `by` were previously structure properties (of type Symbol) but
were moved to type parameter for GPU compatibility
"""
struct MeshConnectivity{C, F, T, B, L} <: AbstractMeshConnectivity
    nLayers::L
    indices::C
end

function MeshConnectivity(
    from::Symbol,
    to::Symbol,
    by::Union{Symbol, Nothing},
    nLayers::Union{Int, Nothing},
    connectivity::AbstractConnectivity,
)
    MeshConnectivity{typeof(connectivity), from, to, by, typeof(nLayers)}(
        nLayers,
        connectivity,
    )
end
function MeshConnectivity(from::Symbol, to::Symbol, by::Symbol, c::AbstractConnectivity)
    MeshConnectivity(from, to, by, nothing, c)
end
function MeshConnectivity(from::Symbol, to::Symbol, c::AbstractConnectivity)
    MeshConnectivity(from, to, nothing, nothing, c)
end

@inline from(::MeshConnectivity{C, F}) where {C, F} = F
@inline to(::MeshConnectivity{C, F, T}) where {C, F, T} = T
@inline by(::MeshConnectivity{C, F, T, B}) where {C, F, T, B} = B
@inline nlayers(c::MeshConnectivity) = c.nLayers
@inline indices(c::MeshConnectivity) = c.indices

Base.eltype(::MeshConnectivity{C}) where {C <: AbstractConnectivity} = eltype(C)
function Base.iterate(c::MeshConnectivity{C}, i = 1) where {C <: AbstractConnectivity}
    return iterate(indices(c); i = 1)
end

function Base.show(io::IO, c::MeshConnectivity)
    println("--------------------")
    println("MeshConnectivity    ")
    println("type: ", typeof(c))
    println("from,to,by,nlayers = (", from(c), " ", to(c), " ", by(c), " ", nlayers(c), ")")
    println("indices :")
    show(indices(c))
    println("--------------------")
end

"""
Mesh metadata that can serve several/any purposes.

Initially, it's intended to store informations about "zones" (or "domains") originally
stored in the mesh file.

# Devs notes
All subtypes should implement the following functions:
* `get_zone_names(::AbstractMeshMetaData, ::AbstractMesh)`
* `get_zone_element_indices(::AbstractMeshMetaData, ::AbstractMesh, name)`
"""
abstract type AbstractMeshMetaData end

"""
    get_zone_names(::AbstractMeshMetaData)

Return the zone names
"""
get_zone_names(mesh::AbstractMesh) = get_zone_names(get_metadata(mesh), mesh)
get_zone_names(::AbstractMeshMetaData, ::AbstractMesh) = error("not implemented")

"""
    get_zone_indices(::AbstractMesh, name)

Return the cell indices of a given zone, designated by its name
"""
function get_zone_element_indices(mesh::AbstractMesh, name)
    get_zone_element_indices(get_metadata(mesh), mesh, name)
end
function get_zone_element_indices(::AbstractMeshMetaData, ::AbstractMesh, name)
    error("not implemented")
end

struct DefaultMeshMetaData <: AbstractMeshMetaData end
get_zone_names(::DefaultMeshMetaData, ::AbstractMesh) = ("Zone",)
get_zone_element_indices(::DefaultMeshMetaData, mesh::AbstractMesh, name) = 1:ncells(mesh)

struct ParentMeshMetaData{A, B} <: AbstractMeshMetaData
    # local mesh node number -> parent mesh node number
    node_l2g::A
    # local mesh elt (face, cell) number -> parent mesh elt (face, cell) number
    # Rq: it can be a local-cell-number -> parent-face-number
    elt_l2g::B
end

@inline get_node_loc_to_glob(metadata::ParentMeshMetaData) = metadata.node_l2g
@inline get_elt_loc_to_glob(metadata::ParentMeshMetaData) = metadata.elt_l2g

const BoundaryName = PaddedStaticString{BOUNDARY_NAME_CAPACITY, 0x00}

"""
    static_boundary_name(name::String)

Encode a boundary name as a zero-padded `BoundaryName`. Reject names containing
NUL bytes or exceeding `BOUNDARY_NAME_CAPACITY` UTF-8 bytes.
"""
function static_boundary_name(name::String)
    ncodeunits(name) ≤ BOUNDARY_NAME_CAPACITY || throw(
        ArgumentError("Boundary names must fit in $(BOUNDARY_NAME_CAPACITY) UTF-8 bytes"),
    )
    0x00 in codeunits(name) &&
        throw(ArgumentError("Boundary names cannot contain NUL bytes"))
    return BoundaryName(name)
end
static_boundary_name(name::BoundaryName) = name

"""
    Mesh(nodes, celltypes, cell2nodes; kwargs...)

The standard implementation of `AbstractMesh` for Bcube.

# High-level constructor:
```
Mesh(
    nodes,
    celltypes::E,
    cell2nodes::C;
    bc_nodes::Dict{String, Vector{Int}} = Dict{String, Vector{Int}}(),
    bc_faces::Dict{String, Vector{Int}} = Dict{String, Vector{Int}}(),
) where {E <: AbstractVector{<:AbstractEntityType}, C <: AbstractConnectivity}
```

Note that the only mandatory arguments are an array of `Node`, an array of `AbstractEntityType` giving the type of each cell,
and the cell-to-nodes connectivity.

Boundary conditions are supplied as dictionaries from boundary names to node
indices (`bc_nodes`) or face indices (`bc_faces`). The union of their keys
defines the boundary groups in sorted name order, including empty groups.

When `bc_nodes` is nonempty, face groups are calculated from the nodes and
replace any supplied face groups. With `buildboundaryfaces=true`, `bc_nodes`
must be nonempty and `bc_faces` must be empty.

The deprecated keyword `bc_names` can map integer identifiers to
boundary names when `bc_nodes` and `bc_faces` use integer keys.

# Example
Example to build the mesh of one quad and a triangle
```julia-repl
julia> nodes = [Node([1., 0.]), Node([2., 0.]), Node([3., 0.]), Node([1., 1.]), Node([2., 1.])]
julia> celltypes = [Quad4_t(), Tri3_t()]
julia> cell2node = Connectivity([4, 3], [1, 2, 5, 3, 2, 3, 5])
julia> bc_nodes = Dict("South" => [1, 3, 3], "West" => [1, 4])
julia> mesh = Mesh(nodes, celltypes, cell2node; bc_nodes)
```

The constructor contains actually more arguments that the one exposed above, checkout the source files to get more information.

# Inspecting the mesh
A few methods help inspecting the mesh, the more common being:
* `get_nodes(mesh::Mesh)`
* `cells(mesh::Mesh)`
* `boundary_names(mesh::Mesh)`
* `boundary_nodes(mesh::Mesh)`

# Dev notes
The boundary groups use dense positions for indexing and for face-to-boundary
connectivity.

"""
struct Mesh{topoDim, spaceDim, N, E, C, Names, BCn, BCf, ANi, ACi, M, Ba} <:
       AbstractMesh{topoDim, spaceDim}
    nodes::N
    entities::E
    connectivities::C

    bc_names::Names
    bc_nodes::BCn
    bc_faces::BCf

    absoluteNodeIndices::ANi
    absoluteCellIndices::ACi

    metadata::M

    backend::Ba
end

@inline function Mesh(
    nodes::AbstractVector{<:Node{spaceDim, T}},
    celltypes::Vector{E},
    cell2node::C,
    absoluteCellIndices::AbstractVector{<:Integer},
    absoluteNodeIndices::AbstractVector{<:Integer},
    buildfaces::Bool,
    buildboundaryfaces::Bool,
    bc_names::Vector{BoundaryName},
    bc_nodes::Vector{Vector{Int}},
    bc_faces::Vector{Vector{Int}},
    metadata::AbstractMeshMetaData,
    backend::AbstractBcubeBackend,
) where {
    T <: Real,
    spaceDim,
    topoDim,
    E <: AbstractEntityType{topoDim},
    C <: AbstractConnectivity,
}
    @assert topoDim ≤ spaceDim

    celltypes = convert_to_vector_of_union(celltypes)

    nodetypes = Node_t[Node_t() for i in 1:length(nodes)]
    entities = (cell = celltypes, node = nodetypes)

    c2n = MeshConnectivity(:cell, :node, cell2node)
    node_groups = pack_boundary_groups(bc_nodes)
    boundary_data = (bc_names, node_groups)

    if buildfaces
        facetypes, c2f, f2c, f2n = _build_faces!(c2n, celltypes)
        entities_with_faces = (cell = celltypes, node = nodetypes, face = facetypes)
        if buildboundaryfaces
            f2bc, bc_faces = _build_boundary_faces!(f2n, f2c, bc_nodes)
            return Mesh{topoDim, spaceDim}(
                nodes,
                entities_with_faces,
                (; c2n, c2f, f2c, f2n, f2bc),
                boundary_data...,
                pack_boundary_groups(bc_faces),
                absoluteNodeIndices,
                absoluteCellIndices,
                metadata,
                backend,
            )
        else
            return Mesh{topoDim, spaceDim}(
                nodes,
                entities_with_faces,
                (; c2n, c2f, f2c, f2n),
                boundary_data...,
                pack_boundary_groups(bc_faces),
                absoluteNodeIndices,
                absoluteCellIndices,
                metadata,
                backend,
            )
        end
    else
        @assert !buildboundaryfaces "Faces must be built before boundary faces"
        return Mesh{topoDim, spaceDim}(
            nodes,
            entities,
            (; c2n),
            boundary_data...,
            pack_boundary_groups(bc_faces),
            absoluteNodeIndices,
            absoluteCellIndices,
            metadata,
            backend,
        )
    end
end

function Mesh{D, S}(
    nodes,
    entities,
    connectivities,
    bc_names,
    bc_nodes,
    bc_faces,
    absoluteNodeIndices,
    absoluteCellIndices,
    metadata,
    backend,
) where {D, S}
    return Mesh{
        D,
        S,
        typeof(nodes),
        typeof(entities),
        typeof(connectivities),
        typeof(bc_names),
        typeof(bc_nodes),
        typeof(bc_faces),
        typeof(absoluteNodeIndices),
        typeof(absoluteCellIndices),
        typeof(metadata),
        typeof(backend),
    }(
        nodes,
        entities,
        connectivities,
        bc_names,
        bc_nodes,
        bc_faces,
        absoluteNodeIndices,
        absoluteCellIndices,
        metadata,
        backend,
    )
end

@inline function Mesh(
    nodes,
    celltypes::AbstractVector{<:AbstractEntityType},
    cell2nodes::AbstractConnectivity;
    bc_names = nothing,
    kwargs...,
)
    if isnothing(bc_names)
        return build_mesh(nodes, celltypes, cell2nodes; kwargs...)
    end
    return build_mesh_from_legacy_boundaries(
        nodes,
        celltypes,
        cell2nodes,
        bc_names;
        kwargs...,
    )
end

"""
    build_mesh(nodes, celltypes, cell2nodes; kwargs...)

Build a mesh from its cells and connectivity, with boundary groups keyed by name.
"""
@inline function build_mesh(
    nodes,
    celltypes::E,
    cell2nodes::C;
    buildfaces::Bool = true,
    buildboundaryfaces::Bool = false,
    bc_nodes::Dict{String, Vector{Int}} = Dict{String, Vector{Int}}(),
    bc_faces::Dict{String, Vector{Int}} = Dict{String, Vector{Int}}(),
    metadata::AbstractMeshMetaData = DefaultMeshMetaData(),
    backend::AbstractBcubeBackend = get_bcube_backend(),
    absoluteCellIndices::AbstractVector{<:Integer} = Int[],
    absoluteNodeIndices::AbstractVector{<:Integer} = Int[],
) where {E <: AbstractVector{<:AbstractEntityType}, C <: AbstractConnectivity}
    if buildboundaryfaces
        @assert !isempty(bc_nodes) "bc_nodes must be provided to build boundary faces"
        @assert isempty(bc_faces) "`bc_faces` is not supported yet"
    else
        buildboundaryfaces = !isempty(bc_nodes)
    end
    names = collect(keys(bc_nodes))
    for name in keys(bc_faces)
        haskey(bc_nodes, name) || push!(names, name)
    end
    sort!(names)
    node_groups = map(name -> get(bc_nodes, name, Int[]), names)
    face_groups = map(name -> get(bc_faces, name, Int[]), names)

    Mesh(
        nodes,
        celltypes,
        cell2nodes,
        absoluteCellIndices,
        absoluteNodeIndices,
        buildfaces,
        buildboundaryfaces,
        map(static_boundary_name, names),
        node_groups,
        face_groups,
        metadata,
        backend,
    )
end

"""
    build_mesh_from_legacy_boundaries(nodes, celltypes, cell2nodes, bc_names; kwargs...)

Convert integer-keyed boundary groups using `bc_names` and build the mesh.
"""
function build_mesh_from_legacy_boundaries(
    nodes,
    celltypes::AbstractVector{<:AbstractEntityType},
    cell2nodes::AbstractConnectivity,
    bc_names::Dict{Int, String};
    buildboundaryfaces::Bool = false,
    bc_nodes::Dict{Int, Vector{Int}} = Dict{Int, Vector{Int}}(),
    bc_faces::Dict{Int, Vector{Int}} = Dict{Int, Vector{Int}}(),
    kwargs...,
)
    Base.depwarn(
        "Mesh with bc_names and integer-keyed boundary dictionaries is deprecated. " *
        "Pass bc_nodes and bc_faces as dictionaries keyed by boundary name.",
        :Mesh,
    )
    if buildboundaryfaces
        @assert !isempty(bc_nodes) "bc_nodes must be provided to build boundary faces"
        @assert isempty(bc_faces) "`bc_faces` is not supported yet"
    end
    length(Set(values(bc_names))) == length(bc_names) ||
        throw(ArgumentError("Duplicate boundary name"))

    nodes_by_name = Dict{String, Vector{Int}}()
    faces_by_name = Dict{String, Vector{Int}}()
    for (identifier, name) in bc_names
        if !isempty(bc_nodes)
            nodes_by_name[name] = get(bc_nodes, identifier, Int[])
        end
        # Keep names without nodes while leaving the face dictionary empty
        # when only node groups were supplied.
        if isempty(bc_nodes) || haskey(bc_faces, identifier)
            faces_by_name[name] = get(bc_faces, identifier, Int[])
        end
    end
    return build_mesh(
        nodes,
        celltypes,
        cell2nodes;
        bc_nodes = nodes_by_name,
        bc_faces = faces_by_name,
        buildboundaryfaces,
        kwargs...,
    )
end

Base.parent(mesh::Mesh) = mesh

@inline get_metadata(mesh::Mesh) = mesh.metadata

"""
    get_bcube_backend(mesh::Mesh)

Return the backend associated with the given mesh.
"""
get_bcube_backend(mesh::Mesh) = mesh.backend

@inline get_nodes(mesh::Mesh) = mesh.nodes
@inline get_nodes(mesh::Mesh, i::SVector) = mesh.nodes[i]
@inline get_nodes(mesh::Mesh, i) = view(mesh.nodes, i)
@inline get_nodes(mesh::Mesh, i::Int) = mesh.nodes[i]

@inline set_nodes!(mesh::Mesh, nodes) = mesh.nodes .= nodes

@inline entities(mesh::Mesh) = mesh.entities
@inline entities(mesh::Mesh, e::Symbol) = entities(mesh)[e]
@inline has_entities(mesh::Mesh, e::Symbol) = haskey(entities(mesh), e)
@inline has_vertices(mesh::Mesh) = has_entities(mesh, :vertex)
@inline has_nodes(mesh::Mesh) = has_entities(mesh, :node)
@inline has_edges(mesh::Mesh) = has_entities(mesh, :edge)
@inline has_faces(mesh::Mesh) = has_entities(mesh, :face)
@inline has_cells(mesh::Mesh) = has_entities(mesh, :cell)

@inline function n_entities(mesh::Mesh, e::Symbol)
    has_entities(mesh, e) ? length(entities(mesh, e)) : 0
end
@inline nvertices(mesh::Mesh) = n_entities(mesh, :vertex)
@inline nnodes(mesh::Mesh) = n_entities(mesh, :node)
@inline nedges(mesh::Mesh) = n_entities(mesh, :edge)
@inline nfaces(mesh::Mesh) = n_entities(mesh, :face)
@inline ncells(mesh::Mesh) = n_entities(mesh, :cell)

@inline nodes(mesh::Mesh) = entities(mesh, :node)
@inline vertex(mesh::Mesh) = entities(mesh, :vertex)
@inline edges(mesh::Mesh) = entities(mesh, :edges)
@inline faces(mesh::Mesh) = entities(mesh, :face)
@inline cells(mesh::Mesh) = entities(mesh, :cell)

@inline connectivities(mesh::Mesh) = mesh.connectivities
@inline has_connectivities(mesh::Mesh, c::Symbol) = haskey(connectivities(mesh), c)
@inline connectivities(mesh::Mesh, c::Symbol) = connectivities(mesh)[c]
@inline connectivities_indices(mesh::Mesh, c::Symbol) = indices(connectivities(mesh, c))

function pack_boundary_groups(groups)
    isempty(groups) && return Connectivity{Int, Vector{Int}, Vector{Int}}(0, 0, [1], Int[])
    return Connectivity(groups)
end

# codeunits excludes the padding, including on StaticStrings 0.2.
boundary_name_as_string(name::BoundaryName) = String(collect(UInt8, codeunits(name)))

function boundary_names(mesh::Mesh)
    return map(boundary_name_as_string, Tuple(mesh.bc_names))
end

function boundary_names(mesh::Mesh, position::Integer)
    return boundary_name_as_string(mesh.bc_names[position])
end

@inline boundary_nodes(mesh::Mesh) = mesh.bc_nodes
@inline boundary_faces(mesh::Mesh) = mesh.bc_faces

@inline boundary_nodes(mesh::Mesh, position::Integer) = mesh.bc_nodes[position]
@inline boundary_faces(mesh::Mesh, position::Integer) = mesh.bc_faces[position]
@inline nboundaries(mesh::Mesh) = length(mesh.bc_names)

@inline boundary_index(
    mesh::AbstractMesh,
    name::Union{String, BoundaryName};
    required::Bool = false,
) = boundary_index(parent(mesh), name; required)

"""
    boundary_index(mesh::Mesh, name::Union{String, BoundaryName}; required = false)

Return the dense position of the named boundary group. If the name is absent,
return `nothing` by default or throw `KeyError(name)` when `required=true`.
"""
function boundary_index(mesh::Mesh, query::String; required::Bool = false)
    position = if ncodeunits(query) ≤ BOUNDARY_NAME_CAPACITY && !(0x00 in codeunits(query))
        boundary_index(mesh, BoundaryName(query))
    else
        nothing
    end
    required && position === nothing && throw(KeyError(query))
    return position
end

function boundary_index(mesh::Mesh, query::BoundaryName; required::Bool = false)
    return boundary_index(mesh.bc_names, query; required)
end

"""
    boundary_index(names::AbstractVector{BoundaryName}, query::BoundaryName; required = false)

Find the position of `query` in the stored boundary names. Return `nothing` if
absent, or throw `KeyError(query)` when `required=true`.
"""
function boundary_index(
    names::AbstractVector{BoundaryName},
    query::BoundaryName;
    required::Bool = false,
)
    query_bytes = Tuple(query)
    @inbounds for position in eachindex(names)
        # Compare the padded bytes directly so this path also compiles for a GPU.
        name_bytes = Tuple(names[position])
        same_name = true
        for index in eachindex(query_bytes)
            same_name &= name_bytes[index] == query_bytes[index]
        end
        same_name && return position
    end
    required && throw(KeyError(query))
    return nothing
end

Base.@deprecate_binding boundary_tag boundary_index

function boundary_nodes(mesh::Mesh, name::Union{String, BoundaryName})
    boundary_nodes(mesh, boundary_index(mesh, name; required = true))
end
function boundary_faces(mesh::Mesh, name::Union{String, BoundaryName})
    boundary_faces(mesh, boundary_index(mesh, name; required = true))
end

get_absolute_node_indices(mesh) = mesh.absoluteNodeIndices
get_absolute_cell_indices(mesh) = mesh.absoluteCellIndices

function face_storage_type(::Type{E}) where {E}
    if E isa Union
        return Union{face_storage_type(E.a), face_storage_type(E.b)}
    end
    return isconcretetype(E) ? eltype(facetypes(E)) : AbstractEntityType
end

function _build_faces!(c2n::MeshConnectivity, celltypes::Vector{E}) where {E}
    c2n_indices = indices(c2n)
    T = eltype(c2n_indices)
    #build face->cell connectivity
    dict_faces = Dict{Set{T}, T}()
    c2f_indices = [T[] for i in 1:length(celltypes)]
    f2c_indices = Vector{SVector{2, T}}()
    f2n_indices = Vector{Vector{T}}()
    face_types = Vector{face_storage_type(E)}()
    sizehint!(f2c_indices, sum(nfaces, celltypes))
    nface = zero(T)
    for (i, (_c, _c2n)) in enumerate(zip(celltypes, c2n_indices))
        for (j, _f2n) in enumerate(f2n_from_c2n(_c, _c2n))
            if !haskey(dict_faces, Set(_f2n))
                #create a new face
                push!(f2c_indices, SVector{2, T}(i::T, zero(T)))
                push!(face_types, facetypes(_c)[j])
                push!(f2n_indices, _f2n)
                nface += 1
                dict_faces[Set(_f2n)] = nface
                push!(c2f_indices[i], nface)
            else
                iface = get(dict_faces, Set(_f2n), 0)
                f2c_indices[iface] = [f2c_indices[iface][1], i]
                push!(c2f_indices[i], iface)
            end
        end
    end
    c2f = MeshConnectivity(
        :cell,
        :face,
        Connectivity([length(a) for a in c2f_indices], reduce(vcat, c2f_indices)),
    )
    numIndices = [sum(i -> i > zero(eltype(a)) ? 1 : 0, a) for a in f2c_indices]
    _indices = [f2c_indices[i][j] for i in eachindex(f2c_indices) for j in 1:numIndices[i]]
    f2c = MeshConnectivity(:face, :cell, Connectivity(numIndices, _indices))
    f2n = MeshConnectivity(
        :face,
        :node,
        Connectivity([length(a) for a in f2n_indices], reduce(vcat, f2n_indices)),
    )

    return face_types, c2f, f2c, f2n
end

"""
    _build_boundary_faces!(f2n::MeshConnectivity, f2c::MeshConnectivity, bc_nodes)

Find boundary faces (all faces with only 1 adjacent cell) from the face-to-node,
face-to-cell connectivities, and the list of tagged nodes (i.e, list of the nodes
belonging to each bc). Return the face-to-group connectivity and the face indices
grouped by boundary position, with an empty vector for each group without faces.
"""
function _build_boundary_faces!(f2n::MeshConnectivity, f2c::MeshConnectivity, bc_nodes)
    @assert (bc_nodes ≠ nothing) "bc_nodes must be defined"
    @assert length(indices(f2n)) == length(indices(f2c)) "invalid f2n and/or f2c"
    @assert length(indices(f2n)) ≠ 0 "invalid f2n and/or f2c"

    # Allocate
    f2bc_numindices = zeros(Int, length(indices(f2n)))
    f2bc_indices = Vector{Int}()
    sizehint!(f2bc_indices, length(f2bc_numindices))

    # To ease nodes identification in `bc_nodes`, create,
    # for each bc, a vector of size `nnodes(mesh)` who tells
    # if each nodes belongs to the concerned BC
    # Rq 1: since we don't have access to `nnodes(mesh)` here, we compute
    # using the functions arguments
    # Rq 2: for element of order > 1, there might be "inside nodes", not included in "f2n",
    # so we also check `bc_nodes`
    max_f2n = maximum(map(maximum, indices(f2n)))
    max_bc_nodes = maximum(map(x -> maximum(x; init = 0), values(bc_nodes))) # `init=0`` to deal with bcs without nodes
    m = max(max_f2n, max_bc_nodes)
    node2bc = map(values(bc_nodes)) do _bc_nodes
        x = zeros(Bool, m)
        x[_bc_nodes] .= true
        x
    end

    faces_by_boundary = map(nodes -> sizehint!(Int[], length(nodes)), bc_nodes)
    f2c = indices(f2c)
    for (iface, f2n) in enumerate(indices(f2n))
        if length(f2c[iface]) == 1
            # Search for associated BC (if any)
            # Rq: there might not be any BC, for instance if the face if a ghost-cell face
            for (position, nodes) in enumerate(node2bc)
                if all(node -> nodes[node], f2n)
                    push!(faces_by_boundary[position], iface)
                    push!(f2bc_indices, position)
                    f2bc_numindices[iface] = 1
                    break
                end
            end
        end
    end

    # add face->bc connectivities in mesh struct
    f2bc = MeshConnectivity(:face, :face, Connectivity(f2bc_numindices, f2bc_indices))

    return f2bc, faces_by_boundary
end

"""
    connectivity_cell2cell_by_faces(mesh)

Build the cell -> cell connectivity by looking at neighbors by faces.
"""
function connectivity_cell2cell_by_faces(mesh)
    f2c = connectivities_indices(mesh, :f2c)
    T = eltype(f2c)
    c2c = [T[] for _ in 1:ncells(mesh)]
    for k in 1:nfaces(mesh)
        _f2c = f2c[k]
        if length(_f2c) > 1
            i = _f2c[1]
            j = _f2c[2]
            push!(c2c[i], j)
            push!(c2c[j], i)
        end
    end
    return Connectivity(length.(c2c), rawcat(c2c))
end

"""
    connectivity_cell2cell_by_nodes(mesh)

Build the cell -> cell connectivity by looking at neighbors by nodes.
"""
function connectivity_cell2cell_by_nodes(mesh)
    c2n = connectivities_indices(mesh, :c2n)
    n2c, _ = inverse_connectivity(c2n)
    T = eltype(n2c)
    c2c = [T[] for _ in 1:ncells(mesh)]

    # Loop over node->cells arrays
    for _n2c in n2c
        # For each cell, append the others as neighbors
        for ci in _n2c, cj in _n2c
            (cj ≠ ci) && push!(c2c[ci], cj)
        end
    end

    # Eliminate duplicates
    c2c = unique.(c2c)

    return Connectivity(length.(c2c), rawcat(c2c))
end

"""
    oriented_cell_side(mesh::Mesh,icell::Int,iface::Int)

Return the side number to which the face 'iface' belongs
in the cell 'icell' of the mesh. A negative side number is
returned if the face is inverted. Returns '0' if the face
does not belongs the cell.
"""
function oriented_cell_side(mesh::Mesh, icell::Int, iface::Int)
    c = cells(mesh)[icell]
    c2n = indices(connectivities(mesh, :c2n))[icell]
    f2n = indices(connectivities(mesh, :f2n))[iface]
    oriented_cell_side(c, c2n, f2n)
end

"""
    inner_faces(mesh)

Return the indices of the inner faces.
"""
function inner_faces(mesh)
    f2c = indices(connectivities(mesh, :f2c))
    return findall([length(f2c[i]) > 1 for i in 1:nfaces(mesh)])
end

"""
    outer_faces(mesh)

Return the indices of the outer (=boundary) faces.
"""
function outer_faces(mesh)
    f2c = indices(connectivities(mesh, :f2c))
    return findall([length(f2c[i]) == 1 for i in 1:nfaces(mesh)])
end
