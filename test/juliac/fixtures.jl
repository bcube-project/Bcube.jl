using Bcube
using Bcube: Connectivity, Mesh, Pyra5_t, Quad4_t, Tetra4_t, Tri3_t

"""
    small_rectangle(; half_width = 1.0)

Build the four-cell quadrangular mesh shared by the CPU trimming checks.
"""
@inline function small_rectangle(; half_width = 1.0)
    return rectangle_mesh(
        3,
        3;
        xmin = -half_width,
        xmax = half_width,
        ymin = -half_width,
        ymax = half_width,
        bnd_names = ("West", "East", "South", "North"),
    )
end

"""
    small_mixed_mesh()

Build a two-cell mesh mixing a quad and a triangle (they share one edge).

`rectangle_mesh` only produces quads, so a mesh whose cell type vector is a
`Union` (what a mesh read from a file looks like) would never be built by the
trimming checks.
"""
@inline function small_mixed_mesh()
    coords = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (2.0, 0.5))
    nodes = [Node(xy) for xy in coords]
    celltypes = Union{Quad4_t, Tri3_t}[Quad4_t(), Tri3_t()]
    # Quad 1-2-3-4 and triangle 2-5-3: they share the edge 2-3.
    cell2node = Connectivity([4, 3], [1, 2, 3, 4, 2, 5, 3])
    return Mesh(nodes, celltypes, cell2node)
end

"""
    mixed_arity_mesh()

Build a disconnected two-cell 3D mesh: a tetrahedron and a pyramid.

The faces of such a mesh have three or four nodes, so the face type of the mesh
is itself a `Union` (and not only its cell type as in [`small_mixed_mesh`](@ref)).
"""
@inline function mixed_arity_mesh()
    coords = (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (2.0, 0.0, 0.0),
        (3.0, 0.0, 0.0),
        (3.0, 1.0, 0.0),
        (2.0, 1.0, 0.0),
        (2.5, 0.5, 1.0),
    )
    nodes = [Node(xyz) for xyz in coords]
    celltypes = Union{Tetra4_t, Pyra5_t}[Tetra4_t(), Pyra5_t()]
    cell2node = Connectivity([4, 5], [1, 2, 3, 4, 5, 6, 7, 8, 9])
    return Mesh(nodes, celltypes, cell2node)
end

"""
    continuous_space(mesh)

Build a continuous first-order trial space for the space and heat checks.
"""
continuous_space(mesh) = TrialFESpace(FunctionSpace(:Lagrange, 1), mesh)

"""
    discontinuous_space(mesh; size = 1)

Build a first-order discontinuous trial space with the requested field size.
"""
@inline function discontinuous_space(mesh; size = 1)
    return TrialFESpace(FunctionSpace(:Lagrange, 1), mesh, :discontinuous; size)
end
