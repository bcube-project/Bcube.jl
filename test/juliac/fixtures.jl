using Bcube
using Bcube: Connectivity, Mesh, Pyra5_t, Quad4_t, Quad9_t, Tetra4_t, Tri3_t, Tri6_t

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

Build a conforming first-order quadrangle and triangle sharing an edge.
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
    small_quadratic_mixed_mesh()

Build a conforming quadratic quadrangle and triangle sharing a three-node edge.
"""
@inline function small_quadratic_mixed_mesh()
    coords = (
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (2.0, 0.5),
        (0.5, 0.0),
        (1.0, 0.5),
        (0.5, 1.0),
        (0.0, 0.5),
        (0.5, 0.5),
        (1.5, 0.25),
        (1.5, 0.75),
    )
    nodes = [Node(xy) for xy in coords]
    celltypes = Union{Quad9_t, Tri6_t}[Quad9_t(), Tri6_t()]
    cell2node = Connectivity([9, 6], [1, 2, 3, 4, 6, 7, 8, 9, 10, 2, 5, 3, 11, 12, 7])
    return Mesh(nodes, celltypes, cell2node)
end

"""
    mixed_arity_mesh()

Build a conforming first-order pyramid and tetrahedron sharing a triangular face.
"""
@inline function mixed_arity_mesh()
    coords = (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.5, 0.5, 1.0),
        (0.5, -1.0, 0.25),
    )
    nodes = [Node(xyz) for xyz in coords]
    celltypes = Union{Pyra5_t, Tetra4_t}[Pyra5_t(), Tetra4_t()]
    cell2node = Connectivity([5, 4], [1, 2, 3, 4, 5, 1, 2, 5, 6])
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
