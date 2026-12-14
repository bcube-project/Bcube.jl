# [Geometry and mesh](@id geometry-and-mesh)

A `Mesh` is a set basically of nodes (`Node`), a set of entities (the mesh elements) and a list of connectivies that link the entities between themselves and with the nodes.

In Bcube every mesh entity has corresponding reference `Shape`, a simplified or canonical representation of this element. A 1D line is mapped on the $$[-1,1]$$ segment, and a rectangle is mapped on the $$[-1,1] \times [-1,1]$$ square for instance. On these reference shapes, (almost) everything is known : the vertices location, the area, the quadrature points... Hence in Bcube we always compute things in the reference shape. For "Lagrange" elements (such as `Bar*_t`, `Tri*_t`, `Quad*_t`, `Tetra*_t`, `Hexa*_t`, `Penta*_t` etc), the mapping from the reference shape to a geometrical element is directly obtained from the corresponding Lagrange polynomials and the element node coordinates. Given a geometrical element with `n` nodes `M_i`, the mapping reads:

```math
F(\xi) = \sum_{i=1}^n \hat{\lambda}_i(\xi)M_i
```

where $(\lambda)_i$ are the Lagrange polynomials whose order matches the element order.

![sketch](../assets/sketch/sketch-mapping.png)

Furthermore, an `AbstractDomain` is a subset of entities of the mesh. For instance, a `CellDomain` is a set of cells of the mesh, while `InteriorFaceDomain` and `BoundaryFaceDomain`are set of interior and boundary faces, respectively. This notion is a particular importance for integration and hence the definition of (bi)linear forms.


## Locate a point in the mesh (`PointFinder`)

Bcube does not perform a "point location" algorithm by itself: you have to tell it which cell contains a given physical point. The `PointFinder` does this job, by searching among the mesh cells for the one whose physical coordinates are the closest to the point. Behind the scene it relies on a kd-tree built on the cell centers, and on a Newton inversion of the cell mapping (see [Geometry and mesh](@ref geometry-and-mesh)).

```julia
using Bcube
using StaticArrays # for the `SA` constructor used below
mesh = rectangle_mesh(10, 10)
pf = Bcube.PointFinder(mesh) # not exported : write `Bcube.PointFinder`
```

Given an arbitrary point `x`, you can then:

* get the index of the cell containing `x`, with `find_cell_index(pf, x)`;
* build the corresponding `CellPoint` (the analogue of `x` in a given cell), with `find_cell_point(pf, x)`;
* evaluate one or several lazy operators directly at `x`, with `interpolate_at_point(pf, x, op...)`. This is the most convenient way to evaluate a `FEFunction` or a `PhysicalFunction` at some arbitrary location.

```julia
U = TrialFESpace(FunctionSpace(:Lagrange, 1), mesh)
u = FEFunction(U)
projection_l2!(u, PhysicalFunction(x -> x[1] + 2x[2]), Measure(CellDomain(mesh), 2))

icell = Bcube.find_cell_index(pf, [0.25, 0.75])
cpoint = Bcube.find_cell_point(pf, [0.25, 0.75])
value = Bcube.interpolate_at_point(pf, [0.25, 0.75], u)
```

The strategy used to select the cell can be changed at construction with the `strategy` keyword argument:

* `ClosestPointFinderStrategy()` (default): always returns a cell. If no cell contains the point, it falls back on the cell whose center is the closest;
* `StrictPointFinderStrategy()`: returns `missing` if the point lies outside the mesh. `find_cell_index` then returns `missing`, and so do `find_cell_point` and `interpolate_at_point`.

```julia
pf_strict = Bcube.PointFinder(mesh; strategy = Bcube.StrictPointFinderStrategy())
pf_closest = Bcube.PointFinder(mesh; strategy = Bcube.ClosestPointFinderStrategy())

Bcube.find_cell_index(pf_strict, [2.0, 0.5])  # missing : (2.0, 0.5) is outside the unit square
Bcube.find_cell_index(pf_closest, [2.0, 0.5]) # index of the cell closest to (2.0, 0.5)
```

These strategies are not exported by Bcube: write `Bcube.StrictPointFinderStrategy()` and `Bcube.ClosestPointFinderStrategy()` (as well as `Bcube.find_cell_index`, `Bcube.find_cell_point` and `Bcube.interpolate_at_point`) if you only did `using Bcube`.

!!! warning
    The `PointFinder` is convenient but not cheap: it constructs a kd-tree, and each query inverts the cell mapping. Reuse the same `PointFinder` if you need to locate several points.

## Mesh generators

Bcube contains several helpers to build very simple mesh such as a line, a rectangle, a circle etc. The list of available mesh generators is available [here](@ref mesh-generator).

## Reading a mesh

To read a mesh from a file, use the `read_mesh` function from the [IO interface](@ref io-interface). However, there is no reader in the core of Bcube : there are implemented in companion packages.

For now, Bcube supports GMSH format (.msh) through the [BcubeGmsh.jl](https://github.com/bcube-project/BcubeGmsh.jl) package, and there is also partial support of the CGNS file format through the [BcubeCCGNS.jl](https://github.com/bcube-project/BcubeCGNS.jl) package.

```julia-repl
julia> mesh = read_mesh("mesh.msh")
```