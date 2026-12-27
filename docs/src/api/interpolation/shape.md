# Reference shape

## [Reference vertices](@id reference-shape-vertices)

The diagrams number vertices in the order returned by `get_coords(shape)`.
The labels next to the vertices use `ξ` on the line, `(ξ, η)` in 2D and `(ξ, η, ζ)` in 3D.
`Point` has topological dimension zero and Bcube stores its vertex as `[0.0]`.

![The eight Bcube reference shapes with numbered vertices and their coordinates](../../assets/sketch/reference-shapes.svg)

```@autodocs
Modules = [Bcube]
Pages   = ["shape.jl"]
```
