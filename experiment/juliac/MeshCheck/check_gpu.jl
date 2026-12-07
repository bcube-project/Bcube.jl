using Bcube, BcubeAccelerated
using Bcube: get_bcube_backend
using MeshCheck: rectangle_with_empty_boundary
using Adapt, JLArrays
using KernelAbstractions: get_backend

side, empty_group = ARGS
mesh = rectangle_with_empty_boundary(side, empty_group)
adapted = adapt(JLArray, mesh)

@assert adapted.bc_names isa JLArray{Bcube.BoundaryName}
@assert adapted.bc_nodes.indices isa JLArray && adapted.bc_faces.indices isa JLArray
@assert get_backend(get_bcube_backend(adapted)) isa JLBackend
println("Construction of adapted Mesh OK")
