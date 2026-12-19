include("fixtures.jl")
include("report.jl")

using Bcube: Bar2_t, Quad4_t, Tri3_t, get_element_type, get_indices, get_subdomains

"""
    check_groups(label, domain, types, sizes)

Check the group types and sizes, then report each group's entity indices.
"""
function check_groups(label, domain, types, sizes)
    groups = get_subdomains(domain)
    @assert length(groups) == length(types) == length(sizes)
    for index in eachindex(groups)
        group = groups[index]
        # Entity types are singleton values, so identity also checks the tuple layout.
        @assert get_element_type(group) === types[index]
        indices = get_indices(group)
        @assert length(indices) == sizes[index]
        report(label * " " * string(index), indices)
    end
end

function @main(args::Vector{String})
    bar, quad, tri = Bar2_t(), Quad4_t(), Tri3_t()
    rectangle = small_rectangle()
    check_groups("rectangle cells", CellDomain(rectangle), (quad,), (4,))
    check_groups(
        "rectangle interior",
        InteriorFaceDomain(rectangle),
        ((bar, quad, quad),),
        (4,),
    )
    check_groups(
        "rectangle boundary",
        BoundaryFaceDomain(rectangle, ("West", "East", "South", "North")),
        ((bar, quad),),
        (8,),
    )

    hybrid = Bcube.basic_mesh()
    check_groups("hybrid cells", CellDomain(hybrid), (quad, tri), (2, 1))
    check_groups(
        "hybrid interior",
        InteriorFaceDomain(hybrid),
        ((bar, quad, quad), (bar, quad, tri)),
        (1, 1),
    )
    check_groups(
        "hybrid boundary",
        BoundaryFaceDomain(hybrid, "BORDER"),
        ((bar, quad), (bar, tri)),
        (5, 2),
    )
    return 0
end
