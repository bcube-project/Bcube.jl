module PaddedNameCheck

using StaticStrings: PaddedStaticString

const BoundaryName = PaddedStaticString{32, 0x00}

function same_bytes(left::BoundaryName, right::BoundaryName)
    left_bytes = Tuple(left)
    right_bytes = Tuple(right)
    @inbounds for index in eachindex(left_bytes)
        left_bytes[index] == right_bytes[index] || return false
    end
    return true
end

function lookup(names, tags, query)
    @inbounds for position in eachindex(names)
        same_bytes(names[position], query) && return tags[position]
    end
    return 0
end

function @main(args::Vector{String})
    names = BoundaryName.(["West", "Côté", "East"])
    tags = [-4, 17, 91]
    @assert isbitstype(BoundaryName)
    @assert lookup(names, tags, BoundaryName(only(args))) == 17
    @assert same_bytes(BoundaryName("West"), BoundaryName("West\0"))
    try
        BoundaryName(repeat("é", 17))
        error("Unexpected conversion of a 34-byte name")
    catch err
        err isa InexactError || rethrow()
    end
    println(Core.stdout, "Padded name lookup, capacity and trailing NUL checked")
    return 0
end

end
