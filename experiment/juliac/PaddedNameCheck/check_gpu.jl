using PaddedNameCheck: BoundaryName, lookup

include(joinpath(get(ENV, "BCUBE_GPU_CHECK", "/home/dev/bcube-gpu-check"), "feasibility.jl"))

function padded_lookup!(output, names, tags, query)
    @inbounds output[1] = lookup(names, tags, query)
    nothing
end

function padded_equality!(output, names, query)
    @inbounds output[1] = names[1] == query
    nothing
end

configuration = CUDA.compiler_config(nothing; arch = "sm_80", ptx = v"7.0")
device_names = CUDA.CuDeviceArray{BoundaryName, 1, CUDA.AS.Global}
device_ints = CUDA.CuDeviceArray{Int, 1, CUDA.AS.Global}
ptx = compile_ptx(configuration, padded_lookup!,
    Tuple{device_ints, device_names, device_ints, BoundaryName})
@assert occursin(".entry", ptx)

output = JLArray([0])
names = JLArray(BoundaryName.(["West", "Côté", "East"]))
tags = JLArray([-4, 17, 91])
padded_lookup!(JLArrays.jlconvert(output), JLArrays.jlconvert(names),
    JLArrays.jlconvert(tags), BoundaryName(only(ARGS)))
@assert Array(output) == [17]

try
    compile_ptx(configuration, padded_equality!, Tuple{device_ints, device_names, BoundaryName})
    error("Expected the compiler to reject memcmp")
catch err
    err isa GC.InvalidIRError && occursin("memcmp", sprint(showerror, err)) || rethrow()
end
println("Padded byte comparison passed JLArrays and PTX. Direct equality calls memcmp.")
