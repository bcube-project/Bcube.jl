module BenchCovo

using BenchmarkTools

withenv("BenchmarkMode" => "true") do
    include("./covo.jl")
end
include("./driver_bench_covo.jl")

suite = BenchmarkGroup()
for (label, mesh_config) in (("Quad", "quad"), ("TriQuad", "triquad"))
    group = suite[label] = BenchmarkGroup()
    withenv("BenchmarkMode" => "true", "MeshConfig" => mesh_config) do
        for degree in 1:3
            group["P$degree"] = run_covo(degree)
        end
    end
end

end  # module

BenchCovo.suite
