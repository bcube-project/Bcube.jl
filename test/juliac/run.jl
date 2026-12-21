const SUITE = @__DIR__
const EXACT_CASES = ("mesh", "domains", "spaces")
const ASSEMBLY_CASES = ("helmholtz", "linear_transport", "hybrid_heat", "covo")
const ABS_TOL = 1e-10
const REL_TOL = 1e-10

"""
    coefficients(output)

Parse the named blocks emitted by `report` and reject empty blocks and nonfinite values.
"""
function coefficients(output)
    blocks = Dict{String, Vector{Float64}}()
    label = ""
    for line in eachline(IOBuffer(output))
        value = tryparse(Float64, line)
        if isnothing(value)
            isempty(line) && error("Empty block name")
            haskey(blocks, line) && error("Duplicate block name: $line")
            label = line
            blocks[label] = Float64[]
        else
            isempty(label) && error("Coefficient before the first block name: $line")
            isfinite(value) || error("Nonfinite coefficient in $label: $line")
            push!(blocks[label], value)
        end
    end
    if isempty(blocks) || any(isempty, values(blocks))
        error("Missing coefficient data")
    end
    return blocks
end

"""
    compare(reference, compiled; exact)

Check block names, lengths and coefficients. Return the number of matched values.
"""
function compare(reference, compiled; exact)
    keys(reference) == keys(compiled) || error(
        "Different output blocks: $(collect(keys(reference))) vs $(collect(keys(compiled)))",
    )
    for (label, expected) in reference
        actual = compiled[label]
        length(expected) == length(actual) || error(
            "$label: expected $(length(expected)) coefficients, got $(length(actual))",
        )
        for index in eachindex(expected, actual)
            reference_value = expected[index]
            compiled_value = actual[index]
            matches = if exact
                reference_value == compiled_value
            else
                isapprox(reference_value, compiled_value; atol = ABS_TOL, rtol = REL_TOL)
            end
            matches ||
                error("$label[$index]: Julia $reference_value, JuliaC $compiled_value")
        end
    end
    return sum(length, values(reference))
end

function @main(args::Vector{String})
    VERSION == v"1.13.3" || error("Expected Julia 1.13.3")
    ENV["JULIA_NUM_PRECOMPILE_TASKS"] = "1"
    ENV["JULIA_LOAD_PATH"] = "@:@stdlib"
    julia = `$(Base.julia_cmd()) --startup-file=no`
    reference_julia = `$julia --project=$SUITE`
    run(`$reference_julia -e 'using Pkg; Pkg.instantiate()'`)

    mktempdir(; prefix = "bcube-juliac-") do compiler_project
        compiler_julia = `$julia --project=$compiler_project`
        run(
            `$compiler_julia -e 'using Pkg; Pkg.add(PackageSpec(name="JuliaC", version=v"0.3.12"))'`,
        )

        for case in (EXACT_CASES..., ASSEMBLY_CASES...)
            println("Checking $case")
            flush(stdout)
            script = joinpath(SUITE, "$case.jl")
            reference = coefficients(read(`$reference_julia $script`, String))

            compiled = mktempdir(compiler_project; prefix = "$case-") do work
                command = `$compiler_julia -e 'using JuliaC; JuliaC.main(ARGS)' --
                    --trim=safe --output-exe $case --bundle bundle --project $SUITE $script`
                run(Cmd(command; dir = work))
                bundle = joinpath(work, "bundle")
                executable = joinpath(bundle, "bin", case)
                depot = joinpath(bundle, "share", "julia")
                return coefficients(
                    read(addenv(`$executable`, "JULIA_DEPOT_PATH" => depot), String),
                )
            end

            count = compare(reference, compiled; exact = case in EXACT_CASES)
            println("$case: $count coefficients matched")
            flush(stdout)
        end
    end
    return 0
end
