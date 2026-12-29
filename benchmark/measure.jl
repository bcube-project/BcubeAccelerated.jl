using BenchmarkTools
using CUDA
using Serialization

CUDA.functional(true) || error("A functional CUDA device is required")
ENV["BenchmarkMode"] = "true"
ENV["MeshConfig"] = "quad"
include("options.jl")
include("smoke.jl")

function synchronized_assembly(assemble)
    assemble()
    CUDA.synchronize()
    return nothing
end

function measure_case(assemble, check, path)
    serialize(path, check(assemble))
    synchronized_assembly(assemble)
    trial = @benchmark synchronized_assembly($assemble) evals = 1 samples = 100
    return median(trial).time / 1e6
end

function measure(path, sizes)
    times = Dict{Tuple{Symbol, Int}, Float64}()
    cases = (
        (:covo, covo_case, check_covo),
        (:transport, transport_case, check_transport),
    )
    @testset "CUDA linear assembly benchmarks" begin
        for (name, setup, check) in cases
            for n in sizes[name]
                @testset "$name $n × $n" begin
                    vectors = joinpath(dirname(path), "$name-$n.bin")
                    times[name, n] = measure_case(setup(n), check, vectors)
                end
            end
        end
    end
    serialize(path, times)
    println("GPU: ", CUDA.name(CUDA.device()))
end

measure(first(ARGS), benchmark_sizes(ARGS[2:end]))
