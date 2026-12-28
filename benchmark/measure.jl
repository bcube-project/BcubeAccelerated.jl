using BenchmarkTools
using CUDA
using Serialization

CUDA.functional(true) || error("A functional CUDA device is required")
# COVO reads the mesh size at module load time and the element type during setup.
ENV["BenchmarkMode"] = "true"
ENV["MeshConfig"] = "quad"
include("smoke.jl")

function synchronized_assembly(assemble)
    assemble()
    CUDA.synchronize()
    return nothing
end

function measure(path)
    cases = gpu_cases()
    serialize(joinpath(dirname(path), "vectors.bin"), check_cases(cases))
    open(path, "w") do io
        for (name, assemble) in pairs(cases)
            synchronized_assembly(assemble)
            trial = @benchmark synchronized_assembly($assemble) evals = 1 samples = 100
            println(io, name, " ", median(trial).time / 1e6)
        end
    end
    println("GPU: ", CUDA.name(CUDA.device()))
end

measure(only(ARGS))
