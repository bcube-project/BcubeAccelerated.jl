using CUDA
using Test

include("cases.jl")

function check_assembly(assemble)
    # Copy before repeating because the assembly can reuse its output buffers.
    result = assemble()
    @test result isa CuVector
    reference = Array(result)
    @test all(isfinite, reference)
    @test any(!iszero, reference)
    # Atomic additions can differ in their summation order.
    @test Array(assemble()) ≈ reference
    return reference
end

function check_covo(assemble)
    return (; covo = check_assembly(assemble))
end

function check_transport(assemble)
    volume = check_assembly(() -> first(assemble()))
    faces = check_assembly(() -> last(assemble()))
    return (; volume, faces)
end
