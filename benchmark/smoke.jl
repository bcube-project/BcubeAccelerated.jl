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

function check_cases(cases)
    local covo, volume, faces
    @testset "CUDA linear assembly benchmarks" begin
        covo = check_assembly(cases.covo)
        volume = check_assembly(() -> first(cases.transport()))
        faces = check_assembly(() -> last(cases.transport()))
    end
    return (; covo, volume, faces)
end
