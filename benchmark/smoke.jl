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
end

@testset "CUDA linear assembly benchmarks" begin
    cases = gpu_cases()
    @testset "COVO" begin
        check_assembly(cases.covo)
    end
    @testset "Transport volume and faces" begin
        check_assembly(() -> first(cases.transport()))
        check_assembly(() -> last(cases.transport()))
    end
end
