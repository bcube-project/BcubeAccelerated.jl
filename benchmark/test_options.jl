using Test

include("options.jl")

@testset "Benchmark mesh sizes" begin
    @test benchmark_sizes(String[]) === (; covo = 129, transport = 129)
    @test benchmark_sizes(["--covo-size=257"]) === (; covo = 257, transport = 129)
    @test benchmark_sizes(["--transport-size=2"]) === (; covo = 129, transport = 2)
    args = ["--covo-size=65", "--transport-size=257"]
    @test benchmark_sizes(args) === (; covo = 65, transport = 257)
    @test benchmark_sizes(reverse(args)) === benchmark_sizes(args)
    @test_throws ArgumentError benchmark_sizes(["--size=257"])
    for option in ("--covo-size", "--transport-size")
        for value in ("", "abc", "3.5", "-1", "0", "1")
            @test_throws ArgumentError benchmark_sizes(["$option=$value"])
        end
        @test_throws ArgumentError benchmark_sizes(["$option=65", "$option=257"])
    end
end
