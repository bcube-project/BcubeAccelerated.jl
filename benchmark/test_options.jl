using Test

include("options.jl")

@testset "Benchmark mesh sizes" begin
    @test benchmark_sizes(String[]) == (; covo = [129], transport = [129])
    @test benchmark_sizes(["--covo-size=257"]) == (; covo = [257], transport = [129])
    @test benchmark_sizes(["--transport-size=2"]) == (; covo = [129], transport = [2])
    @test benchmark_sizes(["--covo-size=33,65,129,257"]) ==
          (; covo = [33, 65, 129, 257], transport = [129])
    args = ["--covo-size=33,65,129", "--transport-size=17,33"]
    expected = (; covo = [33, 65, 129], transport = [17, 33])
    @test benchmark_sizes(args) == expected
    @test benchmark_sizes(reverse(args)) == expected
    @test_throws ArgumentError benchmark_sizes(["--size=257"])
    for option in ("--covo-size", "--transport-size")
        for value in ("", "abc", "3.5", "-1", "0", "1")
            @test_throws ArgumentError benchmark_sizes(["$option=$value"])
        end
        for value in (",33", "33,", "33,,65", "33,abc", "1,33", "33,33", "33,129,65")
            @test_throws ArgumentError benchmark_sizes(["$option=$value"])
        end
        @test_throws ArgumentError benchmark_sizes(["$option=65", "$option=257"])
    end
end
