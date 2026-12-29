using Pkg
using Printf
using Serialization
using Test

include("options.jl")

# Use the candidate's workload even when main does not yet contain benchmarks.
function measure(package, bcube, env, sizes)
    mkpath(env)
    cp(joinpath(@__DIR__, "../test/Project.toml"), joinpath(env, "Project.toml"))
    Pkg.activate(env)
    Pkg.develop([PackageSpec(; path = bcube), PackageSpec(; path = package)])
    Pkg.instantiate()
    output = joinpath(env, "results.txt")
    script = joinpath(@__DIR__, "measure.jl")
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$env $script $output`
    run(
        addenv(
            cmd,
            "COVO_SIZE" => string(sizes.covo),
            "TRANSPORT_SIZE" => string(sizes.transport),
        ),
    )
    times = Dict(name => parse(Float64, ms) for (name, ms) in split.(readlines(output)))
    return (; times, vectors = deserialize(joinpath(env, "vectors.bin")))
end

function report(io, baseline, candidate, revision, bcube_revision, sizes)
    println(io, "### CUDA linear assembly — median elapsed time (Julia $VERSION)\n")
    println(io, "Bcube.jl main at `$bcube_revision` for both runs.\n")
    (; covo, transport) = sizes
    println(
        io,
        "COVO ($covo × $covo points) and transport ($transport × $transport points) agree with main.\n",
    )
    println(io, "| Case | main ($revision) | Candidate | Change |")
    println(io, "| --- | ---: | ---: | ---: |")
    for name in sort(collect(keys(candidate)))
        before = baseline[name]
        after = candidate[name]
        change = 100 * (after / before - 1)
        @printf(io, "| %s | %.3f ms | %.3f ms | %+.1f%% |\n", name, before, after, change)
    end
end

mktempdir() do tmp
    sizes = benchmark_sizes(ARGS)
    revision = readchomp(`git rev-parse --short FETCH_HEAD`)
    baseline = mkdir(joinpath(tmp, "baseline"))
    run(pipeline(`git archive $revision`, `tar -xf - -C $baseline`))
    # Resolve Bcube/main once so a push between measurements cannot change it.
    bcube = joinpath(tmp, "Bcube.jl")
    url = "https://github.com/bcube-project/Bcube.jl.git"
    run(`git clone --depth 1 --branch main $url $bcube`)
    bcube_revision = readchomp(`git -C $bcube rev-parse --short HEAD`)
    before = measure(baseline, bcube, joinpath(tmp, "base-env"), sizes)
    after = measure(dirname(@__DIR__), bcube, joinpath(tmp, "candidate-env"), sizes)
    @testset "CUDA assembly vs main" begin
        for (name, reference) in pairs(before.vectors)
            @testset "$name" begin
                @test after.vectors[name] ≈ reference
            end
        end
    end
    report(stdout, before.times, after.times, revision, bcube_revision, sizes)
    if haskey(ENV, "BUILDKITE")
        open(`buildkite-agent annotate --context gpu-benchmark --style info`, "w") do io
            report(io, before.times, after.times, revision, bcube_revision, sizes)
        end
    end
end
