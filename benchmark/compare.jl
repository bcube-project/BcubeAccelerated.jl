using Pkg
using Printf
using Serialization
using Test

include("options.jl")

# Use the candidate's workload even when main does not yet contain benchmarks.
function measure(package, bcube, env, args)
    mkpath(env)
    cp(joinpath(@__DIR__, "../test/Project.toml"), joinpath(env, "Project.toml"))
    Pkg.activate(env)
    Pkg.develop([PackageSpec(; path = bcube), PackageSpec(; path = package)])
    Pkg.instantiate()
    output = joinpath(env, "times.bin")
    script = joinpath(@__DIR__, "measure.jl")
    run(`$(Base.julia_cmd()) --startup-file=no --project=$env $script $output $args`)
    return deserialize(output)
end

function report(io, baseline, candidate, revision, bcube_revision)
    println(io, "### CUDA linear assembly — median elapsed time (Julia $VERSION)\n")
    println(
        io,
        "Bcube.jl main at `$bcube_revision` for both runs. All meshes agree with main.\n",
    )
    println(io, "| Case | Mesh (points) | main ($revision) | Candidate | Change |")
    println(io, "| --- | ---: | ---: | ---: | ---: |")
    for (name, n) in sort(collect(keys(candidate)))
        before = baseline[name, n]
        after = candidate[name, n]
        change = 100 * (after / before - 1)
        @printf(
            io,
            "| %s | %d × %d | %.3f ms | %.3f ms | %+.1f%% |\n",
            name,
            n,
            n,
            before,
            after,
            change,
        )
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
    base_env = joinpath(tmp, "base-env")
    candidate_env = joinpath(tmp, "candidate-env")
    before = measure(baseline, bcube, base_env, ARGS)
    after = measure(dirname(@__DIR__), bcube, candidate_env, ARGS)
    @testset "CUDA assembly vs main" begin
        for (name, points) in pairs(sizes), n in points
            @testset "$name $n × $n" begin
                file = "$name-$n.bin"
                reference = deserialize(joinpath(base_env, file))
                candidate = deserialize(joinpath(candidate_env, file))
                for (field, vector) in pairs(reference)
                    @test candidate[field] ≈ vector
                end
            end
        end
    end
    report(stdout, before, after, revision, bcube_revision)
    if haskey(ENV, "BUILDKITE")
        open(`buildkite-agent annotate --context gpu-benchmark --style info`, "w") do io
            report(io, before, after, revision, bcube_revision)
        end
    end
end
