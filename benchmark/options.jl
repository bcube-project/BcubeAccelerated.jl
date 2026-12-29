function benchmark_sizes(args)
    usage =
        "Usage: julia benchmark/compare.jl [--covo-size=N,...] [--transport-size=N,...] " *
        "(strictly increasing integers N >= 2)"
    sizes = Dict{String, Vector{Int}}()
    for arg in args
        option = match(r"^--(covo|transport)-size=([0-9,]+)$", arg)
        isnothing(option) && throw(ArgumentError(usage))
        name, value = option.captures
        haskey(sizes, name) && throw(ArgumentError("Duplicate --$name-size option"))
        points = Int[]
        for token in split(value, ',')
            n = tryparse(Int, token)
            (isnothing(n) || n < 2 || (!isempty(points) && n <= last(points))) &&
                throw(ArgumentError(usage))
            push!(points, n)
        end
        sizes[name] = points
    end
    return (; covo = get(sizes, "covo", [129]), transport = get(sizes, "transport", [129]))
end
