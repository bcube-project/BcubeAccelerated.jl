function benchmark_sizes(args)
    usage = "Usage: julia benchmark/compare.jl [--covo-size=N] [--transport-size=N] (integer N >= 2)"
    sizes = Dict{String, Int}()
    for arg in args
        option = match(r"^--(covo|transport)-size=([0-9]+)$", arg)
        isnothing(option) && throw(ArgumentError(usage))
        name, value = option.captures
        haskey(sizes, name) && throw(ArgumentError("Duplicate --$name-size option"))
        n = tryparse(Int, value)
        (isnothing(n) || n < 2) && throw(ArgumentError(usage))
        sizes[name] = n
    end
    return (; covo = get(sizes, "covo", 129), transport = get(sizes, "transport", 129))
end
