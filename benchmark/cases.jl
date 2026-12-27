using Bcube
using TimerOutputs

include("../test/linear_transport_gpu.jl")
include("../test/covo_gpu.jl")

function gpu_cases()
    (; u, V, params) = CovoGpu.setup_covo(CovoGpu.backend)
    l = CovoGpu.residual_form(u, params)
    covo() = assemble_linear(l, V)

    disable_timer!(LinearTransportGpu.to)
    problem = LinearTransportGpu.setup_transport(
        129,
        129,
        LinearTransportGpu.degree,
        LinearTransportGpu.backend,
    )
    # Exercise volume and face fluxes with a fixed nonzero state and inflow.
    fill!(problem.u.dofValues, 1.0)
    transport() = problem.assemble!(0.25)

    return (; covo, transport)
end
