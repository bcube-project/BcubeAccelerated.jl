using Bcube, BcubeAccelerated
using Adapt
using LinearAlgebra: diag, dot

const VELOCITY = Bcube.SA[1.0, 0.0]

function upwind(inside, outside, normal)
    speed = dot(VELOCITY, normal)
    return speed > 0 ? speed * inside : speed * outside
end

function transport_solution(trial, domains, mass_diagonal, concentration, timestep, steps)
    test = TestFESpace(trial)
    field = FEFunction(trial, concentration)
    cells, interior, inlet, outlet = domains
    volume = Measure(cells, 1)
    interior_surface = Measure(interior, 1)
    inlet_surface = Measure(inlet, 1)
    outlet_surface = Measure(outlet, 1)
    interior_normal = get_face_normals(interior)
    inlet_normal = get_face_normals(inlet)
    outlet_normal = get_face_normals(outlet)

    interior_flux = upwind ∘ (side⁻(field), side⁺(field), side⁻(interior_normal))
    outlet_flux = upwind ∘ (side⁻(field), 0.0, side⁻(outlet_normal))
    convection(v) = ∫(dot(VELOCITY * field, ∇(v)))volume
    interior_term(v) = ∫(interior_flux * jump(v))interior_surface
    outlet_term(v) = ∫(outlet_flux * side⁻(v))outlet_surface

    volume_residual = similar(concentration)
    face_residual = similar(concentration)
    for step in 1:steps
        time = (step - 1) * timestep
        incoming = PhysicalFunction(x -> VELOCITY .* cos(3 * x[2]) * sin(4 * time))
        inlet_term(v) = ∫(dot(side⁻(incoming), side⁻(inlet_normal)) * side⁻(v))inlet_surface

        fill!(volume_residual, 0.0)
        fill!(face_residual, 0.0)
        assemble_linear!(volume_residual, convection, test)
        assemble_linear!(face_residual, interior_term, test)
        assemble_linear!(face_residual, outlet_term, test)
        assemble_linear!(face_residual, inlet_term, test)
        concentration .+= timestep .* (volume_residual .- face_residual) ./ mass_diagonal
    end
    return Array(concentration)
end

"""
    check_transport_assembly(to)

Compare all transport solution values with the CPU reference after six steps.
Use `to` to transfer the spaces, domains and buffers to the accelerator.
"""
function check_transport_assembly(to)
    mesh = rectangle_mesh(8, 8; xmin = -1.0, xmax = 1.0, ymin = -1.0, ymax = 1.0)
    trial = TrialFESpace(FunctionSpace(:Taylor, 0), mesh, :discontinuous)
    domains = (
        CellDomain(mesh),
        InteriorFaceDomain(mesh),
        BoundaryFaceDomain(mesh, "xmin"),
        BoundaryFaceDomain(mesh, ("xmax", "ymin", "ymax")),
    )
    volume = Measure(first(domains), 1)
    mass(u, v) = ∫(u * v)volume
    mass_diagonal = diag(assemble_bilinear(mass, trial, TestFESpace(trial)))
    initial = zeros(get_ndofs(trial))

    expected = transport_solution(trial, domains, mass_diagonal, copy(initial), 0.25, 6)
    actual = transport_solution(
        adapt(to, trial),
        adapt(to, domains),
        adapt(to, mass_diagonal),
        adapt(to, initial),
        0.25,
        6,
    )
    @assert maximum(abs, expected) > 0
    @assert actual ≈ expected
    println("Transport assembly matches the CPU solution for all ", length(expected), " degrees of freedom")
end

if abspath(PROGRAM_FILE) == @__FILE__
    import CUDA
    CUDA.allowscalar(false)
    check_transport_assembly(CUDA.CuArray)
end
