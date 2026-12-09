using Bcube, BcubeAccelerated
using Adapt, JLArrays

mesh = rectangle_mesh(3, 3)
trial = TrialFESpace(FunctionSpace(:Taylor, 0), mesh, :discontinuous)
test = TestFESpace(trial)

for space in (trial, test)
    adapted = adapt(JLArray, space)
    dofs = Bcube.get_dhl(adapted)
    names = Bcube.get_dirichlet_boundary_tags(adapted)

    @assert get_ndofs(adapted) == 4 && Bcube.is_discontinuous(adapted)
    @assert dofs.iglob isa JLArray && dofs.offset isa JLArray && dofs.ndofs isa JLArray
    @assert names isa JLArray{Bcube.BoundaryName} && isempty(names)
    @assert Array(dofs.iglob) == Bcube.get_dhl(space).iglob
    if adapted isa TrialFESpace
        @assert isempty(Bcube.get_dirichlet_values(adapted))
    end
end

println("Adaptation of LinearTransport spaces without Dirichlet data OK")
