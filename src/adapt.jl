import Bcube:
    AbstractCellDomain,
    AbstractFaceDomain,
    AllFaceDomain,
    CellInfo,
    CellPoint,
    Connectivity,
    DofHandler,
    DomainIterator,
    FaceInfo,
    FacePoint,
    FaceSidePair,
    LazyMapOver,
    Mesh,
    MeshConnectivity,
    NullOperator,
    PhysicalDomain,
    ReferenceDomain,
    Side⁻,
    Side⁺,
    SingleFESpace,
    SingleFieldFEFunction,
    TrialFESpace,
    boundary_faces,
    boundary_nodes,
    connectivities,
    entities,
    get_args,
    get_cellinfo_n,
    get_cellinfo_p,
    get_cell_shape_functions,
    get_cell_side_n,
    get_cell_side_p,
    get_coords,
    get_dof,
    get_dirichlet_boundary_tags,
    get_dirichlet_values,
    get_element_index,
    get_element_type,
    get_function_space,
    get_metadata,
    get_quadrature,
    idof_by_face_with_bounds,
    indices,
    integrate_on_ref_element,
    is_continuous,
    nfaces,
    nlayers,
    shape,
    _get_dhl,
    _get_index,
    _scalar_shape_functions
import Bcube.LazyOperators: LazyOperator, LazyWrap

#>>>>>>>> Adapt some structures

Adapt.@adapt_structure Connectivity

function Adapt.adapt_structure(to, conn::MeshConnectivity{C, F, T, B}) where {C, F, T, B}
    layers = adapt(to, nlayers(conn))
    ind = adapt(to, indices(conn))
    MeshConnectivity{typeof(ind), F, T, B, typeof(layers)}(layers, ind)
end

function Adapt.adapt_structure(to, mesh::Mesh)
    nodes_gpu = adapt(to, get_nodes(mesh))
    entities_gpu = adapt(to, entities(mesh))
    connectivities_gpu = adapt(to, connectivities(mesh))
    bc_names_gpu = adapt(to, mesh.bc_names)
    bc_nodes_gpu = adapt(to, boundary_nodes(mesh))
    bc_faces_gpu = adapt(to, boundary_faces(mesh))
    metadata_gpu = adapt(to, get_metadata(mesh))
    abs_node = adapt(to, Bcube.get_absolute_node_indices(mesh))
    abs_cell = adapt(to, Bcube.get_absolute_cell_indices(mesh))
    backend_gpu = BcubeAccelerated.BcubeBackendAcc(get_backend(adapt(to, ones(1))))

    return Mesh{topodim(mesh), spacedim(mesh)}(
        nodes_gpu,
        entities_gpu,
        connectivities_gpu,
        bc_names_gpu,
        bc_nodes_gpu,
        bc_faces_gpu,
        abs_node,
        abs_cell,
        metadata_gpu,
        backend_gpu,
    )
end

#Adapt.@adapt_structure FaceInfo

function Adapt.adapt_structure(to, cinfo::CellInfo)
    cellindex_gpu = adapt(to, cellindex(cinfo))
    celltype_gpu = adapt(to, celltype(cinfo))
    nodes_gpu = adapt(to, nodes(cinfo))
    nodes_index_gpu = adapt(to, get_nodes_index(cinfo))

    CellInfo{typeof(celltype_gpu), typeof(nodes_gpu), typeof(nodes_index_gpu)}(
        cellindex_gpu,
        celltype_gpu,
        nodes_gpu,
        nodes_index_gpu,
    )
end

Adapt.@adapt_structure Bcube.SubDomain
Adapt.@adapt_structure Bcube.SubDomainIterator

"""
    adapt_subdomains(to, domain)

Adapt each subdomain so that its index storage follows `to`. Return the
adapted groups as a tuple, including when the source domain stores a vector.
"""
function adapt_subdomains(to, domain)
    map(group -> adapt(to, group), Tuple(Bcube.get_subdomains(domain)))
end

"""
    Adapt.adapt_structure(to, domain::CellDomain)

Rebuild the domain with adapted mesh, subdomains and tags.
"""
function Adapt.adapt_structure(to, domain::CellDomain)
    return CellDomain(
        adapt(to, Bcube.get_mesh(domain)),
        adapt_subdomains(to, domain),
        adapt(to, Bcube.get_unique_tags(domain)),
    )
end

"""
    Adapt.adapt_structure(to, domain::InteriorFaceDomain)

Rebuild the domain with adapted mesh, subdomains and tags.
"""
function Adapt.adapt_structure(to, domain::InteriorFaceDomain)
    return InteriorFaceDomain(
        adapt(to, Bcube.get_mesh(domain)),
        adapt_subdomains(to, domain),
        adapt(to, Bcube.get_unique_tags(domain)),
    )
end

Adapt.@adapt_structure Bcube.PeriodicBCType

function Adapt.adapt_structure(to, b::BoundaryFaceDomain)
    mesh = adapt(to, Bcube.get_mesh(b))
    bc = adapt(to, Bcube.get_bc(b))
    labels = adapt(to, b.labels)
    cache = adapt(to, Bcube.get_cache(b))
    subdomains = adapt_subdomains(to, b)
    uniqueTags = adapt(to, Bcube.get_unique_tags(b))

    BoundaryFaceDomain{
        typeof(mesh),
        typeof(bc),
        typeof(labels),
        typeof(cache),
        typeof(subdomains),
        typeof(uniqueTags),
    }(
        mesh,
        bc,
        labels,
        cache,
        subdomains,
        uniqueTags,
    )
end

Adapt.@adapt_structure Measure

Adapt.@adapt_structure DofHandler

function Adapt.adapt_structure(to, feSpace::SingleFESpace{S, FS}) where {S, FS}
    dhl = adapt(to, _get_dhl(feSpace))
    tags = adapt(to, get_dirichlet_boundary_tags(feSpace))
    SingleFESpace{S, FS, typeof(dhl), typeof(tags)}(
        get_function_space(feSpace),
        dhl,
        is_continuous(feSpace),
        tags,
    )
end

function Adapt.adapt_structure(to, feSpace::MultiFESpace{N}) where {N}
    feSpaces = map(Base.Fix1(adapt, to), feSpace.feSpaces)
    mapping = adapt(to, feSpace.mapping)
    Bcube.MultiFESpace{N, typeof(feSpaces), typeof(mapping)}(
        feSpaces,
        mapping,
        feSpace.arrayOfStruct,
    )
end

Adapt.@adapt_structure TestFESpace
"""
    Adapt.adapt_structure(to, space::TrialFESpace)

Adapt the underlying space and each Dirichlet function. Store adapted
functions in a tuple so heterogeneous functions retain their individual types.
"""
function Adapt.adapt_structure(to, space::TrialFESpace)
    values = get_dirichlet_values(space)
    functions = values isa AbstractVector ? Tuple(values) : values
    return TrialFESpace(adapt(to, parent(space)), adapt(to, functions))
end
Adapt.@adapt_structure SingleFieldFEFunction

# Adapt the stored operand tuple as a whole to preserve tuple-valued operands.
Adapt.@adapt_structure LazyOperator
Adapt.@adapt_structure LazyWrap

function Adapt.adapt_structure(to, expression::Side⁻{O}) where {O}
    arguments = adapt(to, get_args(expression))
    return Side⁻{O, typeof(arguments)}(arguments)
end

function Adapt.adapt_structure(to, expression::Side⁺{O}) where {O}
    arguments = adapt(to, get_args(expression))
    return Side⁺{O, typeof(arguments)}(arguments)
end

#<<<<<<<< Adapt some structures

"""
    Bcube.boundary_faces(mesh::Mesh, name::BoundaryName)

Resolve a named boundary on the host for a mesh backed by GPU arrays.
Return the group's face indices on the device.
"""
function Bcube.boundary_faces(
    mesh::Mesh{D, S, N},
    name::Bcube.BoundaryName,
) where {D, S, N <: AbstractGPUArray}
    # Resolve the selected boundary on the host. Keep its face indices on the device.
    position = Bcube.boundary_index(Array(mesh.bc_names), name; required = true)
    groups = boundary_faces(mesh)
    offsets = Array(view(Bcube.get_offsets(groups), position:(position + 1)))
    return groups[][offsets[1]:(offsets[2] - 1)]
end

@kernel function inner_faces_kernel!(n_neighbors, @Const(f2c))
    iface = @index(Global)
    n_neighbors[iface] = length(f2c[iface])
end

function Bcube.inner_faces(mesh::Mesh{T, S, N}) where {T, S, N <: AbstractGPUArray}
    # TODO : recall why we can't just use `n_neighbors = AK.map(length, f2c)` ?
    # (maybe I haven't tried)
    f2c = indices(connectivities(mesh, :f2c))
    backend = get_backend(get_nodes(mesh))
    n_neighbors = KernelAbstractions.zeros(backend, eltype(f2c), nfaces(mesh))
    inner_faces_kernel!(backend, WORKGROUP_SIZE)(
        n_neighbors,
        f2c;
        ndrange = size(n_neighbors),
    )
    return findall(n_neighbors .> 1)
end

Adapt.adapt_structure(to::AbstractBcubeBackendAcc, x) = adapt_structure(get_backend(to), x)

Adapt.adapt(to::Bcube.AbstractBcubeBackend, x) = x
Adapt.adapt(to::AbstractBcubeBackendAcc, x) = adapt(get_backend(to), x)
