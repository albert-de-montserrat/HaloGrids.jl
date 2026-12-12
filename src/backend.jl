"""
GPU dispatch seam for pack/unpack and MPI-transport staging, overridden by the
CUDA/AMDGPU package extensions (`ext/HaloGridsCUDAExt.jl`,
`ext/HaloGridsAMDGPUExt.jl`) and resolved by ordinary multiple dispatch on the
array type — a GPU extension adds methods for `AnyCuArray`/`AnyROCArray` and
nothing else needs to change at the call sites in `halo_exchange.jl`. Unlike
the old package, no runtime "is the extension loaded" flag is needed at all.

GPU-specific cached state (streams, device buffers) lives behind the `Ref{Any}`
`gpu_cache` slot owned by the `Grid`'s `ExchangeCache` (see exchange_cache.jl),
never module-global.

For a plain CPU `AbstractArray`, `pack_target`/`unpack_source` are literally
`sendbuf`/`recvbuf` (the same host buffer packing has always used) and
`stage_send!`/`stage_recv!` are no-ops, so these four defaults reproduce
today's CPU behavior exactly, at zero extra runtime cost once specialized per
concrete array type.

For a GPU array, a device-resident buffer pool (owned by the grid's
`ExchangeCache.gpu_cache`, never module-global) is the actual pack/unpack
target/source — `pack!`/`unpack!` (halo_exchange.jl) then run entirely on
device via `copyto!`/`view`, unmodified, since GPUArrays.jl already gives
device arrays a generic strided `copyto!`. On a grid built with
`gpu_aware_mpi=true`, `mpi_sendbuf`/`mpi_recvbuf` (below) hand MPI that device
buffer itself. Otherwise the extension chooses how bytes reach MPI's host
buffer: AMDGPU's `stage_send!`/`stage_recv!` copy between the device buffer and
the host `sendbuf`/`recvbuf`; CUDA packs into page-locked host memory mapped
into the device address space instead of its device buffers, so it needs no
staging copy.
"""
pack_target(cache, i::Integer, n::Integer, ::Type{T}, len::Integer, ::AbstractArray) where {T} =
    sendbuf(cache, i, n, T, len)
unpack_source(cache, i::Integer, n::Integer, ::Type{T}, len::Integer, ::AbstractArray) where {T} =
    recvbuf(cache, i, n, T, len)
stage_send!(cache, i::Integer, n::Integer, ::Type{T}, len::Integer, ::AbstractArray) where {T} = nothing
stage_recv!(cache, i::Integer, n::Integer, ::Type{T}, len::Integer, ::AbstractArray) where {T} = nothing

"""
Buffers handed to `MPI.Isend`/`MPI.Irecv!`. The defaults are the host
`sendbuf`/`recvbuf`. A GPU extension returns the device buffer instead when the
grid was built with `gpu_aware_mpi=true`, and then `stage_send!`/`stage_recv!`
become no-ops. The CUDA extension also returns its own page-locked host buffer
for staged transport.

`prepare_mpi!` runs once per field and dimension after packing and before any
receive or send is posted. A GPU path uses it to wait for the pack kernels
and for the previous dimension's unpack kernels, which read and write the
buffers that MPI is about to access (device buffers with GPU-aware MPI; CUDA's
page-locked host buffers otherwise).
"""
mpi_sendbuf(cache, i::Integer, n::Integer, ::Type{T}, len::Integer, ::AbstractArray) where {T} =
    sendbuf(cache, i, n, T, len)
mpi_recvbuf(cache, i::Integer, n::Integer, ::Type{T}, len::Integer, ::AbstractArray) where {T} =
    recvbuf(cache, i, n, T, len)
prepare_mpi!(cache, ::AbstractArray) = nothing

# Device-selection seam. `topology` runs before any array exists, so there is no
# array type to dispatch on: instead a GPU extension pushes one backend object
# into `DEVICE_BACKENDS` from its `__init__` and adds a
# `select_device!(backend, local_rank)` method. Core never names a backend. The
# registry only records which GPU packages are loaded; it holds no grid or
# exchange state.
#
# `select_devices!` binds the calling rank once per process, on the first
# `topology` over more than one rank, so a later topology built on another
# communicator cannot move the rank to a different device after arrays exist.
const DEVICE_BACKENDS = Any[]
const DEVICE_SELECTED = Ref(false)

function register_device_backend!(backend)
    backend in DEVICE_BACKENDS || push!(DEVICE_BACKENDS, backend)
    return nothing
end

function select_devices!(comm::MPI.Comm)
    (isempty(DEVICE_BACKENDS) || DEVICE_SELECTED[] || MPI.Comm_size(comm) == 1) && return nothing
    comm_l = MPI.Comm_split_type(comm, MPI.COMM_TYPE_SHARED, MPI.Comm_rank(comm))
    local_rank = MPI.Comm_rank(comm_l)
    MPI.free(comm_l)
    for backend in DEVICE_BACKENDS
        select_device!(backend, local_rank)
    end
    DEVICE_SELECTED[] = true
    return nothing
end

function select_device! end

@inline prepare_mpi_fields!(cache, ::Tuple{}) = nothing
@inline function prepare_mpi_fields!(cache, fields::Tuple)
    prepare_mpi!(cache, fields[1].data)
    prepare_mpi_fields!(cache, Base.tail(fields))
end

# Stream seam for `@hide_halo_communication` (ParallelStencil extension). On a GPU
# backend the macro runs the boundary updates and the exchange on a high-priority
# stream while the inner region runs on another, so it must move the calling task,
# whose stream pack!/unpack! use, to that stream and back. `swap_stream!(stream)` makes
# `stream` the task's stream and returns the one to restore. GPU extensions add a
# method for their stream type. The fallback leaves the task's stream unchanged,
# which keeps the result correct and only loses the priority.
swap_stream!(stream) = stream

# More seams for `@hide_halo_communication`. The KernelAbstractions schedule has no
# stream pool of its own: `priority_stream(data)` returns a high-priority stream for the
# device of `data`, or `nothing` (the fallback) to select the blocking schedule.
# Both schedules call `implicit_sync!(data, enable)`, which switches the backend's implicit synchronization of an
# array between streams, which would otherwise make the exchange wait for the inner box.
priority_stream(data) = nothing
implicit_sync!(f::Field, enable::Bool) = implicit_sync!(f.data, enable)
function implicit_sync!(data, enable::Bool)
    p = parent(data)
    p === data || implicit_sync!(p, enable)
    return nothing
end
