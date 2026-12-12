import HaloGrids
import HaloGrids: ExchangeCache, MPI
using CUDA

# pack_target/unpack_source hand pack!/unpack! a device-accessible buffer
# instead of the core's host one. Contiguous slabs then use GPUArrays' copyto!
# (112 B of host allocation per call). For a strided slab, GPUArrays' copyto!
# goes through its broadcast machinery, measured at ~2.3 KB per call on
# CUDA.jl 6.3, so those use a one-line copy kernel instead (~670 B, all of it
# CUDA.jl's own kernel lookup + launch).
function copy_kernel!(dst, src)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i <= length(dst) && @inbounds dst[i] = src[i]
    return nothing
end

function kernel_copy!(dst, src)
    n = length(dst)
    n == 0 && return nothing
    threads = min(n, 256)
    @cuda threads=threads blocks=cld(n, threads) copy_kernel!(dst, src)
    return nothing
end

# A slab is contiguous iff every dimension before its last non-singleton range is full.
function is_contiguous(A, ranges::Tuple)
    k = length(ranges)
    while k > 1 && length(ranges[k]) == 1
        k -= 1
    end
    for d in 1:k-1
        length(ranges[d]) == size(A, d) || return false
    end
    return true
end

function HaloGrids.pack!(buf::AbstractVector, A::AnyCuArray, ranges::Tuple)
    v = view(A, ranges...)
    is_contiguous(A, ranges) ? copyto!(buf, v) : kernel_copy!(buf, v)
    return nothing
end
function HaloGrids.unpack!(A::AnyCuArray, buf::AbstractVector, ranges::Tuple)
    v = view(A, ranges...)
    is_contiguous(A, ranges) ? copyto!(v, buf) : kernel_copy!(v, buf)
    return nothing
end

# pack!/unpack! write and read the buffer MPI uses, so no staging copy is
# needed (the default no-op `stage_send!`/`stage_recv!` apply): a device buffer
# with GPU-aware MPI, otherwise a page-locked host buffer reached through its
# device mapping (see `PinnedBuffer` in shared.jl).
HaloGrids.pack_target(cache::ExchangeCache, i::Integer, n::Integer, ::Type{T}, len::Integer, ::AnyCuArray) where {T} =
    cache.gpu_aware_mpi ? gpu_sendbuf(cache, i, n, T, len) : pinned_sendbuf(cache, i, n, T, len)
HaloGrids.unpack_source(cache::ExchangeCache, i::Integer, n::Integer, ::Type{T}, len::Integer, ::AnyCuArray) where {T} =
    cache.gpu_aware_mpi ? gpu_recvbuf(cache, i, n, T, len) : pinned_recvbuf(cache, i, n, T, len)

# MPI gets the raw byte buffer behind the typed view pack_target/unpack_source
# returned. Both sides of a message use the same element type and length, so
# sending `nbytes` of `UInt8` is equivalent to sending `len` elements of `T`,
# and the plain byte vector avoids relying on MPI.jl's handling of
# reinterpreted views. The *_buf calls run first for their growth side effect.
function HaloGrids.mpi_sendbuf(cache::ExchangeCache, i::Integer, n::Integer, ::Type{T}, len::Integer, ::AnyCuArray) where {T}
    nbytes = len * sizeof(T)
    if cache.gpu_aware_mpi
        gpu_sendbuf(cache, i, n, T, len)
        return MPI.Buffer(cuda_cache!(cache).sendbufs[i][n], nbytes, MPI.Datatype(UInt8))
    end
    pinned_sendbuf(cache, i, n, T, len)
    return MPI.Buffer(cuda_cache!(cache).pinnedsend[i][n].host, nbytes, MPI.Datatype(UInt8))
end
function HaloGrids.mpi_recvbuf(cache::ExchangeCache, i::Integer, n::Integer, ::Type{T}, len::Integer, ::AnyCuArray) where {T}
    nbytes = len * sizeof(T)
    if cache.gpu_aware_mpi
        gpu_recvbuf(cache, i, n, T, len)
        return MPI.Buffer(cuda_cache!(cache).recvbufs[i][n], nbytes, MPI.Datatype(UInt8))
    end
    pinned_recvbuf(cache, i, n, T, len)
    return MPI.Buffer(cuda_cache!(cache).pinnedrecv[i][n].host, nbytes, MPI.Datatype(UInt8))
end

# Pack kernels, and the previous dimension's unpack kernels, run asynchronously
# on the task's stream and use the same buffers MPI is about to access.
function HaloGrids.prepare_mpi!(cache::ExchangeCache, ::AnyCuArray)
    CUDA.synchronize()
    return nothing
end

# See `swap_stream!` in backend.jl (used by @hide_halo_communication).
function HaloGrids.swap_stream!(stream::CuStream)
    previous = CUDA.stream()
    CUDA.stream!(stream)
    return previous
end

# See `priority_stream` and `implicit_sync!` in backend.jl.
# shortcut: one stream per task, created for the task's current device; key it by
# device when a task exchanges on several GPUs.
function HaloGrids.priority_stream(::AnyCuArray)
    return get!(task_local_storage(), :HaloGridsPriorityStream) do
        CuStream(; flags=CUDA.STREAM_NON_BLOCKING, priority=last(CUDA.priority_range()))
    end::CuStream
end
function HaloGrids.implicit_sync!(data::CuArray, enable::Bool)
    isdefined(CUDA, :enable_synchronization!) && CUDA.enable_synchronization!(data, enable)
    return nothing
end
