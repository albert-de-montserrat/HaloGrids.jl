# @hide_halo_communication with a KernelAbstractions launch on CUDA: the stream
# schedule (outer slabs, boundary updates and a full update_halo! on a
# high-priority stream, inner box on the task's stream) must reproduce a blocking
# reference exactly, with position-dependent data, periodic and not, both
# transports, and widths that split or fall back.
#
# Gated on CUDA.functional(); exits cleanly without a GPU.
using Test
import MPI
using CUDA

if !CUDA.functional()
    println("test_kernelabstractions_cuda.jl: CUDA not functional on this machine; skipping.")
    exit(0)
end

using HaloGrids
using KernelAbstractions

@kernel function increment_owned!(A, s)
    i, j, k = @index(Global, NTuple)
    A[i + 1, j + 1, k + 1] += s * (i + 10j + 100k)
end

@kernel function copy_xlo!(A)
    i, j, k = @index(Global, NTuple)
    A[i, j, k] = A[i + 1, j, k]
end

@kernel function copy_yhi!(A)
    i, j, k = @index(Global, NTuple)
    A[i, j, k] = A[i, j - 1, k]
end

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
const AWARE_MODES = MPI.has_cuda() ? (false, true) : (false,)
const backend = CUDABackend()

@testset "CUDA arrays take the stream schedule" begin
    A = CUDA.zeros(4, 4, 4)
    stream = HaloGrids.priority_stream(A)
    @test stream isa CuStream
    @test stream !== CUDA.stream()
    @test HaloGrids.priority_stream(view(A, 1:2, :, :)) === stream
end

# (19, 1, 1) leaves no inner x points for n = 40 and takes the blocking fallback.
@testset "stream schedule matches blocking (periods=$periods, gpu_aware_mpi=$aware, widths=$widths)" for
        periods in ((true, true, true), (false, false, true)), aware in AWARE_MODES,
        widths in ((1, 1, 1), (3, 2, 1), (16, 2, 2), (19, 1, 1))
    t = topology((0, 0, 0); comm, periods)
    n = 40
    g = grid(t, (n, n, n); gpu_aware_mpi=aware)
    init = CuArray([1e6 * rank + i + 100j + 10_000k for i in 1:n, j in 1:n, k in 1:n])
    f = field(copy(init))
    reference = field(copy(init))
    A, B = f.data, reference.data
    ranges = (1:n-2, 1:n-2, 1:n-2)
    task_stream = CUDA.stream()
    for s in 1:3
        increment_owned!(backend)(B, 0.5; ndrange=ranges)
        increment_owned!(backend)(B, s; ndrange=ranges)
        copy_xlo!(backend)(B; ndrange=(1:1, 1:n, 1:n))
        copy_yhi!(backend)(B; ndrange=(1:n, n:n, 1:n))
        update_halo!(g, reference)

        # Left queued on the task's stream: the macro must wait for it.
        increment_owned!(backend)(A, 0.5; ndrange=ranges)
        @hide_halo_communication g f boundary_width=widths begin
            increment_owned!(backend)(A, s; ndrange=ranges)
            copy_xlo!(backend)(A; ndrange=(1:1, 1:n, 1:n))
            copy_yhi!(backend)(A; ndrange=(1:n, n:n, 1:n))
        end
        @test CUDA.stream() === task_stream
        @test Array(A) == Array(B)
        @test !g.excache.pending
    end
end

# The schedule switches implicit synchronization of the exchanged arrays off while
# two streams use them. It must be back on afterwards, also after a throwing
# boundary update. (`synchronizing` is a private CUDA.jl field: no public query.)
synchronizing(A) = !hasfield(typeof(A.data[]), :synchronizing) || A.data[].synchronizing
@testset "implicit synchronization is restored" begin
    t = topology((0, 0, 0); comm, periods=(true, true, true))
    n = 40
    g = grid(t, (n, n, n))
    A = CUDA.zeros(Float64, n, n, n)
    ranges = (1:n-2, 1:n-2, 1:n-2)
    task_stream = CUDA.stream()
    @hide_halo_communication g A boundary_width=(2, 2, 2) begin
        increment_owned!(backend)(A, 1; ndrange=ranges)
    end
    @test synchronizing(A)
    @test_throws ErrorException @hide_halo_communication g A boundary_width=(2, 2, 2) begin
        increment_owned!(backend)(A, 1; ndrange=ranges)
        error("boundary update failed")
    end
    @test synchronizing(A)
    @test CUDA.stream() === task_stream
    @test !g.excache.pending
end

MPI.Barrier(comm)
rank == 0 && println("test_kernelabstractions_cuda.jl: all tests passed.")
MPI.Finalize()
