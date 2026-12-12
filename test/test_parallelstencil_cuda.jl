# @hide_halo_communication on ParallelStencil's CUDA backend: the stream schedule
# (outer slabs on high-priority streams, inner box on a low-priority stream while
# the boundary updates and a full update_halo! run on a high-priority one) must
# reproduce a blocking reference exactly, with position-dependent data, periodic
# and not, both transports, and widths that split or fall back.
#
# Gated on CUDA.functional(); exits cleanly without a GPU.
push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using Test
import MPI
using CUDA

if !CUDA.functional()
    println("test_parallelstencil_cuda.jl: CUDA not functional on this machine; skipping.")
    exit(0)
end

using HaloGrids
using ParallelStencil
@init_parallel_stencil(CUDA, Float64, 3)
const PSExt = Base.get_extension(HaloGrids, :HaloGridsParallelStencilExt)

@parallel_indices (i, j, k) function increment_owned!(A, s)
    A[i + 1, j + 1, k + 1] += s * (i + 10j + 100k)
    return nothing
end

@parallel_indices (i, j, k) function copy_xlo!(A)
    A[i, j, k] = A[i + 1, j, k]
    return nothing
end

@parallel_indices (i, j, k) function copy_yhi!(A)
    A[i, j, k] = A[i, j - 1, k]
    return nothing
end

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
const AWARE_MODES = MPI.has_cuda() ? (false, true) : (false,)

@testset "CUDA backend takes the stream schedule" begin
    @test PSExt.split_backend(@__MODULE__)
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
        @parallel ranges increment_owned!(B, 0.5)
        @parallel ranges increment_owned!(B, s)
        @parallel (1:1, 1:n, 1:n) copy_xlo!(B)
        @parallel (1:n, n:n, 1:n) copy_yhi!(B)
        update_halo!(g, reference)

        # Left queued on the task's stream: the macro must wait for it.
        @parallel_async ranges increment_owned!(A, 0.5)
        @hide_halo_communication g f boundary_width=widths begin
            @parallel ranges increment_owned!(A, s)
            @parallel (1:1, 1:n, 1:n) copy_xlo!(A)
            @parallel (1:n, n:n, 1:n) copy_yhi!(A)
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
    @hide_halo_communication g A boundary_width=(2, 2, 2) begin
        @parallel ranges increment_owned!(A, 1)
    end
    @test synchronizing(A)
    @test_throws ErrorException @hide_halo_communication g A boundary_width=(2, 2, 2) begin
        @parallel ranges increment_owned!(A, 1)
        error("boundary update failed")
    end
    @test synchronizing(A)
    @test !g.excache.pending
end

MPI.Barrier(comm)
rank == 0 && println("test_parallelstencil_cuda.jl: all tests passed.")
MPI.Finalize()
