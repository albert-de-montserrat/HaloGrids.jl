push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using Test
import MPI
using HaloGrids

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
nprocs = MPI.Comm_size(comm)

@testset "topology matches raw MPI.Cart_* (N=$N, periods=$periods)" for N in (2, 3),
    periods in (ntuple(_ -> false, N), ntuple(_ -> true, N))

    t = topology(ntuple(_ -> 0, N); comm=comm, periods=periods)

    ref_dims = Tuple(MPI.Dims_create(nprocs, zeros(Int, N)))
    ref_comm = MPI.Cart_create(comm, collect(ref_dims); periodic=collect(periods), reorder=true)
    ref_coords = Tuple(Int.(MPI.Cart_coords(ref_comm)))
    ref_neighbors = ntuple(d -> Int.(MPI.Cart_shift(ref_comm, d - 1, 1)), N)

    @test t.dims == ref_dims
    @test t.periods == periods
    @test t.coords == ref_coords
    @test t.neighbors == ref_neighbors
    @test ndims(t) == N
end

@testset "two topologies from the same comm don't share a communicator" begin
    t1 = topology((0, 0); comm=comm)
    t2 = topology((0, 0); comm=comm)
    @test t1.comm != t2.comm
end

@testset "topology from an existing Cartesian communicator (N=$N, periods=$periods)" for N in (2, 3),
    periods in (ntuple(_ -> false, N), ntuple(_ -> true, N))

    dims = Tuple(MPI.Dims_create(nprocs, zeros(Int, N)))
    ref_comm = MPI.Cart_create(comm, collect(dims); periodic=collect(periods), reorder=false)
    t = topology(ref_comm)

    @test t.comm == ref_comm   # shared, not duplicated
    @test ndims(t) == N
    @test t.dims == dims
    @test t.periods == periods
    @test t.rank == MPI.Comm_rank(ref_comm)
    @test t.coords == Tuple(Int.(MPI.Cart_coords(ref_comm)))
    @test t.neighbors == ntuple(d -> Int.(MPI.Cart_shift(ref_comm, d - 1, 1)), N)

    # Same layout through topology(dims): the exchanged arrays must agree bitwise.
    t_ref = topology(dims; comm=comm, periods=periods, reorder=false)
    nlocal = ntuple(d -> 4 + d, N)
    fill_pos() = Float64[rank * 100_000 + LinearIndices(nlocal)[ci] for ci in CartesianIndices(nlocal)]
    A, B = fill_pos(), fill_pos()
    update_halo!(grid(t, nlocal), field(A; halowidths=ntuple(_ -> 1, N)))
    update_halo!(grid(t_ref, nlocal), field(B; halowidths=ntuple(_ -> 1, N)))
    @test A == B
    @test nprocs == 1 && !any(periods) || A != fill_pos()   # some halo was written
end

@testset "topology(comm_cart) rejects unsupported communicators" begin
    @test_throws "requires a Cartesian communicator" topology(comm)
    comm1d = MPI.Cart_create(comm, [nprocs]; periodic=[false], reorder=false)
    @test_throws "only 2D and 3D" topology(comm1d)
end

@testset "invalid dims rejected" begin
    @test_throws Exception topology((1,); comm=comm)          # 1D unsupported
    @test_throws Exception topology((1, 1, 1, 1); comm=comm)  # 4D unsupported
    @test_throws Exception topology((-1, 0); comm=comm)       # negative
end

MPI.Barrier(comm)
rank == 0 && println("test_topology.jl: all tests passed on $nprocs ranks.")
MPI.Finalize()
