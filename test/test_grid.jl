push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using Test
import MPI
using HaloGrids

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)

@testset "grid basics (N=$N)" for N in (2, 3)
    t = topology(ntuple(_ -> 0, N); comm=comm)
    nlocal = ntuple(d -> 4 + d, N)
    g = grid(t, nlocal)
    @test g.nlocal == nlocal
    @test ndims(g) == N
    @test g.origin == ntuple(_ -> 0.0, N)
    @test g.origin_on_vertex == false
    @test g.excache isa ExchangeCache
end

@testset "grid rejects invalid nlocal" begin
    t = topology((0, 0); comm=comm)
    @test_throws Exception grid(t, (0, 4))
    @test_throws Exception grid(t, (4, -1))
end

@testset "grid centered accepts any nlocal parity" begin
    t = topology((0, 0); comm=comm)
    for nl in (4, 5), onv in (false, true)
        @test grid(t, (nl, 4); origin_on_vertex=onv, centered=(true, false)).centered == (true, false)
    end
end

@testset "field(grid, A) rejects a halo width too large for the grid" begin
    g = grid(topology((1, 1); comm=MPI.COMM_SELF), (3, 6))
    @test_throws "grid.nlocal[1]=3 is smaller than 2*halowidths[1]=4" field(g, zeros(3, 6); halowidths=(2, 2))
end

@testset "grid global_size rejects nlocal < 3*halowidths in a communicating dimension" begin
    t1 = topology((1, 1); comm=MPI.COMM_SELF, periods=(true, false))
    # Periodic: nlocal = 1 + 2*2 = 5 < 6.
    @test_throws "needs nlocal[1] >= 3*halowidths[1]=6" grid(t1, (1, 4); global_size=true, halowidths=(2, 2))
    # Non-periodic single rank does not communicate: nglobal = 2*halowidths is fine.
    @test grid(t1, (4, 4); global_size=true, halowidths=(2, 2)).nlocal == (8, 4)
    t = topology((0, 0); comm=comm)
    if t.dims[1] > 1
        @test_throws "needs nlocal[1] >= 3*halowidths[1]=6" grid(t, (4, 8); global_size=true, halowidths=(2, 1))
    end
end

@testset "grid global_size derives nlocal from a global domain size (N=$N, periods=$periods)" for N in (2, 3),
    periods in (ntuple(_ -> false, N), ntuple(_ -> true, N), ntuple(d -> isodd(d), N))

    t = topology(ntuple(_ -> 0, N); comm=comm, periods=periods)
    hw = ntuple(d -> d == 1 ? 2 : 1, N)
    core = ntuple(d -> 3 + d, N)  # arbitrary per-rank interior size
    nglobal_req = ntuple(d -> t.dims[d] * core[d] + 2 * hw[d] * !periods[d], N)
    expected_nlocal = ntuple(d -> core[d] + 2 * hw[d], N)

    g = grid(t, nglobal_req; global_size=true, halowidths=hw)
    @test g.nlocal == expected_nlocal

    f = field(zeros(g.nlocal); halowidths=hw)
    for d in 1:N
        @test nglobal(g, f, d) == nglobal_req[d]
    end
end

@testset "grid global_size matches manual nlocal construction" begin
    t = topology((0, 0); comm=comm)
    hw = (1, 1)
    core = (30, 20)
    nglobal_req = (t.dims[1] * core[1] + 2 * hw[1], t.dims[2] * core[2] + 2 * hw[2])
    g_auto = grid(t, nglobal_req; global_size=true, halowidths=hw)
    g_manual = grid(t, (core[1] + 2 * hw[1], core[2] + 2 * hw[2]))
    @test g_auto.nlocal == g_manual.nlocal
end

@testset "grid global_size defaults halowidths to 1, matching field's own default" begin
    t = topology((0, 0); comm=comm)
    core = (10, 10)
    nglobal_req = (t.dims[1] * core[1] + 2, t.dims[2] * core[2] + 2)
    g = grid(t, nglobal_req; global_size=true)
    @test g.nlocal == (core[1] + 2, core[2] + 2)
end

@testset "grid global_size rejects a non-divisible global size" begin
    t = topology((0, 0); comm=comm)
    if t.dims[1] > 1
        @test_throws Exception grid(t, (t.dims[1] * 4 + 1, 8); global_size=true)
    end
end

@testset "two grids on the same topology have distinct caches" begin
    t = topology((0, 0); comm=comm)
    g1 = grid(t, (6, 6))
    g2 = grid(t, (6, 6))
    @test g1.excache !== g2.excache
end

MPI.Barrier(comm)
rank == 0 && println("test_grid.jl: all tests passed on $(MPI.Comm_size(comm)) ranks.")
MPI.Finalize()
