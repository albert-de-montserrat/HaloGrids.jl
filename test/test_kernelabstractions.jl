# @hide_halo_communication with a KernelAbstractions launch on the CPU backend.
# The public macro runs blocking there (no priority stream); the internal split
# macro keeps the partition and the split schedule covered.
using Test
using MPI
using HaloGrids
using KernelAbstractions
const KAExt = Base.get_extension(HaloGrids, :HaloGridsKernelAbstractionsExt)

@kernel function increment3!(A)
    i, j, k = @index(Global, NTuple)
    A[i + 1, j + 1, k + 1] += i + 10j + 100k
end

@kernel function increment2!(A)
    i, j = @index(Global, NTuple)
    A[i + 1, j + 1] += i + 10j
end

MPI.Init()
const backend = CPU()

@testset "partition is a disjoint cover" begin
    for (ranges, widths) in (((1:9, 1:8, 1:7), (1, 2, 3)), ((2:12, 0:6), (3, 1)), ((1:5,), (2,)))
        @test KAExt.can_overlap(widths, ranges)
        count = zeros(Int, map(r -> 0:last(r)+1, ranges) .|> length)
        offset = CartesianIndex(map(_ -> 1, ranges))  # ranges may start at 0
        for r in (KAExt.inner_ranges(widths, ranges), KAExt.outer_ranges(widths, ranges)...)
            count[CartesianIndices(r) .+ offset] .+= 1
        end
        @test all(==(1), count[CartesianIndices(ranges) .+ offset])
        @test sum(count) == prod(length, ranges)
    end
    @test KAExt.to_ranges((4, 2:5)) == (1:4, 2:5)
    @test KAExt.to_ranges(CartesianIndices((2:3, 1:4))) == (2:3, 1:4)
    @test !KAExt.can_overlap((2, 1), (1:4, 1:8))
    @test_throws ArgumentError KAExt.can_overlap((0, 1), (1:4, 1:4))
    @test_throws ArgumentError KAExt.can_overlap((1,), (1:4, 1:4))
end

@testset "3D split schedule matches blocking" begin
    t = topology((0, 0, 0); periods=(true, true, true))
    for (n, widths) in ((6, (1, 1, 1)), (6, (2, 1, 1)), (6, (3, 1, 1)), (32, (16, 2, 2)))
        g = grid(t, (n, n, n))
        f = field(fill(Float64(t.rank), n, n, n); halowidths=(1, 1, 1))
        reference = field(copy(f.data); halowidths=(1, 1, 1))
        A, B = f.data, reference.data
        ranges = (1:n-2, 1:n-2, 1:n-2)
        boundary_calls = Ref(0)
        for _ in 1:2
            increment3!(backend)(B; ndrange=ranges)
            B[1, :, :] .= -7
            update_halo!(g, reference)
            KAExt.@hide_halo_communication_split g f boundary_width=widths begin
                increment3!(backend)(A; ndrange=ranges)
                A[1, :, :] .= -7
                boundary_calls[] += 1
            end
            @test A == B
            @test !g.excache.pending
        end
        @test boundary_calls[] == 2
        # Default width, and an `ndrange` given as extents.
        increment3!(backend)(B; ndrange=ranges)
        update_halo!(g, reference)
        KAExt.@hide_halo_communication_split g f begin
            increment3!(backend)(A, ndrange=(n - 2, n - 2, n - 2))
        end
        @test A == B
    end
end

@testset "2D split schedule, overlaps > 2*halowidths" begin
    t = topology((0, 0); periods=(true, true))
    n, ol = 12, 4
    g = grid(t, (n, n) .- (ol - 2))
    f = field(fill(Float64(t.rank), n, n); overlaps=(ol, ol))
    reference = field(copy(f.data); overlaps=(ol, ol))
    ranges = (1:n-2, 1:n-2)
    @test KAExt.boundary_width(g, f) == (ol, ol)
    for _ in 1:2
        increment2!(backend)(reference.data; ndrange=ranges)
        update_halo!(g, reference)
        KAExt.@hide_halo_communication_split g f begin
            increment2!(backend)(f.data; ndrange=ranges)
        end
        @test f.data == reference.data
    end
end

@testset "public macro is blocking on the CPU backend" begin
    t = topology((0, 0, 0); periods=(true, true, true))
    n = 32
    g = grid(t, (n, n, n))
    f = field(fill(Float64(t.rank), n, n, n); halowidths=(1, 1, 1))
    reference = field(copy(f.data); halowidths=(1, 1, 1))
    ranges = (1:n-2, 1:n-2, 1:n-2)
    @test HaloGrids.priority_stream(f.data) === nothing
    # Boundary statements run after the full kernel when blocking, but before
    # the inner box when split, so they see whether the center was updated.
    c = n ÷ 2
    for _ in 1:2
        increment3!(backend)(reference.data; ndrange=ranges)
        update_halo!(g, reference)
        center = Ref(NaN)
        @hide_halo_communication g f boundary_width=(2, 2, 2) begin
            increment3!(backend)(f.data; ndrange=ranges)
            center[] = f.data[c, c, c]
        end
        @test center[] == reference.data[c, c, c]
        @test f.data == reference.data
        @test !g.excache.pending
    end
    @test_throws ArgumentError @hide_halo_communication g f boundary_width=(0, 1, 1) begin
        increment3!(backend)(f.data; ndrange=ranges)
    end
    @test_throws "ndrange" @macroexpand @hide_halo_communication g f begin
        increment3!(backend)(f.data)
    end
end

MPI.Finalize()
