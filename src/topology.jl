export topology, subtopology, has_neighbor, Topology

"""
    Topology{N}

An explicit, independently-constructed Cartesian MPI process topology. No global
mutable state: every `Topology` (and every `Grid` built on top of it) is a plain
value threaded explicitly through calls, which is what makes multiple concurrent
grids of different sizes work by construction rather than by careful discipline.

Fields:
- `comm::MPI.Comm`: the Cartesian communicator (a fresh communicator derived from
  the input `comm`, never shared with another `Topology`, even one built from the
  same parent communicator).
- `dims::NTuple{N,Int}`: number of ranks along each dimension.
- `periods::NTuple{N,Bool}`: periodicity of each dimension.
- `rank::Int`: this process's rank within `comm`.
- `coords::NTuple{N,Int}`: this process's 0-based Cartesian coordinates.
- `neighbors::NTuple{N,NTuple{2,Int}}`: `neighbors[d] = (lo, hi)`, the ranks of
  the lower- and upper-side neighbor in dimension `d`, or `MPI.PROC_NULL` if there
  is none (non-periodic domain boundary).
"""
struct Topology{N}
    comm::MPI.Comm
    dims::NTuple{N,Int}
    periods::NTuple{N,Bool}
    rank::Int
    coords::NTuple{N,Int}
    neighbors::NTuple{N,NTuple{2,Int}}
end

Base.ndims(::Topology{N}) where {N} = N

"""
    topology(dims::NTuple{N,Integer}; comm=MPI.COMM_WORLD, periods=ntuple(_->false,N),
             disp=1, reorder=true, select_device=true) :: Topology{N}

Build a Cartesian MPI process `Topology`. `dims` gives the desired number of
processes along each dimension; an entry of `0` lets MPI choose (via
`MPI.Dims_create`) a balanced size for that dimension. Only 2D and 3D topologies
are supported.

Each call creates its own new communicator (via `MPI.Cart_create`), even when
given the same parent `comm` as another call — this is the actual mechanism
that lets multiple `Topology`/`Grid` instances coexist without cross-talk.

With CUDA.jl or AMDGPU.jl loaded and `comm` spanning more than one rank, the
first such call in a process binds the calling task to GPU
`mod(local_rank, ngpus)`, where `local_rank` is the rank's position among the
ranks of `comm` on its node and `ngpus` the number of GPUs it can see. Later
calls keep that device. Call `topology` before allocating device arrays, or
pass `select_device=false` to keep a device chosen by the caller. Nothing is
selected on a single rank or when the GPU package is not functional.
"""
function topology(dims::NTuple{N,Integer};
                   comm::MPI.Comm = MPI.COMM_WORLD,
                   periods::NTuple{N,Bool} = ntuple(_ -> false, N),
                   disp::Integer = 1,
                   reorder::Bool = true,
                   select_device::Bool = true) where {N}
    N in (2, 3) || error("HaloGrids supports only 2D and 3D topologies; got N=$N from dims=$dims.")
    any(<(0), dims) && error("topology dims cannot be negative; got dims=$dims.")
    MPI.Initialized() || MPI.Init()
    select_device && select_devices!(comm)

    nprocs = MPI.Comm_size(comm)
    newdims = Tuple(MPI.Dims_create(nprocs, collect(Int, dims)))
    comm_cart = MPI.Cart_create(comm, collect(Int, newdims); periodic=collect(periods), reorder=reorder)
    rank = MPI.Comm_rank(comm_cart)
    coords = Tuple(Int.(MPI.Cart_coords(comm_cart)))
    neighbors = ntuple(d -> Int.(MPI.Cart_shift(comm_cart, d - 1, disp)), N)

    return Topology{N}(comm_cart, newdims, periods, rank, coords, neighbors)
end

"""
    subtopology(t::Topology{N}, keep::NTuple{N,Bool}; disp=1) :: Topology{M}

Topology of the sub-grids of `t` obtained by keeping only the dimensions with
`keep[d] == true` (`M = count(keep)`, which must be 2 or 3). Ranks that differ
only in the dropped coordinates are in different sub-topologies, each with its
own communicator, so `t` can be used to exchange lower-dimensional arrays (e.g. a
2D surface on a 3D decomposition) without touching the dropped dimensions.

Collective over `t.comm`.
"""
function subtopology(t::Topology{N}, keep::NTuple{N,Bool}; disp::Integer = 1) where {N}
    M = count(keep)
    M in (2, 3) || error("subtopology must keep 2 or 3 dimensions; got keep=$keep.")
    comm_sub = MPI.Cart_sub(t.comm, collect(keep))
    kept = findall(keep)
    rank = MPI.Comm_rank(comm_sub)
    neighbors = ntuple(d -> Int.(MPI.Cart_shift(comm_sub, d - 1, disp)), M)
    return Topology{M}(
        comm_sub, ntuple(i -> t.dims[kept[i]], M), ntuple(i -> t.periods[kept[i]], M),
        rank, ntuple(i -> t.coords[kept[i]], M), neighbors,
    )
end

"""
    has_neighbor(rank::Integer) -> Bool

Whether `rank` (as returned in a `Topology`'s `neighbors`) denotes a real
neighbor, i.e. is not `MPI.PROC_NULL`.
"""
has_neighbor(rank::Integer) = rank != MPI.PROC_NULL

function Base.show(io::IO, ::MIME"text/plain", t::Topology{N}) where {N}
    print(io, "Topology{$N}(dims=$(t.dims), periods=$(t.periods), rank=$(t.rank), coords=$(t.coords))")
end
