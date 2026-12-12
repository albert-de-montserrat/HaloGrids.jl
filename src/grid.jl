export grid, Grid, nlocal_from_global

"""
    Grid{N}

Sizing information layered onto a [`Topology`](@ref), plus the per-grid
[`ExchangeCache`](@ref) it owns. No halo-width or field information lives
here — that is the responsibility of [`Field`](@ref): halo widths are declared
per field.

There is no module-global "current grid": every `Grid` is an explicit value
returned by [`grid`](@ref) and passed explicitly to every function that needs
it (`update_halo!`, `gather!`, ...). This is what makes multiple, independently
sized, concurrently live grids work by construction.

Fields:
- `topology::Topology{N}`
- `nlocal::NTuple{N,Int}`: the local array size (uniform per rank) of a `Field`
  with default overlaps (`2*halowidths`). A field of any size `n` is accepted if
  `n[d] - overlaps[d] == nlocal[d] - 2*halowidths[d]` in every dimension, so a
  staggered array one line longer in dimension `d` has `overlaps[d]` one larger;
  see [`check_fields`](@ref) and `field(grid, A)`.
- `origin::NTuple{N,Float64}`, `origin_on_vertex::Bool`, `centered::NTuple{N,Bool}`:
  physical-coordinate metadata used by the coordinate helpers.
- `excache::ExchangeCache`: this grid's own communication scratch state.
"""
struct Grid{N}
    topology::Topology{N}
    nlocal::NTuple{N,Int}
    origin::NTuple{N,Float64}
    origin_on_vertex::Bool
    centered::NTuple{N,Bool}
    excache::ExchangeCache
end

Base.ndims(::Grid{N}) where {N} = N

"""
    nlocal_from_global(topology::Topology{N}, nglobal::NTuple{N,Integer},
                        halowidths::NTuple{N,Integer}) :: NTuple{N,Int}

Invert [`nglobal`](@ref)'s formula (`nglobal[d] = dims[d]*(nlocal[d]-2*hw[d]) +
2*hw[d]*!periods[d]`) to find the local array size (halo included) every rank
in `topology` must use so that a `Field` built with `halowidths` sees exactly
`nglobal` as its global domain size, in every dimension. Errors, naming the
offending dimension, if `nglobal[d]` does not divide evenly across
`topology.dims[d]` once `halowidths[d]` is accounted for, or if a dimension that
communicates (`dims[d] > 1` or periodic) would get `nlocal[d] < 3*halowidths[d]`,
too small to exchange. Used by [`grid`](@ref)'s `global_size` keyword.
"""
function nlocal_from_global(topology::Topology{N}, nglobal::NTuple{N,Integer},
                             halowidths::NTuple{N,Integer}) where {N}
    return ntuple(N) do d
        hw = Int(halowidths[d])
        ng = Int(nglobal[d])
        pd = topology.dims[d]
        periodic = topology.periods[d]
        core = periodic ? ng : ng - 2hw
        (core >= 0 && core % pd == 0) || error(
            "grid(...; global_size=true): dimension $d's global size $ng does not divide evenly " *
            "across $pd process(es) with halowidths[$d]=$hw and periods[$d]=$periodic " *
            "($(periodic ? "nglobal[$d]" : "nglobal[$d] - 2*halowidths[$d]")=$core must be a " *
            "non-negative multiple of $pd).")
        nl = core ÷ pd + 2hw
        (pd > 1 || periodic) && nl < 3hw && error(
            "grid(...; global_size=true): dimension $d's global size $ng gives nlocal[$d]=$nl, " *
            "but an exchange with halowidths[$d]=$hw needs nlocal[$d] >= 3*halowidths[$d]=$(3hw).")
        nl
    end
end

"""
    grid(topology::Topology{N}, gridsize::NTuple{N,Integer};
         origin=ntuple(_->0.0,N), origin_on_vertex=false,
         centered=ntuple(_->false,N), threaded_pack=false,
         gpu_aware_mpi=false, global_size=false,
         halowidths=ntuple(_->1,N)) :: Grid{N}

Construct a `Grid` from an explicit `Topology` and, by default, the local
array size every field on this grid will share — `gridsize` means `nlocal`
when `global_size=false` (the default). `centered[d]=true` places the midpoint
of the global domain at `origin[d]`; the origin coincides with a grid point
only when that field's `nglobal` in dimension `d` is odd.

Pass `global_size=true` to give `gridsize` as the *global* domain size
instead: `nlocal` is then derived per dimension via [`nlocal_from_global`](@ref),
inverting [`nglobal`](@ref)'s own formula, using `halowidths` (default `1` in
every dimension, matching [`field`](@ref)'s own default) — errors clearly,
naming the dimension, if `gridsize[d]` does not divide evenly across
`topology.dims[d]` once `halowidths[d]` is accounted for. `halowidths` here
is used *only* for this computation, like the manual
`nl = core ÷ dims[d] + 2*hw[d]` arithmetic in the
[Restart with a different number of ranks](@ref) guide section — `Grid` stores no
halo-width information of its own (that remains [`Field`](@ref)'s
responsibility). Consequently, only a `Field` built with the *same*
`halowidths` used here will actually see `gridsize` as its
[`nglobal`](@ref); a field with different `halowidths` on this same `Grid`
sees a different (still well-defined, just different) global size, as
[`nglobal`](@ref)'s own docstring describes for manually-built grids.

`threaded_pack=true` opts this grid's exchanges into splitting large
pack/unpack copies across `Threads.@spawn` tasks (only when
`Threads.nthreads() > 1` and a given field's halo slab is large enough to be
worth it — see `THREADED_PACK_MIN_LEN` in `halo_exchange.jl`). Off by
default: it trades a real, unavoidable per-call allocation (each spawned task
allocates, regardless of how large the copy is) for wall-clock speed on large
transfers, which is the right trade only when you've asked for it.

`gpu_aware_mpi=true` passes the device buffers of GPU fields (`CuArray`,
`ROCArray`) directly to MPI instead of copying them through host memory. The
MPI library must be built with GPU support: `grid` throws unless
`MPI.has_cuda()` or `MPI.has_rocm()` is `true`. CPU fields
are unaffected. If CUDA-aware transport fails with buffers from CUDA.jl's
stream-ordered memory pool, set `JULIA_CUDA_MEMORY_POOL=none`.
"""
function grid(topology::Topology{N}, gridsize::NTuple{N,Integer};
              origin::NTuple{N,Real} = ntuple(_ -> 0.0, N),
              origin_on_vertex::Bool = false,
              centered::NTuple{N,Bool} = ntuple(_ -> false, N),
              threaded_pack::Bool = false,
              gpu_aware_mpi::Bool = false,
              global_size::Bool = false,
              halowidths::NTuple{N,Integer} = ntuple(_ -> 1, N)) where {N}
    nlocal = global_size ? nlocal_from_global(topology, gridsize, halowidths) : Tuple(Int.(gridsize))
    any(<(1), nlocal) && error("nlocal entries must be >= 1; got nlocal=$nlocal.")
    gpu_aware_mpi && !(MPI.has_cuda() || MPI.has_rocm()) && error(
        "gpu_aware_mpi=true requires an MPI library built with CUDA or ROCm support, " *
        "but MPI.has_cuda() and MPI.has_rocm() are both false for $(MPI.identify_implementation()).")
    return Grid{N}(topology, nlocal, Float64.(origin), origin_on_vertex, centered, ExchangeCache(threaded_pack, gpu_aware_mpi))
end

function Base.show(io::IO, ::MIME"text/plain", g::Grid{N}) where {N}
    print(io, "Grid{$N}(nlocal=$(g.nlocal), dims=$(g.topology.dims), rank=$(g.topology.rank))")
end

"""
    field(grid::Grid{N}, A::AbstractArray{T,N}; halowidths::NTuple{N,Integer} = ntuple(_->1,N)) :: Field

Wrap `A` as a `Field` for exchange on `grid`, inferring its overlaps from its
size: `overlaps[d] = 2*halowidths[d] + size(A,d) - grid.nlocal[d]`. An array of
size `grid.nlocal` gets the default overlaps; a staggered array one line longer
in dimension `d` shares one more line with each neighbor there. Errors if
`size(A,d) < grid.nlocal[d]` or `grid.nlocal[d] < 2*halowidths[d]` in any
dimension. The remaining requirements are
those of `field(A; halowidths, overlaps)`.

```julia
g = grid(topology((0, 0)), (8, 8))
overlaps(field(g, zeros(9, 10)))   # (3, 4)
```
"""
function field(grid::Grid{N}, A::AbstractArray{T,N};
               halowidths::NTuple{N,Integer} = ntuple(_ -> 1, N)) where {T,N}
    for d in 1:N
        size(A, d) >= grid.nlocal[d] || error(
            "size(A,$d)=$(size(A, d)) is smaller than grid.nlocal[$d]=$(grid.nlocal[d]); " *
            "arrays smaller than the grid's local size are not supported.")
        grid.nlocal[d] >= 2 * halowidths[d] || error(
            "grid.nlocal[$d]=$(grid.nlocal[d]) is smaller than 2*halowidths[$d]=$(2 * halowidths[d]); " *
            "a field with this halo width cannot live on this grid.")
    end
    overlaps = 2 .* halowidths .+ (size(A) .- grid.nlocal)
    return field(A; halowidths, overlaps)
end
