# Topologies, grids, and fields

The package separates process layout, local sizing, and array storage:

| Value | Responsibility | Constructor |
| --- | --- | --- |
| `Topology` | Cartesian communicator, process dimensions, neighbors | `topology((0, 0))` |
| `Grid` | Local array size, coordinate metadata, exchange cache | `grid(t, (34, 34))` |
| `Field` | Existing array and halo widths | `field(A; halowidths=(1, 1))` |

Both the constructor functions and the type names are exported.

## Process topology

![A 3 by 2 Cartesian topology of six ranks, periodic in x, with arrows showing exchange between neighboring local arrays.](../assets/topology.png)

```julia
t = topology((0, 0); periods=(true, false))
```

Topology dimensions count MPI processes. A zero lets MPI choose that dimension;
fixed dimensions must be compatible with the communicator size. Only two and
three dimensions are supported. Every `topology(dims)` call creates a fresh
Cartesian communicator. `t.rank` and `t.coords` are zero-based; use `t.rank` when selecting
a root inside `t.comm`, since rank reordering is enabled by default.

An existing Cartesian communicator, for example one shared with
ImplicitGlobalGrid, can be used directly:

```julia
comm_cart = MPI.Cart_create(MPI.COMM_WORLD, [2, 2]; periodic=[true, false])
t = topology(comm_cart)
```

This `Topology` stores `comm_cart` itself rather than a copy, so exchanges on it
must not overlap with other communication on `comm_cart`.

`t.neighbors[d]` contains the lower and upper neighbors along dimension `d`.
Use `has_neighbor(rank)` to distinguish a real rank from `MPI.PROC_NULL`.
At a nonperiodic domain edge, the missing neighbor does not supply boundary data;
the application must impose its physical boundary conditions.

## Local sizes include halos

```julia
g = grid(t, (34, 34))
A = zeros(g.nlocal)
f = field(A; halowidths=(1, 1))
```

The field wraps `A` without copying it. Access values through `f.data` or `A`.
`Field` is a wrapper, not an `AbstractArray` with its own indexing interface.
Its interior is `A[2:33, 2:33]`. In general, dimension `d` has interior indices
`h+1:size(A,d)-h`, where `h = halowidths(f)[d]`.

Field construction requires a bits element type, positive halo widths, and
`2h <= size(A,d)`. Choose local sizes with enough interior cells for the intended
stencil; constructor validation alone does not establish that a numerical stencil
is meaningful.

All fields in an exchange must have the grid's dimensionality and satisfy
`size(A,d) - overlaps[d] == g.nlocal[d] - 2*halowidths[d]` in every dimension:
a field with default overlaps has size `g.nlocal`, and a staggered array that is
`k` lines longer in dimension `d` has `overlaps[d]` larger by `k` (see
[Staggered fields](./halo-exchange.md#Staggered-fields)).
Fields may have different element types or halo widths. Use distinct backing
arrays: duplicate array objects are rejected, but overlapping views are not
comprehensively checked for aliasing.

## Building a grid from a global domain size

`grid`'s second positional argument means the *local* array size (the
`(34, 34)` above) unless `global_size=true`, in which case it instead means
the *global* domain size, and `grid` derives the per-rank local size for you:

```julia
t = topology((0, 0))
g = grid(t, (256, 256); global_size=true)          # halowidths default to 1
A = zeros(g.nlocal)
f = field(A)                                        # must also use halowidths=1
nx_g(g, f), ny_g(g, f)                              # (256, 256), regardless of nprocs
```

Since `Grid` itself stores no halo-width information (that stays `Field`'s
responsibility, as above), pass `halowidths` explicitly if the field(s) you'll
build on this grid don't use the default of `1` in every dimension:

```julia
g = grid(t, (256, 256); global_size=true, halowidths=(2, 2))
f = field(zeros(g.nlocal); halowidths=(2, 2))       # same halowidths used above
```

A field built with *different* halowidths than what `global_size=true` used
still works, but — per [`nglobal`](../api.md#coordinate-helpers)'s own
per-field accounting — sees a different (still well-defined) global size,
exactly as it would on a manually-sized grid. `grid` raises a clear error,
naming the offending dimension, if the requested global size does not divide
evenly across the topology once the halo width is accounted for.

## Multiple grids

A grid owns its cache, so sequential use of multiple grids needs no global reset.
For independently overlapping exchanges, construct a separate topology for each
grid. Grids built on the same topology share its communicator, and exchange
messages use the same tag; separate caches alone do not isolate those messages.

`origin`, `origin_on_vertex`, and `centered` are coordinate metadata on `Grid`.
They do not generate coordinates or change halo widths. See [the API](../api.md#grid)
for the parity rules used when constructing centered grids.
