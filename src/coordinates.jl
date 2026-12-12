export nglobal, nx_g, ny_g, nz_g, iglobal, ix_g, iy_g, iz_g, coord_g, x_g, y_g, z_g

"""
    nglobal(grid::Grid{N}, field::Field{T,N}, dim::Integer) :: Int

Size of the global domain in dimension `dim`, as seen by `field` — i.e.
accounting for `field`'s own halo width in that dimension. This is a
per-field quantity, not a pure `Grid` property: two fields with different
`halowidths` on the same `Grid` see different global sizes, because the
number of cells duplicated across a rank boundary (`2*halowidths[dim]`) is
part of the accounting.

A field's local array may be larger than `grid.nlocal` (a staggered array):
[`check_fields`](@ref) requires `size(field.data, d) - overlaps[d] ==
grid.nlocal[d] - 2*halowidths[d]`, so every field with equal `halowidths`
owns the same number of lines per rank, and the extra lines of a larger array
are shared with its neighbors through its larger `overlaps`.

Derivation: with `n = size(field.data, dim)` and `ol = overlaps[dim]`, each
rank owns `n - ol` lines that are not duplicated with a neighbor, plus, on a
non-periodic domain, the `ol` lines shared across each global edge are genuine
domain lines counted once:

`nglobal[dim] = dims[dim] * (n - ol) + ol * !periods[dim]`

With default overlaps (`ol = 2*halowidths[dim]`, `n = grid.nlocal[dim]`) this is
`dims[dim] * (nlocal[dim] - 2*halowidths[dim]) + 2*halowidths[dim] * !periods[dim]`.
"""
function nglobal(grid::Grid{N}, field::Field{T,N}, dim::Integer) where {T,N}
    1 <= dim <= N || error("dim=$dim out of range for a $N-dimensional grid.")
    ol = field.overlaps[dim]
    dims = grid.topology.dims[dim]
    return dims * (size(field.data, dim) - ol) + ol * !grid.topology.periods[dim]
end

"""
    nx_g(grid, field) = nglobal(grid, field, 1)
    ny_g(grid, field) = nglobal(grid, field, 2)
    nz_g(grid, field) = nglobal(grid, field, 3)

Convenience wrappers around [`nglobal`](@ref) for the first three dimensions,
named to match the old package's `nx_g()`/`ny_g()`/`nz_g()` for migration
ease. `nz_g` requires a 3D grid.
"""
nx_g(grid::Grid, field::Field) = nglobal(grid, field, 1)
ny_g(grid::Grid, field::Field) = nglobal(grid, field, 2)
nz_g(grid::Grid{3}, field::Field{T,3}) where {T} = nglobal(grid, field, 3)
@doc (@doc nx_g) ny_g
@doc (@doc nx_g) nz_g

"""
    iglobal(grid::Grid{N}, field::Field{T,N}, dim::Integer, i::Integer;
            wrap_periodic::Bool=true) :: Int

Global index, in dimension `dim`, corresponding to local index `i` of
`field`'s array on the calling rank. Local index `1` is the first element
of the local array *including* its halo — this matches the old package's
`ix_g`/`iy_g`/`iz_g` convention.

On a periodic dimension, the global index wraps into `1:nglobal` by default;
pass `wrap_periodic=false` to get the raw (possibly `<1` or `>nglobal`)
index instead, e.g. to detect that a cell is a genuine wrap-around halo
rather than a real neighboring cell.

# Examples
```julia
grid = HaloGrids.grid(topology((2,1)), (10, 8))
f = field(zeros(10, 8))
iglobal(grid, f, 1, 1)   # first local index (including halo) -> its global index
```
"""
function iglobal(grid::Grid{N}, field::Field{T,N}, dim::Integer, i::Integer;
                  wrap_periodic::Bool = true) where {T,N}
    1 <= dim <= N || error("dim=$dim out of range for a $N-dimensional grid.")
    ol = field.overlaps[dim]
    coord = grid.topology.coords[dim]
    periodic = grid.topology.periods[dim]
    ig0 = periodic ? -(ol ÷ 2) : 0
    ig = coord * (size(field.data, dim) - ol) + i + ig0
    if periodic && wrap_periodic
        ig = mod1(ig, nglobal(grid, field, dim))
    end
    return ig
end

"""
    ix_g(i, grid, field; wrap_periodic=true) = iglobal(grid, field, 1, i; wrap_periodic)
    iy_g(i, grid, field; wrap_periodic=true) = iglobal(grid, field, 2, i; wrap_periodic)
    iz_g(i, grid, field; wrap_periodic=true) = iglobal(grid, field, 3, i; wrap_periodic)

Convenience wrappers around [`iglobal`](@ref), named to match the old
package's `ix_g`/`iy_g`/`iz_g`. `iz_g` requires a 3D grid.
"""
ix_g(i::Integer, grid::Grid, field::Field; wrap_periodic::Bool = true) =
    iglobal(grid, field, 1, i; wrap_periodic)
iy_g(i::Integer, grid::Grid, field::Field; wrap_periodic::Bool = true) =
    iglobal(grid, field, 2, i; wrap_periodic)
iz_g(i::Integer, grid::Grid{3}, field::Field{T,3}; wrap_periodic::Bool = true) where {T} =
    iglobal(grid, field, 3, i; wrap_periodic)
@doc (@doc ix_g) iy_g
@doc (@doc ix_g) iz_g

"""
    coord_g(grid::Grid{N}, field::Field{T,N}, dim::Integer, i::Integer, dx::Real) :: Float64

Global physical coordinate, in dimension `dim`, of local index `i` of
`field`'s array on the calling rank, with grid spacing `dx`. Honors
`grid.origin[dim]`, `grid.origin_on_vertex`, and `grid.centered[dim]`.

The domain's physical length is `dx*(nglobal-1)` when `origin_on_vertex`
(the `nglobal` points are grid vertices spanning `nglobal-1` cells) or
`dx*nglobal` otherwise (the `nglobal` points are cell centers, each of
width `dx`, so there is an extra half-cell margin at either edge). When
`centered[dim]`, this length is shifted so it is centered on
`grid.origin[dim]`; otherwise `grid.origin[dim]` is the coordinate of
global index `1` (vertex case) or the left edge of the domain (cell-center
case).

Staggered fields (local array larger than `grid.nlocal`) are handled through
[`nglobal`](@ref) and [`iglobal`](@ref), which use the field's own size and
`overlaps`.
"""
function coord_g(grid::Grid{N}, field::Field{T,N}, dim::Integer, i::Integer, dx::Real) where {T,N}
    ig = iglobal(grid, field, dim, i; wrap_periodic = false)
    ng = nglobal(grid, field, dim)
    L = grid.origin_on_vertex ? dx * (ng - 1) : dx * ng
    x0 = grid.origin[dim] - (grid.centered[dim] ? L / 2 : 0.0) + (grid.origin_on_vertex ? 0.0 : dx / 2)
    return x0 + (ig - 1) * dx
end

"""
    x_g(i, dx, grid, field) = coord_g(grid, field, 1, i, dx)
    y_g(i, dx, grid, field) = coord_g(grid, field, 2, i, dx)
    z_g(i, dx, grid, field) = coord_g(grid, field, 3, i, dx)

Convenience wrappers around [`coord_g`](@ref), named and ordered
(`i, dx, ...`) to match the old package's `x_g(ix, dx, A)`/`y_g`/`z_g` for
migration ease. `z_g` requires a 3D grid.
"""
x_g(i::Integer, dx::Real, grid::Grid, field::Field) = coord_g(grid, field, 1, i, dx)
y_g(i::Integer, dx::Real, grid::Grid, field::Field) = coord_g(grid, field, 2, i, dx)
z_g(i::Integer, dx::Real, grid::Grid{3}, field::Field{T,3}) where {T} = coord_g(grid, field, 3, i, dx)
@doc (@doc x_g) y_g
@doc (@doc x_g) z_g
