import HaloGrids
import HaloGrids: Grid, ExchangeHandle, _halo_exchange_start!, halo_exchange_finish!
using CellArrays: CellArrays, CellArray, ArrayCell, celllength

# --- B=0 (default, GPU-optimal): one combined Field, batched into a single
# MPI message per neighbor per dimension. ---
#
# CellArrays.jl stores every cell's component `j` contiguously for B=0 (`A.data`
# is `(prod(dims), ncomp, 1)`), so `reshape(A.data, (dims..., ncomp))` is a
# genuine zero-copy view with the component axis trailing every grid
# dimension. HaloGrids' `sendrange`/`recvrange`/`halo_length`
# (src/halo_exchange.jl) loop over a *field's own* `ndims` and only touch
# dimensions named in `dims`, so a trailing, never-named dimension is always
# full range and never packed; `check_field_shapes` (src/validation.jl) allows
# a field with more dimensions than the grid.
#
# This routes the whole CellArray through `_halo_exchange_start!` as ONE field
# instead of `celllength(A)` separate ones, which is faster for small domains
# with many components.
#
# `halowidths` needs one entry per dimension of the *field* passed to
# `field()`, i.e. one more than the grid's `N`. The trailing entry (for the
# component axis) is never used by the exchange, but `field()` validates every
# dimension, so an inert placeholder (`halowidths=1, overlaps=2`) is supplied.
# That placeholder needs a component axis of length >= 2, so a one-component
# CellArray takes the per-component path instead (see `_cellarray_start!`).
function cellarray_field_batched(A::CellArray{T,N,0}, halowidths::NTuple{N,Int}, overlaps::NTuple{N,Int} = 2 .* halowidths) where {T<:ArrayCell,N}
    ncomp = celllength(A)
    flat = reshape(A.data, (A.dims..., ncomp))
    return HaloGrids.field(flat; halowidths=(halowidths..., 1), overlaps=(overlaps..., 2))
end

# --- B=1 (AoS), and B=0 with one component: per-component decomposition. ---
#
# For B=1, the component axis is the *fastest-varying* (leading) dimension in
# `A.data`, not trailing (CellArrays.jl's own `plain_flat` reflects this: it
# puts `celllength` first for B=1). Getting "grid dims first, component axis
# last" would need an actual data permutation, not a free reshape, defeating
# the zero-copy point of batching — and HaloGrids threads a single `dim`
# index through both `topology.neighbors[dim]` (grid-sized) and a field's own
# `sendrange`/`recvrange` (field-sized), so the exchanged dimensions must
# occupy the field's *leading* `N` slots to line up with the grid's own
# dimension numbering; a leading component axis rules that out. B=1 therefore
# uses `celllength(A)` separate `Field`s, which still reuses `CellArrays.field(A,(j,))`'s zero-copy strided
# view, so no new pack/unpack code is needed, just without the single-message
# win B=0 gets.
function cellarray_fields_percomponent(A::CellArray{T,N}, halowidths::NTuple{N,Int}, overlaps::NTuple{N,Int} = 2 .* halowidths) where {T<:ArrayCell,N}
    return ntuple(j -> HaloGrids.field(CellArrays.field(A, (j,)); halowidths=halowidths, overlaps=overlaps), celllength(A))
end

function cellarray_fields_percomponent(A::CellArray{T,N}, ::NTuple{N,Int}, ::NTuple{N,Int} = ntuple(_ -> 2, N)) where {T<:Number,N}
    error(
        "HaloGrids' CellArrays extension only supports multi-component cell types " *
        "(SArray/FieldArray); got a CellArray{$T,...} with a scalar (Number) cell type, " *
        "which has no zero-copy per-component view to decompose. Wrap the underlying " *
        "array with `field(A; halowidths)` and use plain `update_halo!` instead.")
end

# Single dispatch point shared by update_halo!/halo_exchange_start! below,
# picking the batched (B=0 with >= 2 components) or per-component (one
# component, any other B, and the T<:Number rejection) path.
function _cellarray_start!(grid::Grid{N}, A::CellArray{T,N,0}, hw::NTuple{N,Int}, ol::NTuple{N,Int}, dims::Tuple, region::Symbol) where {T<:ArrayCell,N}
    celllength(A) == 1 && return _halo_exchange_start!(grid, cellarray_fields_percomponent(A, hw, ol), dims, region)
    return _halo_exchange_start!(grid, (cellarray_field_batched(A, hw, ol),), dims, region)
end
_cellarray_start!(grid::Grid{N}, A::CellArray{T,N,B}, hw::NTuple{N,Int}, ol::NTuple{N,Int}, dims::Tuple, region::Symbol) where {T<:ArrayCell,N,B} =
    _halo_exchange_start!(grid, cellarray_fields_percomponent(A, hw, ol), dims, region)
_cellarray_start!(grid::Grid{N}, A::CellArray{T,N}, hw::NTuple{N,Int}, ol::NTuple{N,Int}, dims::Tuple, region::Symbol) where {T<:Number,N} =
    _halo_exchange_start!(grid, cellarray_fields_percomponent(A, hw, ol), dims, region)  # always errors

"""
    update_halo!(grid::Grid, A::CellArray; halowidths=ntuple(_->1,N), dims=ntuple(identity,N), region=:full)

Update the halo of every cell component of `A` on `grid`, in one exchange.
`A`'s cell type must be multi-component (`SArray`/`FieldArray`, i.e.
`CellArrays.ArrayCell`) — a scalar (`Number`) cell type is rejected with a
clear error, since CellArrays.jl provides no zero-copy view to exchange for
that case. `halowidths` applies uniformly to every component; there is no
per-component override (unlike a plain multi-`Field` call, which does allow
per-field widths).

For the default blocklength `B=0` (GPU-optimal), every cell component is
batched into a *single* Field and exchanged as one MPI message per neighbor
per dimension — see `src/CellArraysExt/halo_exchange.jl` for why this is
possible with no new pack/unpack code. A one-component `B=0` cell type is
exchanged as a single per-component `Field`. For `B=1` (AoS), each component
is exchanged as a separate `Field` instead (still zero-copy, just without the single-message
win) — `CellArrays.jl` provides no zero-copy view for any other blocklength,
so nothing else is supported.

A `CellArray` cannot currently be mixed inline with plain `Field`/`Array`
arguments in one call (unlike HaloGrids' `Union{Field,AbstractArray}...`
convenience form) — call this and any other fields' `update_halo!` calls
separately.

`region=:faces` exchanges only faces in the grid dimensions, retaining all
batched components and leaving halo edges/corners unchanged.
"""
function HaloGrids.update_halo!(grid::Grid{N}, A::CellArray{T,N};
        halowidths::NTuple{N,Integer} = ntuple(_ -> 1, N),
        overlaps::NTuple{N,Integer} = 2 .* halowidths,
        dims::Tuple = ntuple(identity, N), region::Symbol = :full) where {T,N}
    handle = _cellarray_start!(grid, A, Int.(halowidths), Int.(overlaps), dims, region)
    halo_exchange_finish!(handle)
    return nothing
end

"""
    halo_exchange_start!(grid::Grid, A::CellArray; halowidths=ntuple(_->1,N), dims=ntuple(identity,N), region=:full) :: ExchangeHandle

Two-phase counterpart to [`update_halo!`](@ref) for a `CellArray`: starts the
exchange and returns a handle for [`halo_exchange_finish!`](@ref) to
complete. See `update_halo!`'s docstring for the `CellArray`-specific
restrictions and the `B=0`-batched/`B=1`-per-component split.
"""
function HaloGrids.halo_exchange_start!(grid::Grid{N}, A::CellArray{T,N};
        halowidths::NTuple{N,Integer} = ntuple(_ -> 1, N),
        overlaps::NTuple{N,Integer} = 2 .* halowidths,
        dims::Tuple = ntuple(identity, N), region::Symbol = :full) where {T,N}
    return _cellarray_start!(grid, A, Int.(halowidths), Int.(overlaps), dims, region)
end
