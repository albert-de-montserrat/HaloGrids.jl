using HaloGrids
import HaloGrids: boundary_width, priority_stream, implicit_sync!, swap_stream!
import KernelAbstractions as KA

# A launch `ndrange` as a tuple of index ranges.
to_ranges(r::Tuple) = map(x -> x isa Integer ? (1:Int(x)) : UnitRange{Int}(x), r)
to_ranges(r::CartesianIndices) = to_ranges(r.indices)
to_ranges(r::Union{Integer,AbstractUnitRange}) = to_ranges((r,))

function can_overlap(widths, ranges)
    length(widths) == length(ranges) || throw(ArgumentError("boundary_width must match the dimensionality of ndrange"))
    all(w -> w isa Integer && w > 0, widths) || throw(ArgumentError("boundary_width entries must be positive integers"))
    return all(d -> length(ranges[d]) > 2 * widths[d], eachindex(ranges))
end

# The inner box and the outer slabs are a disjoint cover of `ranges`. Slab pair `d`
# (low, high) spans the inner range in the dimensions before `d` and the full range
# in the dimensions after it.
inner_ranges(widths, ranges) = map((w, r) -> first(r)+w:last(r)-w, Tuple(widths), ranges)
function outer_ranges(widths, ranges::NTuple{N,UnitRange{Int}}) where {N}
    inner = inner_ranges(widths, ranges)
    return ntuple(2N) do i
        d = (i + 1) ÷ 2
        r, w = ranges[d], widths[d]
        strip = isodd(i) ? (first(r):first(r)+w-1) : (last(r)-w+1:last(r))
        ntuple(e -> e < d ? inner[e] : e == d ? strip : ranges[e], N)
    end
end

field_data(f::Field) = f.data
field_data(a) = a

is_ndrange(x) = x isa Expr && x.head == :kw && x.args[1] == :ndrange
function ndrange_keyword(call)
    call isa Expr && call.head == :call || return nothing
    for a in call.args
        is_ndrange(a) && return a
        if a isa Expr && a.head == :parameters
            i = findfirst(is_ndrange, a.args)
            i === nothing || return a.args[i]
        end
    end
    return nothing
end

# Internal: split on any backend. Lets the CPU tests cover the partition and the
# split schedule, which the public macro only takes when the fields' backend
# provides a priority stream.
macro hide_halo_communication_split(args...)
    return hide_halo_communication_expr(__module__, args...; split=true)
end

# GPU schedule, on the calling task. The outer slabs, the boundary updates and the
# whole blocking exchange (every dimension, in order) run on a high-priority stream;
# the inner box runs on the task's stream meanwhile. Implicit synchronization of the
# exchanged arrays is off while both streams use them: the inner box and the exchange
# touch disjoint cells. Other kernel arguments keep it, so a boundary update that
# uses one waits for the inner box.
function hide_halo_communication_expr(caller::Module, args...; split::Bool=false)
    block = args[end]
    positional = collect(args[1:end-1])
    kw = findfirst(x -> x isa Expr && x.head == :(=) && x.args[1] == :boundary_width, positional)
    width = kw === nothing ? nothing : popat!(positional, kw).args[2]
    length(positional) >= 2 || error("expected grid, fields, and a block")
    grid, fields = positional[1], positional[2:end]
    statements = filter(x -> !(x isa LineNumberNode), block.args)
    (isempty(statements) || ndrange_keyword(statements[1]) === nothing) &&
        error("first statement must be `kernel!(args...; ndrange=ranges)`")
    boundary_updates = statements[2:end]
    ranges_expr = ndrange_keyword(statements[1]).args[2]
    # the kernel call with another `ndrange`
    function launch(ndrange)
        call = deepcopy(statements[1])
        ndrange_keyword(call).args[2] = ndrange
        return call
    end
    slab = gensym(:slab)
    width_expr = width === nothing ? :($boundary_width($grid, $(fields...))) : width
    widths, ranges, data, backend, stream, previous = gensym.((:widths, :ranges, :data, :backend, :stream, :previous))
    return esc(quote
        $widths = $width_expr
        $ranges = $to_ranges($ranges_expr)
        $data = map($field_data, ($(fields...),))
        $backend = $KA.get_backend(first($data))
        $stream = $priority_stream(first($data))
        if !$can_overlap($widths, $ranges) || !($split || $stream !== nothing)
            $(launch(ranges))
            $(boundary_updates...)
            $KA.synchronize($backend)
            HaloGrids.update_halo!($grid, $(fields...))
        else
            $KA.synchronize($backend)  # the priority stream does not wait for queued work
            $previous = $swap_stream!($stream)
            try
                for $slab in $outer_ranges($widths, $ranges)
                    $(launch(slab))
                end
                $KA.synchronize($backend)
                $swap_stream!($previous)
                $(launch(:($inner_ranges($widths, $ranges))))
                $swap_stream!($stream)
                foreach(a -> $implicit_sync!(a, false), $data)
                $(boundary_updates...)
                HaloGrids.update_halo!($grid, $(fields...))
                $KA.synchronize($backend)
            finally
                foreach(a -> $implicit_sync!(a, true), $data)
                $swap_stream!($previous)
                $KA.synchronize($backend)  # the inner box
            end
        end
    end)
end
