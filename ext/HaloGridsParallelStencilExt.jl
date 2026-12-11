module HaloGridsParallelStencilExt

using HaloGrids
using ParallelStencil

# The macro cannot see how the kernel maps its launch index `ix` to an array index
# `ix + s`. The sent strip occupies array indices up to `overlaps` from each edge, so
# outer slabs of width `overlaps` keep the inner launch off every sent cell for any
# `s` in `0:halowidths`; `overlaps - halowidths` would be safe only for `s == halowidths`.
function boundary_width(grid, args...)
    fields = map(a -> HaloGrids.as_field(grid, a), args)
    return ntuple(d -> maximum(HaloGrids.overlaps(f)[d] for f in fields), ndims(first(fields)))
end

function can_overlap(widths, ranges)
    length(widths) == length(ranges) || throw(ArgumentError("boundary_width must match the dimensionality of ranges"))
    all(w -> w isa Integer && w > 0, widths) || throw(ArgumentError("boundary_width entries must be positive integers"))
    all(r -> first(r) == 1, ranges) || throw(ArgumentError("ranges must start at 1"))
    return all(d -> length(ranges[d]) > 2 * widths[d], eachindex(ranges))
end

# CPU kernel launches are synchronous, so the split only adds thin-slab launches
# (measured 10-50% slower than blocking for the CPU diffusion benchmark).
# ParallelStencil's own CPU `@hide_communication` likewise runs its block as is.
split_backend(caller::Module) =
    !ParallelStencil.ParallelKernel.iscpu(ParallelStencil.get_package(caller))

# Internal: always split, whatever the backend. Lets the Threads-backend tests
# cover the host split schedule (`split_on_host` below).
macro hide_halo_communication_split(args...)
    return hide_halo_communication_expr(__module__, args...; split=true)
end

# GPU schedule. The outer slabs run on ParallelStencil's high-priority streams
# and the inner box on its low-priority ones, so the boundary updates and the
# whole blocking exchange (every dimension, in order) run on high-priority
# stream 1 while the inner box computes. Leading sync: the extra streams do not
# wait for work already queued on the task's stream.
function split_on_streams(kernel, outer, inner, boundary_updates, grid, fields)
    k, previous = gensym.((:k, :previous))
    return quote
        ParallelStencil.@synchronize
        for $k in eachindex($outer)
            ParallelStencil.@parallel_async $outer[$k] stream=ParallelStencil.ParallelKernel.@get_priority_stream($k) $kernel
        end
        for $k in eachindex($outer)
            ParallelStencil.ParallelKernel.@synchronize(ParallelStencil.ParallelKernel.@get_priority_stream($k))
        end
        for $k in eachindex($inner)
            ParallelStencil.@parallel_async $inner[$k] stream=ParallelStencil.ParallelKernel.@get_stream($k) $kernel
        end
        $previous = HaloGrids.swap_stream!(ParallelStencil.ParallelKernel.@get_priority_stream(1))
        try
            $(boundary_updates...)
            HaloGrids.update_halo!($grid, $(fields...))
            ParallelStencil.ParallelKernel.@synchronize(ParallelStencil.ParallelKernel.@get_priority_stream(1))
        finally
            HaloGrids.swap_stream!($previous)
            for $k in eachindex($inner)
                ParallelStencil.ParallelKernel.@synchronize(ParallelStencil.ParallelKernel.@get_stream($k))
            end
        end
    end
end

# Host schedule (forced split on a CPU backend, for tests): launches are
# synchronous, so only the final dimension's exchange is pending during the
# inner launch.
function split_on_host(kernel, outer, inner, boundary_updates, grid, fields)
    range, handle = gensym.((:range, :handle))
    return quote
        for $range in $outer
            ParallelStencil.@parallel $range $kernel
        end
        $(boundary_updates...)
        ParallelStencil.@synchronize
        $handle = HaloGrids.halo_exchange_start!($grid, $(fields...))
        try
            for $range in $inner
                ParallelStencil.@parallel $range $kernel
            end
        finally
            HaloGrids.halo_exchange_finish!($handle)
        end
    end
end

function hide_halo_communication_expr(caller::Module, args...; split::Bool=split_backend(caller))
    block = args[end]
    positional = collect(args[1:end-1])
    kw = findfirst(x -> x isa Expr && x.head == :(=) && x.args[1] == :boundary_width, positional)
    width = kw === nothing ? nothing : popat!(positional, kw).args[2]
    length(positional) >= 2 || error("expected grid, fields, and a block")
    grid, fields = positional[1], positional[2:end]
    statements = filter(x -> !(x isa LineNumberNode), block.args)
    launch, boundary_updates = statements[1], statements[2:end]
    launch isa Expr && launch.head == :macrocall && launch.args[1] == Symbol("@parallel") && length(launch.args) == 4 || error("first statement must be `@parallel ranges kernel!(...)`")
    ranges, kernel = launch.args[3:4]
    width_expr = width === nothing ? :($(GlobalRef(@__MODULE__, :boundary_width))($grid, $(fields...))) : width
    outer, inner = gensym.((:outer, :inner))
    widths, launch_ranges = gensym.((:widths, :ranges))
    partition_ranges = gensym(:partition_ranges)
    schedule = split_backend(caller) ? split_on_streams : split_on_host
    return esc(quote
        $widths = $width_expr
        $launch_ranges = $ranges
        if !$(GlobalRef(@__MODULE__, :can_overlap))($widths, $launch_ranges) || !$split
            ParallelStencil.@parallel $launch_ranges $kernel
            $(boundary_updates...)
            ParallelStencil.@synchronize
            HaloGrids.update_halo!($grid, $(fields...))
        else
            $partition_ranges = ParallelStencil.ParallelKernel.promote_ranges($launch_ranges)
            $outer = ParallelStencil.ParallelKernel.get_ranges_outer($widths, $partition_ranges)
            $inner = ParallelStencil.ParallelKernel.get_ranges_inner($widths, $partition_ranges)
            $(schedule(kernel, outer, inner, boundary_updates, grid, fields))
        end
    end)
end

end
