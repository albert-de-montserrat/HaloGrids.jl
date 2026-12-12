# Thin glue module: the real code lives in src/KernelAbstractionsExt/.
#
# It implements `@hide_halo_communication` for a KernelAbstractions kernel launch.
# The extension does not create streams or touch backend array state itself: it
# goes through the `priority_stream`, `swap_stream!` and `implicit_sync!` seams of
# backend.jl, which the GPU extensions implement. It does not start tasks.
module HaloGridsKernelAbstractionsExt
    include(joinpath(@__DIR__, "..", "src", "KernelAbstractionsExt", "hide_communication.jl"))
end
