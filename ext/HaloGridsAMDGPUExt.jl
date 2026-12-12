# Thin glue module, structurally identical to ext/HaloGridsCUDAExt.jl (see
# that file's comment for the shared design rationale, including device
# selection).
# Untested on this machine (no AMD GPU available) — see
# src/AMDGPUExt/shared.jl and REDESIGN_PLAN.md.
module HaloGridsAMDGPUExt
    include(joinpath(@__DIR__, "..", "src", "AMDGPUExt", "shared.jl"))
    include(joinpath(@__DIR__, "..", "src", "AMDGPUExt", "halo_exchange.jl"))
    include(joinpath(@__DIR__, "..", "src", "AMDGPUExt", "device.jl"))
end
