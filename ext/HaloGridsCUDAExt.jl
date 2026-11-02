# Thin glue module, mirroring ImplicitGlobalGrid.jl's ext/*_CUDAExt.jl: the real
# code lives in src/CUDAExt/ so it reads like ordinary package source, not
# extension boilerplate.
#
# device.jl registers the GPU binding `topology` applies (node-local rank modulo
# visible GPUs). The extension does not pick devices anywhere else.
module HaloGridsCUDAExt
    include(joinpath(@__DIR__, "..", "src", "CUDAExt", "shared.jl"))
    include(joinpath(@__DIR__, "..", "src", "CUDAExt", "halo_exchange.jl"))
    include(joinpath(@__DIR__, "..", "src", "CUDAExt", "device.jl"))
end
