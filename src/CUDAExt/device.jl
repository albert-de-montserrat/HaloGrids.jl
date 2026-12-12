# Device selection for `topology` (see `select_devices!` in src/backend.jl).
# Registered on load; binds the rank to GPU `mod(local_rank, ndevices)`, so a
# rank that can see only its own GPU (one GPU per task) always gets device 0.
struct CUDADevices end

function HaloGrids.select_device!(::CUDADevices, local_rank::Integer)
    CUDA.functional() || return nothing
    CUDA.device!(mod(local_rank, length(CUDA.devices())))
    return nothing
end

__init__() = HaloGrids.register_device_backend!(CUDADevices())
