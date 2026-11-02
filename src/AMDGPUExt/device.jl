# Device selection for `topology`, mirroring src/CUDAExt/device.jl. AMDGPU
# device ids are 1-based. Untested on this machine (no AMD GPU available).
struct AMDGPUDevices end

function HaloGrids.select_device!(::AMDGPUDevices, local_rank::Integer)
    AMDGPU.functional() || return nothing
    AMDGPU.device_id!(mod(local_rank, length(AMDGPU.devices())) + 1)
    return nothing
end

__init__() = HaloGrids.register_device_backend!(AMDGPUDevices())
