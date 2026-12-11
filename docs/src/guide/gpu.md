# GPU arrays and GPU-aware MPI

`CuArray` and `ROCArray` fields work wherever a `Field` wraps an array. Load
CUDA.jl or AMDGPU.jl before exchanging GPU fields so that the matching package
extension is active. The CUDA extension is tested on NVIDIA hardware; the
AMDGPU extension is a structurally identical port that has not been run on ROCm
hardware.

```julia
using CUDA, MPI, HaloGrids

MPI.Init()
t = topology((0, 0, 0); periods=(true, true, true))
g = grid(t, (130, 130, 130))
T = field(CUDA.zeros(Float64, 130, 130, 130))
update_halo!(g, T)
```

## Device selection

With CUDA.jl or AMDGPU.jl loaded, the first [`topology`](@ref) call over more
than one rank binds each rank to a GPU. A rank's device is its node-local rank
among the ranks of the topology's parent communicator, modulo the number of GPUs
the rank can see:

- all GPUs of the node visible (SLURM `--gpus-per-node`): ranks on a node use
  distinct GPUs while there are enough of them;
- one GPU visible per rank (SLURM `--gpus-per-task=1`): every rank uses its own
  GPU, device 0;
- more ranks on a node than visible GPUs: ranks share GPUs round-robin.

Later `topology` calls keep the device, even on another communicator, so arrays
already allocated stay on the current device. Call `topology` before allocating
device arrays. A single-rank run keeps the current device. To choose devices
yourself, call `CUDA.device!` (or `AMDGPU.device_id!`) and pass
`select_device=false` to every `topology` call:

```julia
CUDA.device!(my_device)
t = topology((0, 0, 0); select_device=false)
```

The device is set for the calling task, as `CUDA.device!` does. Nothing is
selected when the GPU package is loaded but not functional.

## Transport: host-staged or GPU-aware

Halo strips are always packed and unpacked by device kernels. Where those
kernels write and read, and what MPI sends and receives, depends on the grid:

| `grid(...; gpu_aware_mpi=...)` | MPI sends and receives | Requirements |
|---|---|---|
| `false` (default), CUDA | page-locked host buffers that the pack and unpack kernels access directly through their device mapping; no separate copy | any MPI library |
| `false` (default), AMDGPU | host buffers; packed strips are copied device → host before sending and host → device after receiving | any MPI library |
| `true` | device buffers | an MPI library built with CUDA or ROCm support |

```julia
g = grid(t, (130, 130, 130); gpu_aware_mpi=true)
```

With `gpu_aware_mpi=true`:

- `grid` throws unless `MPI.has_cuda()` or `MPI.has_rocm()` is `true`, so a
  misconfigured MPI fails at grid construction instead of crashing inside an
  exchange.
- Before MPI accesses the device buffers of a dimension, the exchange
  synchronizes the task's GPU stream, so the pack kernels and the previous
  dimension's unpack kernels have finished. CUDA's staged transport does the
  same for its page-locked buffers.
- CPU fields on the same grid are unaffected.
- `update_halo!`, `halo_exchange_start!`/`halo_exchange_finish!`,
  `region=:faces`, and `@hide_halo_communication` all use the same transport.

The setting belongs to the grid, so one program can mix grids with both
transports.

## Configuring MPI.jl

MPI.jl's default binary (`MPICH_jll`) is not GPU-aware. Point MPI.jl at a
GPU-aware system MPI once per environment:

```julia
using MPIPreferences
MPIPreferences.use_system_binary()  # or pass library_names=..., mpiexec=... explicitly
```

Then check what MPI.jl reports:

```julia
using MPI
MPI.Init()
MPI.identify_implementation(), MPI.has_cuda()
```

How `MPI.has_cuda()` becomes `true` depends on the implementation:

- **Open MPI** built with CUDA support (for example Open MPI 5 configured with
  `--with-cuda --with-ucx` against a CUDA-enabled UCX): detected automatically.
- **Cray MPICH** (for example on HPE Cray systems): MPI.jl cannot query it.
  Enable GPU support in MPICH and tell MPI.jl about it:

  ```sh
  export MPICH_GPU_SUPPORT_ENABLED=1
  export JULIA_MPI_HAS_CUDA=true
  ```

If GPU-aware transfers fail or hang with arrays allocated from CUDA.jl's
stream-ordered memory pool, disable the pool with
`JULIA_CUDA_MEMORY_POOL=none`.

## Verifying a setup

`benchmarks/gpu/check_cuda_aware_mpi.jl` sends a `CuArray` around a ring of
ranks and checks the received values. It exits with an error if
`MPI.has_cuda()` is `false` or the data arrives wrong:

```sh
mpiexec -n 2 julia --project=benchmarks/gpu benchmarks/gpu/check_cuda_aware_mpi.jl
```

Run it across two nodes as well to exercise the inter-node path.

The GPU test files (`test/test_cuda.jl`, `test/test_face_exchange_cuda.jl`,
`test/test_allocations_cuda.jl`) add `gpu_aware_mpi=true` cases whenever
`MPI.has_cuda()` is `true`. With the default `MPICH_jll` they print a skip
message for those cases. See [Contributing](../contributing.md) for running
them against a GPU-aware MPI.

## Tested configurations

The CUDA-aware path is tested with Open MPI 5.0.9 and UCX 1.19 on a single
NVIDIA GPU shared by up to four ranks, where transfers use CUDA IPC within the
device. Multi-node GPU-aware transport (for example Cray MPICH with GPUDirect
RDMA) has not been benchmarked yet; `benchmarks/gpu/slurm_cudaaware.sh` runs the
comparison against ImplicitGlobalGrid.jl on a SLURM cluster. The ROCm-aware
path is untested.
