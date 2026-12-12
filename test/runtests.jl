# Runs every test_*.jl file in its own `mpiexec -n N` subprocess, over the rank
# counts `plan` picks from the file name. Files that need a package in `EXTRA_DEPS`
# are skipped when the active environment lacks it, as it does under a plain
# `julia --project=. test/runtests.jl`; `Pkg.test()` has them all.
# `--weakdeps-only` runs just those files and fails, instead of skipping, when a
# non-GPU package is missing, so the CI job cannot pass without running them.
# No `import Pkg`: the Pkg.test sandbox does not have it.
import MPI

# File-name part => packages outside the root `[deps]` that such a file loads.
const EXTRA_DEPS = [
    "amdgpu" => ["AMDGPU"],
    "aqua" => ["Aqua"],
    "cellarrays" => ["CellArrays", "StaticArrays"],
    "cuda" => ["CUDA"],
    "hdf5" => ["HDF5"],
    "kernelabstractions" => ["KernelAbstractions"],
    "parallelstencil" => ["ParallelStencil"],
    "pvtk" => ["WriteVTK", "ReadVTK"],
]
extra_deps(f) = reduce(vcat, [pkgs for (part, pkgs) in EXTRA_DEPS if occursin(part, f)]; init=String[])

# (rank counts, extra julia flags); rank count 0 means no mpiexec.
function plan(f)
    f in ("test_aqua.jl", "test_field.jl") && return [0], ``
    occursin("threaded", f) && return [1, 2], `-t 4`
    occursin(r"cuda|amdgpu", f) && return [1, 2], ``    # ranks share GPUs past the node's count
    return [1, 2, 4, 8], ``
end

function runfile(f, n, flags)
    # julia_cmd keeps Pkg.test's --check-bounds and coverage flags.
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no $flags $(joinpath(@__DIR__, f))`
    n == 0 && return success(pipeline(cmd; stdout, stderr))
    return MPI.mpiexec(exe -> success(pipeline(`$exe -n $n $cmd`; stdout, stderr)))
end

function main()
    weakdeps_only = "--weakdeps-only" in ARGS
    failed = String[]
    for f in sort(filter(f -> startswith(f, "test_") && endswith(f, ".jl"), readdir(@__DIR__)))
        deps = extra_deps(f)
        weakdeps_only && isempty(deps) && continue
        missing_deps = filter(d -> Base.find_package(d) === nothing, deps)
        if !isempty(missing_deps)
            println("\n-- $f (skipped: needs $(join(missing_deps, ", ")), run via Pkg.test()) --")
            weakdeps_only && isdisjoint(missing_deps, ("AMDGPU", "CUDA")) && push!(failed, "$f (missing packages)")
            continue
        end
        nprocs, flags = plan(f)
        for n in nprocs
            label = strip("$f $(n == 0 ? "(no MPI)" : "-n $n") $(join(flags.exec, ' '))")
            println("\n-- $label --")
            runfile(f, n, flags) || push!(failed, label)
        end
    end
    isempty(failed) || printstyled("\nFailed runs:\n  ", join(failed, "\n  "), "\n"; color=:red)
    return length(failed)
end

exit(main())
