# Coordinated CUDA requests, device drift and NCCL readiness across ranks.
#
# Every rank takes part in the collective CUDA device assignment, including ranks that
# pass `cuda_devices=missing`, so mismatched requests or backends never leave peers
# blocked in MPI collectives. After each rejected attempt this file checks that every
# rank throws the same error, that no rank still reports `NCCLBackend` as initialized,
# and that caller-owned MPI remains usable. It initializes MPI itself and does not
# include `distributed_setup.jl`, because that file initializes the backend.
#
# `runtests.jl` runs files named `*_nccl_distributedtest.jl` in the NCCL pass only.
# The cases below need at least two ranks, each with its own visible CUDA device.

using Test
using Flux: DistributedUtils, MPIBackend, NCCLBackend
# MLDataDevices reports a CUDA device as functional only when cuDNN is loaded as well.
import MPI, NCCL, CUDA, cuDNN

get(ENV, "FLUX_TEST_DISTRIBUTED_BACKEND", nothing) == "nccl" ||
    error("this file runs only in the NCCL pass (`FLUX_TEST_DISTRIBUTED_BACKEND=nccl`)")

const DU = DistributedUtils
MPI.Init()
const comm = MPI.COMM_WORLD
const rank, world = MPI.Comm_rank(comm), MPI.Comm_size(comm)
const lastrank = world - 1

# `""` on success, otherwise the error message.
function errmsg(f)
    try
        f()
        return ""
    catch err
        err isa ErrorException || rethrow()
        return err.msg
    end
end
attempt(backend; kwargs...) = errmsg(() -> DU.initialize(backend; kwargs...))

# The values of `x` on all ranks, in rank order, on every rank.
gathered(x) = MPI.bcast(MPI.gather(x, comm; root=0), comm; root=0)
same_on_all_ranks(x) = allequal(gathered(x))

# Readiness is gathered before any getter call. If the ranks disagreed, ranks reporting
# `false` would throw at the public guard while the others entered the construction
# collectives and blocked.
nccl_readiness() = gathered(DU.initialized(NCCLBackend))

function caller_mpi_usable()
    return MPI.Initialized() && !MPI.Finalized() && MPI.Allreduce(1, +, comm) == world
end

if world < 2
    # `runtests.jl` reduces the NCCL pass to the visible devices; one rank cannot make a
    # request that differs from its peers.
    @testset "different CUDA requests need two ranks" begin
        @test_skip world >= 2
    end
else
    @testset "different CUDA requests are rejected on all ranks" begin
        cases = (
            ("one rank missing", NCCLBackend, rank == lastrank ? missing : nothing,
                "`missing` on ranks [$lastrank]"),
            ("root missing", NCCLBackend, rank == 0 ? missing : nothing,
                "`missing` on ranks [0]"),
            ("missing everywhere", NCCLBackend, missing, "`cuda_devices=missing` disables"),
            ("root explicit, others automatic", NCCLBackend,
                rank == 0 ? collect(1:world) : nothing, "an explicit list on ranks [0]"),
            ("MPIBackend, one rank missing", MPIBackend, rank == lastrank ? missing : nothing,
                "`missing` on ranks [$lastrank]"),
            ("different backends", rank == lastrank ? MPIBackend : NCCLBackend, nothing,
                "ranks disagree on the distributed backend"))
        @testset "$label" for (label, backend, devices, pattern) in cases
            # Each rejection follows a successful initialization on every rank, so stale
            # readiness from that success would be detected below.
            @test attempt(NCCLBackend) == ""
            @test all(nccl_readiness())
            msg = attempt(backend; cuda_devices=devices)
            @test occursin("rejected on all $world ranks before NCCL construction", msg)
            @test occursin(pattern, msg)
            @test same_on_all_ranks(msg)
            report = DU.CUDA_ASSIGNMENT_ATTEMPT[]
            @test report.shared_freed && !report.verdict.ok
            @test DU.CUDA_ASSIGNMENT[] === nothing
            ready = nccl_readiness()
            @test !any(ready)
            # Every rank sees the same gathered flags, so all of them take this branch
            # together.
            if !any(ready)
                @test_throws "is not initialized" DU.get_distributed_backend(NCCLBackend)
            end
            @test caller_mpi_usable()
        end
    end

    @testset "a device change after initialize is rejected on all ranks" begin
        @test attempt(NCCLBackend) == ""
        assigned = DU.CUDA_ASSIGNMENT[]
        devices = collect(CUDA.devices())
        other = findfirst(d -> string(CUDA.uuid(d)) != assigned.uuid, devices)
        # With one visible device per rank the last rank has no other device to switch to.
        if gathered(other !== nothing)[lastrank + 1]
            rank == lastrank && CUDA.device!(devices[other])
            msg = errmsg(() -> DU.get_distributed_backend(NCCLBackend))
            @test occursin("NCCL backend construction rejected on all $world ranks " *
                           "before NCCL ID creation", msg)
            @test occursin("rank $lastrank: the current CUDA device", msg)
            @test same_on_all_ranks(msg)
            @test !DU.CUDA_CONSTRUCTION_CHECK[].verdict.ok
            @test DU.CUDA_ASSIGNMENT[] === nothing
            @test !any(nccl_readiness())
            @test caller_mpi_usable()
        else
            @test_skip "the last rank sees only its assigned CUDA device"
        end
    end

    @testset "uniform requests still succeed after rejections" begin
        # The CPU path of MPIBackend: no rank selects a CUDA device.
        @test attempt(MPIBackend; cuda_devices=missing) == ""
        @test DU.CUDA_ASSIGNMENT_ATTEMPT[].verdict == (; ok=true, cuda=false, reason="")
        @test DU.CUDA_ASSIGNMENT[] === nothing
        # `initialize` makes the assigned device current again, also after a device change.
        @test attempt(NCCLBackend) == ""
        @test DU.initialized(NCCLBackend) && DU.CUDA_ASSIGNMENT[].rank == rank
        @test string(CUDA.uuid(CUDA.device())) == DU.CUDA_ASSIGNMENT[].uuid
        backend = DU.get_distributed_backend(NCCLBackend)
        x = CUDA.fill(Float32(rank + 1), 4)
        DU.allreduce!(backend, x, +)
        @test Array(x) == fill(Float32(world * (world + 1) ÷ 2), 4)
        CUDA.synchronize()
        # Destroy the communicator on every rank at the same point. Otherwise its
        # finalizer runs `ncclCommDestroy` when one rank's GC collects `backend`; that
        # call waits in an intra-node barrier for peers that are blocked in MPI.
        NCCL.destroy(backend.comm)
        @test caller_mpi_usable()
    end
end
