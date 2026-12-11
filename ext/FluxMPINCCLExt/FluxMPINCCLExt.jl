module FluxMPINCCLExt

using Flux: MPIBackend, NCCLBackend, DistributedUtils
using MLDataDevices: AbstractDevice, CUDADevice, AMDGPUDevice, functional, set_device!
using MPI: MPI
using NCCL: NCCL
using Setfield: @set!
using CUDA

function DistributedUtils.__initialize(
        ::Type{NCCLBackend}; cuda_devices=nothing, amdgpu_devices=missing,
        force::Bool=false)
    @assert amdgpu_devices===missing "`AMDGPU` is not supported by `NCCL`."
    # A new attempt clears the previous readiness first, so a rejected attempt
    # cannot leave stale success state behind.
    DistributedUtils.NCCL_Initialized[] = false
    DistributedUtils.__initialize(
        MPIBackend; cuda_devices, force_cuda=true, caller="NCCLBackend",
        amdgpu_devices, force)
    DistributedUtils.NCCL_Initialized[] = true
    return
end

# Collective check before NCCL ID creation: every rank compares its current CUDA
# device with the assignment validated by `initialize`. On any mismatch or error all
# ranks clear the readiness and throw the same error; no NCCL call has happened yet.
function __check_cuda_construction(mpi_backend::MPIBackend)
    DU = DistributedUtils
    comm = mpi_backend.comm
    rank, world = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    result = DU.__cuda_construction_local(rank, world)
    results = MPI.gather(result, comm; root=0)
    verdict = rank == 0 ? DU.__cuda_construction_verdict(results, world) : nothing
    verdict = MPI.bcast(verdict, comm; root=0)
    DU.CUDA_CONSTRUCTION_CHECK[] = (; result, results, verdict,
        trace=["gather_construction_checks", "broadcast_construction_verdict"])
    if !verdict.ok
        DU.NCCL_Initialized[] = false
        DU.CUDA_ASSIGNMENT[] = nothing
        error("NCCL backend construction rejected on all $world ranks before NCCL ID " *
              "creation: $(verdict.reason)")
    end
    return nothing
end

function DistributedUtils.__get_distributed_backend(::Type{NCCLBackend})
    mpi_backend = DistributedUtils.__get_distributed_backend(MPIBackend)
    __check_cuda_construction(mpi_backend)
    unique_id = NCCL.UniqueID()  # Generate on all ranks to know the type
    buf = [unique_id.internal...]
    DistributedUtils.bcast!(mpi_backend, buf; root=0)
    # Keep MPI progressing until every rank has received the ID before entering
    # blocking NCCL initialization; weak-progress MPI can otherwise stall peers.
    MPI.Barrier(mpi_backend.comm)
    @set! unique_id.internal = Tuple(buf)

    nranks = DistributedUtils.total_workers(mpi_backend)
    rank = DistributedUtils.local_rank(mpi_backend)

    return NCCLBackend(NCCL.Communicator(nranks, rank; unique_id), mpi_backend)
end

DistributedUtils.local_rank(backend::NCCLBackend) = NCCL.rank(backend.comm)

DistributedUtils.total_workers(backend::NCCLBackend) = NCCL.size(backend.comm)

# For non-CUDA Arrays, fallback to MPI.
# Complete each MPI fallback with a barrier before returning to NCCL work:
# under weak-progress MPI (e.g. MPICH ch4:ofi sockets without async progress),
# a rank can return early from MPI_Bcast/Allreduce/Reduce and block in CUDA/NCCL
# while a peer is still waiting for MPI progress to finish receiving.
# Broadcast
function DistributedUtils.__bcast!(
        backend::NCCLBackend, sendrecvbuf::CuArray, ::CUDADevice; root=0)
    NCCL.Broadcast!(sendrecvbuf, backend.comm; root)
    return sendrecvbuf
end

function DistributedUtils.__bcast!(
        backend::NCCLBackend, sendrecvbuf, dev::AbstractDevice; root=0)
    res = DistributedUtils.__bcast!(backend.mpi_backend, sendrecvbuf, dev; root)
    MPI.Barrier(backend.mpi_backend.comm)
    return res
end

function DistributedUtils.__bcast!(
        backend::NCCLBackend, sendbuf, recvbuf, ::CUDADevice; root=0)
    NCCL.Broadcast!(sendbuf, recvbuf, backend.comm; root)
    return recvbuf
end

function DistributedUtils.__bcast!(
        backend::NCCLBackend, sendbuf, recvbuf, dev::AbstractDevice; root=0)
    res = DistributedUtils.__bcast!(backend.mpi_backend, sendbuf, recvbuf, dev; root)
    MPI.Barrier(backend.mpi_backend.comm)
    return res
end

# Allreduce
function DistributedUtils.__allreduce!(
        backend::NCCLBackend, sendrecvbuf::CuArray, op::F, dev::CUDADevice) where {F}
    op = ifelse(op === DistributedUtils.avg, NCCL.avg, op)
    NCCL.Allreduce!(sendrecvbuf, op, backend.comm)
    return sendrecvbuf
end

function DistributedUtils.__allreduce!(
        backend::NCCLBackend, sendrecvbuf, op::F, dev::AbstractDevice) where {F}
    res = DistributedUtils.__allreduce!(backend.mpi_backend, sendrecvbuf, op, dev)
    MPI.Barrier(backend.mpi_backend.comm)
    return res
end

function DistributedUtils.__allreduce!(
        backend::NCCLBackend, sendbuf, recvbuf, op::F, ::CUDADevice) where {F}
    op = ifelse(op === DistributedUtils.avg, NCCL.avg, op)
    NCCL.Allreduce!(sendbuf, recvbuf, op, backend.comm)
    return recvbuf
end

function DistributedUtils.__allreduce!(
        backend::NCCLBackend, sendbuf, recvbuf, op::F, dev::AbstractDevice) where {F}
    res = DistributedUtils.__allreduce!(backend.mpi_backend, sendbuf, recvbuf, op, dev)
    MPI.Barrier(backend.mpi_backend.comm)
    return res
end

# Reduce
function DistributedUtils.__reduce!(
        backend::NCCLBackend, sendrecvbuf, op::F, ::CUDADevice; root::Int) where {F}
    op = ifelse(op === DistributedUtils.avg, NCCL.avg, op)
    NCCL.Reduce!(sendrecvbuf, op, backend.comm; root)
    return sendrecvbuf
end

function DistributedUtils.__reduce!(backend::NCCLBackend, sendrecvbuf, op::F,
        dev::AbstractDevice; root::Int) where {F}
    res = DistributedUtils.__reduce!(backend.mpi_backend, sendrecvbuf, op, dev; root)
    MPI.Barrier(backend.mpi_backend.comm)
    return res
end

function DistributedUtils.__reduce!(
        backend::NCCLBackend, sendbuf, recvbuf, op::F, ::CUDADevice; root::Int) where {F}
    op = ifelse(op === DistributedUtils.avg, NCCL.avg, op)
    NCCL.Reduce!(sendbuf, recvbuf, op, backend.comm; root)
    return recvbuf
end

function DistributedUtils.__reduce!(backend::NCCLBackend, sendbuf, recvbuf, op::F,
        dev::AbstractDevice; root::Int) where {F}
    res = DistributedUtils.__reduce!(backend.mpi_backend, sendbuf, recvbuf, op, dev; root)
    MPI.Barrier(backend.mpi_backend.comm)
    return res
end

end
