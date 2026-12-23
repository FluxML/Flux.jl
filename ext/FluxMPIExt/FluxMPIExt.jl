module FluxMPIExt

using Flux: MPIBackend, NCCLBackend, DistributedUtils,
            MPI_CUDA_AWARE, MPI_ROCM_AWARE
using MPI: MPI
using MLDataDevices: AbstractDevice, CUDADevice, AMDGPUDevice, functional, set_device!, cpu_device


function DistributedUtils.__initialize(
        ::Type{MPIBackend}; cuda_devices=nothing, amdgpu_devices=nothing,
        force_cuda::Bool=false, caller::String="", force::Bool=false,
        # Undocumented internal kwargs
        force_amdgpu::Bool=false)

    mpi_initialized = MPI.Initialized()
    if !force && !mpi_initialized
        msg = DistributedUtils.__check_launcher_compat(
            ENV; library=MPI.MPI_LIBRARY, force=force, mpi_initialized=mpi_initialized)
        msg === nothing || error(msg)
    end

    !mpi_initialized && MPI.Init()
    DistributedUtils.MPI_Initialized[] = true

    local_rank = MPI.Comm_rank(MPI.COMM_WORLD)

    # Every rank enters the collective assignment, also with `cuda_devices=missing`:
    # a rank that skipped it would leave its peers blocked in the first collective.
    # `missing` is recorded as "no CUDA request" and does not touch CUDA.
    if DistributedUtils.__cuda_assignment_available()
        __assign_cuda_device!(cuda_devices, force_cuda)
    elseif force_cuda
        error(lazy"CUDA devices are not functional and `force_cuda` is set to `true`. This is caused by backend: $(caller).")
    end

    if amdgpu_devices !== missing && functional(AMDGPUDevice)
        if amdgpu_devices === nothing
            set_device!(AMDGPUDevice, nothing, local_rank + 1)
        else
            set_device!(AMDGPUDevice, amdgpu_devices[local_rank + 1])
        end
    elseif force_amdgpu
        error(lazy"AMDGPU devices are not functional (or `LuxAMDGPU.jl` not loaded) and `force_amdgpu` is set to `true`. This is caused by backend: $(caller).")
    end

    return
end

# Collective node-local CUDA assignment (see src/distributed/cuda_assignment.jl).
# Every world rank runs the same sequence of collectives, also when its local
# selection fails, so that all ranks receive one verdict before any NCCL call.
function __assign_cuda_device!(cuda_devices, force_cuda::Bool)
    DU = DistributedUtils
    DU.CUDA_ASSIGNMENT[] = nothing
    DU.CUDA_ASSIGNMENT_ATTEMPT[] = nothing
    comm = MPI.COMM_WORLD
    rank, world = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    trace = String[]
    shared = MPI.Comm_split_type(comm, MPI.COMM_TYPE_SHARED, rank)
    push!(trace, "split_shared")
    node_rank, node_size = MPI.Comm_rank(shared), MPI.Comm_size(shared)
    group = MPI.Allreduce(rank, min, shared)
    push!(trace, "shared_leader")
    record = DU.__local_cuda_record(cuda_devices; rank, world, node_rank, node_size, group,
        host=Base.Libc.gethostname(), processor=MPI.Get_processor_name(),
        functional=cuda_devices !== missing && functional(CUDADevice), required=force_cuda)
    records = MPI.gather(record, comm; root=0)
    push!(trace, "gather_records")
    # The root judges the gathered records only, not its own arguments.
    verdict = rank == 0 ? DU.__cuda_root_verdict(records, world) : nothing
    verdict = MPI.bcast(verdict, comm; root=0)
    push!(trace, "broadcast_verdict")
    MPI.free(shared)
    push!(trace, "free_shared")
    DU.CUDA_ASSIGNMENT_ATTEMPT[] = (; record, records, verdict, trace,
        shared_freed=shared == MPI.COMM_NULL)
    if !verdict.ok
        # Every rank receives the same rejection, so every rank clears the NCCL readiness
        # here. A rank that retries with `MPIBackend` after an earlier NCCL success would
        # otherwise keep its readiness flag while its NCCL peers clear theirs. A later
        # `get_distributed_backend(NCCLBackend)` would then throw on some ranks and enter
        # the construction collectives on others, which blocks.
        DU.NCCL_Initialized[] = false
        error("Distributed CUDA device assignment rejected on all $world ranks " *
              "before NCCL construction: $(verdict.reason)")
    end
    if verdict.cuda
        DU.CUDA_ASSIGNMENT[] = (; rank, world, node_rank, node_size, index=record.index,
            mode=record.mode, ordinal=record.selected.ordinal, uuid=record.selected.uuid,
            bus_id=record.selected.bus_id)
    end
    return nothing
end

DistributedUtils.__get_distributed_backend(::Type{MPIBackend}) = MPIBackend(MPI.COMM_WORLD)

DistributedUtils.local_rank(backend::MPIBackend) = MPI.Comm_rank(backend.comm)

DistributedUtils.total_workers(backend::MPIBackend) = MPI.Comm_size(backend.comm)

# Broadcast
# We need CPU in case of non CUDA-aware implementation
function DistributedUtils.__bcast!(
        backend::MPIBackend, sendrecvbuf, dev::AbstractDevice; root=0)
    MPI.Bcast!(sendrecvbuf, backend.comm; root)
    return sendrecvbuf
end

function DistributedUtils.__bcast!(
        backend::MPIBackend, sendbuf, recvbuf, dev::AbstractDevice; root=0)
    return DistributedUtils.__bcast!(
        backend, ifelse(DistributedUtils.local_rank(backend) == root, sendbuf, recvbuf),
        dev; root)
end

# if MPI implementation is not CUDA-aware
# we have to move data to CPU first
for (aware, dType) in ((MPI_CUDA_AWARE, CUDADevice), (MPI_ROCM_AWARE, AMDGPUDevice))
    if !aware
        @eval begin
            function DistributedUtils.__bcast!(
                    backend::MPIBackend, sendrecvbuf, dev::$dType; root=0)
                cdev = cpu_device()
                sendrecvbuf_ = sendrecvbuf |> cdev
                DistributedUtils.__bcast!(backend, sendrecvbuf_, cdev; root)
                copyto!(sendrecvbuf, sendrecvbuf_)
                return
            end

            function DistributedUtils.__bcast!(
                    backend::MPIBackend, sendbuf, recvbuf, dev::$dType; root=0)
                cdev = cpu_device()
                sendbuf_ = sendbuf |> cdev
                recvbuf_ = recvbuf |> cdev
                DistributedUtils.__bcast!(backend, sendbuf_, recvbuf_, cdev; root)
                copyto!(recvbuf, recvbuf_)
                return
            end
        end
    end
end


# Allreduce
function DistributedUtils.__allreduce!(
        backend::MPIBackend, sendrecvbuf, op::F, ::AbstractDevice) where {F}
    mpiop = ifelse(op === DistributedUtils.avg, +, op)
    MPI.Allreduce!(sendrecvbuf, mpiop, backend.comm)
    if op === DistributedUtils.avg
        sendrecvbuf ./= DistributedUtils.total_workers(backend)
    end
    return sendrecvbuf
end

function DistributedUtils.__allreduce!(
        backend::MPIBackend, sendbuf, recvbuf, op::F, ::AbstractDevice) where {F}
    mpiop = ifelse(op === DistributedUtils.avg, +, op)
    MPI.Allreduce!(sendbuf, recvbuf, mpiop, backend.comm)
    if op === DistributedUtils.avg
        recvbuf ./= DistributedUtils.total_workers(backend)
    end
    return recvbuf
end

for (aware, dType) in ((MPI_CUDA_AWARE, CUDADevice), (MPI_ROCM_AWARE, AMDGPUDevice))
    if !aware
        @eval begin
            function DistributedUtils.__allreduce!(
                    backend::MPIBackend, sendrecvbuf, op::F, dev::$dType) where {F}
                cdev = cpu_device()
                sendrecvbuf_ = sendrecvbuf |> cdev
                DistributedUtils.__allreduce!(backend, sendrecvbuf_, op, cdev)
                copyto!(sendrecvbuf, sendrecvbuf_)
                return sendrecvbuf
            end

            function DistributedUtils.__allreduce!(
                    backend::MPIBackend, sendbuf, recvbuf, op::F, dev::$dType) where {F}
                cdev = cpu_device()
                sendbuf_ = sendbuf |> cdev
                recvbuf_ = recvbuf |> cdev
                DistributedUtils.__allreduce!(backend, sendbuf_, recvbuf_, op, cdev)
                copyto!(recvbuf, recvbuf_)
                return recvbuf
            end
        end
    end
end

# Reduce
function DistributedUtils.__reduce!(backend::MPIBackend, sendrecvbuf, op::F,
        dev::AbstractDevice; root::Int) where {F}
    mpiop = ifelse(op === DistributedUtils.avg, +, op)
    MPI.Reduce!(sendrecvbuf, mpiop, backend.comm; root)
    if op === DistributedUtils.avg
        sendrecvbuf ./= DistributedUtils.total_workers(backend)
    end
    return sendrecvbuf
end

function DistributedUtils.__reduce!(backend::MPIBackend, sendbuf, recvbuf, op::F,
        dev::AbstractDevice; root::Int) where {F}
    mpiop = ifelse(op === DistributedUtils.avg, +, op)
    MPI.Reduce!(sendbuf, recvbuf, mpiop, backend.comm; root)
    if op === DistributedUtils.avg
        recvbuf ./= DistributedUtils.total_workers(backend)
    end
    return recvbuf
end

for (aware, dType) in ((MPI_CUDA_AWARE, CUDADevice), (MPI_ROCM_AWARE, AMDGPUDevice))
    if !aware
        @eval begin
            function DistributedUtils.__reduce!(backend::MPIBackend, sendrecvbuf, op::F,
                    dev::$dType; root::Int) where {F}
                cdev = cpu_device()
                sendrecvbuf_ = sendrecvbuf |> cdev
                DistributedUtils.__reduce!(backend, sendrecvbuf_, op, cdev; root)
                copyto!(sendrecvbuf, sendrecvbuf_)
                return sendrecvbuf
            end

            function DistributedUtils.__reduce!(backend::MPIBackend, sendbuf, recvbuf,
                    op::F, dev::$dType; root::Int) where {F}
                cdev = cpu_device()
                sendbuf_ = sendbuf |> cdev
                recvbuf_ = recvbuf |> cdev
                DistributedUtils.__reduce!(backend, sendbuf_, recvbuf_, op, cdev; root)
                copyto!(recvbuf, recvbuf_)
                return recvbuf
            end
        end
    end
end

end
