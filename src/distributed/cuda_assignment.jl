# Node-local CUDA device assignment for the distributed backends.
#
# This file holds only pure selection and validation logic. It needs neither MPI nor
# CUDA. `FluxCUDAExt` implements the CUDA inventory functions declared below, and
# `FluxMPIExt` runs the collective protocol:
#
#   shared-memory split -> local record -> world gather -> root verdict ->
#   verdict broadcast -> shared-communicator free -> success or error on every rank
#
# Whenever the CUDA extension is loaded, every rank runs this protocol, also a rank that
# passes `cuda_devices=missing`. The root judges only what the records say: each record
# carries its rank's request kind and whether its backend requires CUDA, and ranks that
# disagree on either are rejected together. A rank-local shortcut or a policy taken from
# the root's own arguments would let one rank's input decide for, or block, the others.
#
# `NCCLBackend` construction repeats a small collective check of the current device
# against the validated assignment before it creates the NCCL unique ID.

# Validated assignment of this process, or `nothing`. A new attempt clears it first.
const CUDA_ASSIGNMENT = Ref{Any}(nothing)
# Diagnostics of the last assignment attempt and of the last construction check.
const CUDA_ASSIGNMENT_ATTEMPT = Ref{Any}(nothing)
const CUDA_CONSTRUCTION_CHECK = Ref{Any}(nothing)
# Internal test seam. When set, it is called as `hook(stage, data)` with stage
# `:local`, `:root`, `:check_local` or `:check_root`. An exception from the hook is
# handled like any other local or root validation error.
const CUDA_ASSIGNMENT_TEST_HOOK = Ref{Any}(nothing)

# Implemented by FluxCUDAExt. Device records are `(; ordinal, uuid, bus_id)`.
function __cuda_inventory end      # () -> vector of device records, in visible order
function __cuda_make_current! end  # (index) -> make one-based visible `index` current
function __cuda_current end        # () -> device record of the current device
function __cuda_visible_index end  # (entry, inventory) -> one-based index of a device object

__cuda_assignment_available() =
    Base.get_extension(parentmodule(@__MODULE__), :FluxCUDAExt) !== nothing

# Recorded for diagnostics only; see `__validate_cuda_topology`.
const __SCHEDULER_KEYS = ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_STEP_NUM_TASKS",
    "SLURM_PROCID", "SLURM_LOCALID", "SLURM_NODEID")

function __run_cuda_test_hook(stage::Symbol, data)
    hook = CUDA_ASSIGNMENT_TEST_HOOK[]
    hook === nothing || hook(stage, data)
    return nothing
end

"""
    __cuda_request(cuda_devices) -> String

Internal. The kind of CUDA request of one rank: `"none"` for `missing`, `"automatic"`
for `nothing`, `"explicit"` for anything else (the selector validates its contents).
"""
__cuda_request(cuda_devices) = cuda_devices === missing ? "none" :
    cuda_devices === nothing ? "automatic" : "explicit"

const __CUDA_REQUEST_LABEL = Dict("none" => "`missing`", "automatic" => "`nothing` (automatic)",
    "explicit" => "an explicit list")

"""
    __select_cuda_index(cuda_devices, rank, world, node_rank, inventory) -> (index, mode)

Internal. Select a one-based index into this process's visible CUDA devices.

  - `cuda_devices === nothing`: with one visible device use it, otherwise use
    `node_rank + 1`. Too few visible devices is an error; selection never wraps.
  - `cuda_devices` vector: indexed by global `rank`, so it needs at least `world`
    entries. An entry is a one-based visible index (an integer that is not a `Bool`)
    or a device object that the CUDA extension can find in the visible list.
"""
function __select_cuda_index(cuda_devices, rank::Integer, world::Integer,
        node_rank::Integer, inventory)
    nvisible = length(inventory)
    nvisible == 0 && throw(ArgumentError("no CUDA device is visible to rank $rank"))
    if cuda_devices === nothing
        nvisible == 1 && return 1, "automatic-singleton"
        node_rank < nvisible || throw(ArgumentError(
            "insufficient visible CUDA devices: node-local rank $node_rank needs at least " *
            "$(node_rank + 1) visible devices, but rank $rank sees $nvisible"))
        return node_rank + 1, "automatic-common"
    end
    cuda_devices isa AbstractVector || throw(ArgumentError(
        "`cuda_devices` must be `nothing`, `missing` or a vector indexed by global rank; " *
        "got $(typeof(cuda_devices))"))
    length(cuda_devices) >= world || throw(ArgumentError(
        "explicit `cuda_devices` has $(length(cuda_devices)) entries, but it is indexed by " *
        "global rank and the world has $world ranks"))
    entry = cuda_devices[begin + rank]
    if entry isa Integer && !(entry isa Bool)
        1 <= entry <= nvisible || throw(ArgumentError(
            "invalid visible ordinal $entry for rank $rank: expected an integer in 1:$nvisible"))
        return Int(entry), "explicit"
    elseif !(entry isa Number) && applicable(__cuda_visible_index, entry, inventory)
        return Int(__cuda_visible_index(entry, inventory)), "explicit-device"
    end
    throw(ArgumentError("invalid visible ordinal $(repr(entry)) for rank $rank: expected " *
                        "an integer in 1:$nvisible or a CUDA device"))
end

"""
    __local_cuda_record(cuda_devices; rank, world, node_rank, node_size, group, host,
                        processor, functional, required=false)

Internal. Select and make current this rank's device, then describe the result. Local
errors become a failure record so that every rank still reaches the world gather.
`required` is `true` when this rank's backend needs CUDA (`NCCLBackend`). With
`cuda_devices=missing` no CUDA function is called; the caller passes
`functional=false` without querying CUDA.
"""
function __local_cuda_record(cuda_devices; rank::Integer, world::Integer,
        node_rank::Integer, node_size::Integer, group::Integer, host::AbstractString,
        processor::AbstractString, functional::Bool, required::Bool=false)
    request = __cuda_request(cuda_devices)
    functional &= request != "none"
    scheduler = Dict{String, String}(k => ENV[k] for k in __SCHEDULER_KEYS if haskey(ENV, k))
    raw_mask = get(ENV, "CUDA_VISIBLE_DEVICES", nothing)
    supplied = cuda_devices === nothing ? "automatic" : repr(cuda_devices)
    visible = Any[]
    index, mode, selected, current = 0, "", nothing, nothing
    ok, reason = true, ""
    if functional
        try
            visible = collect(Any, __cuda_inventory())
            index, mode = __select_cuda_index(cuda_devices, rank, world, node_rank, visible)
            selected = visible[index]
            __cuda_make_current!(index)
            current = __cuda_current()
            __run_cuda_test_hook(:local, rank)
        catch err
            err isa InterruptException && rethrow()
            ok, reason = false, sprint(showerror, err)
        end
    end
    return (; rank=Int(rank), world=Int(world), node_rank=Int(node_rank),
        node_size=Int(node_size), group=Int(group), host=String(host),
        processor=String(processor), scheduler, raw_mask, supplied, request, required,
        functional, ok, reason, visible, index, mode, selected, current)
end

function __group_records(records, key)
    groups = Dict{Any, Vector{Any}}()
    for r in records
        push!(get!(groups, key(r), Any[]), r)
    end
    return groups
end

# The topology comes from MPI and the host name only. Scheduler variables are recorded
# but not enforced: processes started by a launcher inside one Slurm task (for example
# `mpiexec` in a batch script, or `mpirun` daemons started by `srun`) inherit that
# task's `SLURM_PROCID`/`SLURM_LOCALID`, which then do not describe the MPI world.
function __validate_cuda_topology(records)
    owner = Dict{String, Int}()
    for (leader, rs) in __group_records(records, r -> r.group)
        hosts = unique(r.host for r in rs)
        length(hosts) == 1 || throw(ArgumentError(
            "the shared-memory group led by rank $leader spans hosts $(hosts)"))
        host = only(hosts)
        haskey(owner, host) && throw(ArgumentError(
            "host $host appears in the shared-memory groups led by ranks $(owner[host]) and $leader"))
        owner[host] = leader
        n = length(rs)
        minimum(r.rank for r in rs) == leader || throw(ArgumentError(
            "the shared-memory group on host $host has a wrong leader rank $leader"))
        sort([r.node_rank for r in rs]) == collect(0:(n - 1)) || throw(ArgumentError(
            "node-local ranks on host $host are $(sort([r.node_rank for r in rs])), not 0:$(n - 1)"))
        all(r.node_size == n for r in rs) || throw(ArgumentError(
            "node-local size on host $host disagrees with its $n ranks"))
    end
    return nothing
end

# Every rank must make the same kind of request with a backend of the same CUDA
# requirement. Returns the common request kind.
function __validate_cuda_requests(records)
    required = __group_records(records, r -> r.required)
    length(required) == 1 || throw(ArgumentError(
        "ranks disagree on the distributed backend: CUDA is required on ranks " *
        "$(sort([r.rank for r in required[true]])) and not on ranks " *
        "$(sort([r.rank for r in required[false]])); call `initialize` with the same backend " *
        "on every rank"))
    kinds = __group_records(records, r -> r.request)
    if length(kinds) > 1
        parts = ("$(__CUDA_REQUEST_LABEL[k]) on ranks $(sort([r.rank for r in kinds[k]]))"
                 for k in ("none", "automatic", "explicit") if haskey(kinds, k))
        throw(ArgumentError("mixed `cuda_devices` requests: " * join(parts, ", ") *
            "; every rank must pass `missing`, `nothing` or an explicit list alike"))
    end
    return only(keys(kinds))
end

# Visibility rules follow the recorded request of the ranks on each host, never the
# root's own argument. `__validate_cuda_requests` makes the request uniform first.
function __validate_cuda_visibility(records)
    for (host, rs) in __group_records(records, r -> r.host)
        all(r.request == "explicit" for r in rs) && continue
        lists = [[d.uuid for d in r.visible] for r in rs]
        all(length(l) == 1 for l in lists) && continue
        all(l == first(lists) for l in lists) || throw(ArgumentError(
            "unsupported automatic visibility on host $host: ranks see different, reordered " *
            "or mixed CUDA device lists; pass an explicit `cuda_devices` list"))
        length(first(lists)) >= length(rs) || throw(ArgumentError(
            "insufficient visible CUDA devices on host $host: $(length(rs)) ranks share " *
            "$(length(first(lists))) devices"))
    end
    return nothing
end

function __validate_cuda_ownership(records)
    owner = Dict{Tuple{String, String}, Int}()
    for r in records
        1 <= r.index <= length(r.visible) || throw(ArgumentError(
            "rank $(r.rank) selected visible index $(r.index) of $(length(r.visible))"))
        r.selected == r.visible[r.index] || throw(ArgumentError(
            "rank $(r.rank): selected device does not match its visible index"))
        r.current !== nothing && r.current.uuid == r.selected.uuid || throw(ArgumentError(
            "rank $(r.rank): the current CUDA device is not the selected GPU-$(r.selected.uuid)"))
        key = (r.host, r.selected.uuid)
        haskey(owner, key) && throw(ArgumentError(
            "duplicate physical CUDA ownership on host $(r.host): ranks $(owner[key]) and " *
            "$(r.rank) both selected GPU-$(r.selected.uuid)"))
        owner[key] = r.rank
    end
    return nothing
end

"""
    __cuda_verdict(records, world) -> (; ok, cuda, reason)

Internal root-side check of all ranks' assignment records. It throws an
`ArgumentError` for a rejected assignment. `cuda == false` means that no rank
requested CUDA (`missing` everywhere) or CUDA is not functional on any rank, and
no rank's backend requires it. The policy comes from the records only.
"""
function __cuda_verdict(records, world::Integer)
    length(records) == world || throw(ArgumentError(
        "expected $world assignment records, got $(length(records))"))
    [r.rank for r in records] == collect(0:(world - 1)) || throw(ArgumentError(
        "assignment records are not ordered by world rank"))
    request = __validate_cuda_requests(records)
    force_cuda = first(records).required
    if request == "none"
        force_cuda && throw(ArgumentError(
            "`cuda_devices=missing` disables CUDA device assignment, but the backend " *
            "requires one CUDA device on every rank"))
        return (; ok=true, cuda=false, reason="")
    end
    functional = [r.functional for r in records]
    if !any(functional)
        force_cuda && throw(ArgumentError("CUDA is not functional on any rank"))
        return (; ok=true, cuda=false, reason="")
    end
    all(functional) || throw(ArgumentError(
        "CUDA is not functional on ranks $([r.rank for r in records if !r.functional]); " *
        "every rank must see at least one functional CUDA device"))
    failed = [r for r in records if !r.ok]
    isempty(failed) || throw(ArgumentError("local CUDA device selection failed: " *
        join(("rank $(r.rank): $(r.reason)" for r in failed), "; ")))
    __validate_cuda_topology(records)
    __validate_cuda_visibility(records)
    __validate_cuda_ownership(records)
    return (; ok=true, cuda=true, reason="")
end

function __cuda_root_verdict(records, world::Integer)
    try
        __run_cuda_test_hook(:root, records)
        return __cuda_verdict(records, world)
    catch err
        err isa InterruptException && rethrow()
        return (; ok=false, cuda=false, reason=sprint(showerror, err))
    end
end

"""
    __cuda_construction_local(rank, world)

Internal. Compare the current CUDA device with the validated assignment before an
`NCCLBackend` is constructed. Errors become a failure record.
"""
function __cuda_construction_local(rank::Integer, world::Integer)
    expected, current = nothing, nothing
    try
        assignment = CUDA_ASSIGNMENT[]
        assignment === nothing && throw(ArgumentError(
            "no validated CUDA assignment; call `DistributedUtils.initialize(NCCLBackend)` first"))
        expected = assignment.uuid
        (assignment.rank == rank && assignment.world == world) || throw(ArgumentError(
            "rank $rank of $world differs from the validated assignment " *
            "(rank $(assignment.rank) of $(assignment.world))"))
        record = __cuda_current()
        current = record.uuid
        current == expected || throw(ArgumentError(
            "rank $rank: the current CUDA device GPU-$current (ordinal $(record.ordinal)) is not " *
            "the validated GPU-$expected (ordinal $(assignment.ordinal))"))
        __run_cuda_test_hook(:check_local, rank)
        return (; ok=true, rank=Int(rank), reason="", expected, current)
    catch err
        err isa InterruptException && rethrow()
        return (; ok=false, rank=Int(rank), reason=sprint(showerror, err), expected, current)
    end
end

function __cuda_construction_verdict(results, world::Integer)
    try
        __run_cuda_test_hook(:check_root, results)
        [r.rank for r in results] == collect(0:(world - 1)) || throw(ArgumentError(
            "construction checks are not ordered by world rank"))
        failed = [r for r in results if !r.ok]
        isempty(failed) || throw(ArgumentError(join(("rank $(r.rank): $(r.reason)" for r in failed), "; ")))
        return (; ok=true, reason="")
    catch err
        err isa InterruptException && rethrow()
        return (; ok=false, reason=sprint(showerror, err))
    end
end
