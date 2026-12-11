using Test
using Flux: DistributedUtils

# Contract tests for the pure part of the node-local CUDA device assignment
# (`src/distributed/cuda_assignment.jl`). They need neither MPI nor CUDA: each
# simulated rank's record is built with the production selector from a synthetic
# visible-device list, and the production root verdict judges the full record set.
# Real GPU selection, the MPI protocol and NCCL construction need hardware tests.

const DU = DistributedUtils

dev(host, i) = (; ordinal=i, uuid="$host-gpu$i", bus_id="$host:$i")
devs(host, ids...) = [dev(host, i) for i in ids]
two(host) = devs(host, 0, 1)

# Simulate the record that `__local_cuda_record` builds on one rank. `force_cuda=true`
# is the `NCCLBackend` requirement; `missing` leaves CUDA untouched, as in production.
function record(rank, world, host, node_rank, node_size, group, visible, cuda_devices;
        functional=true, force_cuda=true, scheduler=Dict{String, String}(), current=:selected)
    request = DU.__cuda_request(cuda_devices)
    functional &= request != "none"
    index, mode, selected, ok, reason = 0, "", nothing, true, ""
    visible = functional ? visible : Any[]
    if functional
        try
            index, mode = DU.__select_cuda_index(cuda_devices, rank, world, node_rank, visible)
            selected = visible[index]
        catch err
            err isa ArgumentError || rethrow()
            ok, reason = false, sprint(showerror, err)
        end
    end
    cur = current === :selected ? selected : current
    return (; rank, world, node_rank, node_size, group, host, processor=host, scheduler,
        raw_mask=nothing, supplied=repr(cuda_devices), request, required=force_cuda,
        functional, ok, reason,
        visible=collect(Any, visible), index, mode, selected, current=cur)
end

# Hosts are listed in global-rank order; node-local ranks follow the global order.
# `cuda_devices` is either one request for every rank or, wrapped in `PerRank`, one
# request per rank (only for mixed-request cases).
struct PerRank
    requests::Vector{Any}
end
function records(hosts, visible, cuda_devices=nothing; kwargs...)
    world = length(hosts)
    map(0:(world - 1)) do rank
        host = hosts[rank + 1]
        peers = [r for r in 0:(world - 1) if hosts[r + 1] == host]
        request = cuda_devices isa PerRank ? cuda_devices.requests[rank + 1] : cuda_devices
        record(rank, world, host, findfirst(==(rank), peers) - 1, length(peers),
            minimum(peers), visible[rank + 1], request; kwargs...)
    end
end

verdict(rs) = DU.__cuda_verdict(rs, length(rs))
selected(rs) = [r.index for r in rs]
# The root rejects `rs` with an error that contains every one of `patterns`.
function rejects(rs, patterns...)
    err = try
        verdict(rs)
        nothing
    catch e
        e
    end
    err isa ArgumentError || return false
    msg = sprint(showerror, err)
    return all(p -> occursin(p, msg), patterns)
end

@testset "distributed CUDA assignment contract" begin
    @testset "automatic common visibility uses node-local rank" begin
        block = records(["A", "A", "B", "B"], [two("A"), two("A"), two("B"), two("B")])
        @test verdict(block).ok && selected(block) == [1, 2, 1, 2]
        # Under cyclic rank placement across hosts, indexing by global rank causes ranks 0
        # and 2 on host A to collide on the same GPU. Node-local ranks give each rank on a
        # host its own device.
        cyclic = records(["A", "B", "A", "B"], [two("A"), two("B"), two("A"), two("B")])
        @test verdict(cyclic).ok && selected(cyclic) == [1, 1, 2, 2]
        hosts = ["A", "B", "A", "A", "B"]
        uneven = records(hosts, [devs(h, 0, 1, 2) for h in hosts])
        @test verdict(uneven).ok && selected(uneven) == [1, 1, 2, 3, 2]
    end

    @testset "singleton masks select the only visible device" begin
        masks = [devs("A", 0), devs("B", 0), devs("A", 1), devs("B", 1)]
        rs = records(["A", "B", "A", "B"], masks)
        @test verdict(rs).ok && selected(rs) == [1, 1, 1, 1]
        rs = records(["A", "B", "A", "B"], masks, [1, 1, 1, 1])
        @test verdict(rs).ok && selected(rs) == [1, 1, 1, 1]
        collision = records(["A", "A"], [devs("A", 0), devs("A", 0)])
        @test rejects(collision, "duplicate physical CUDA ownership")
    end

    @testset "explicit lists are indexed by global rank" begin
        cyclic = records(["A", "B", "A", "B"], [two("A"), two("B"), two("A"), two("B")], [2, 2, 1, 1])
        @test verdict(cyclic).ok && selected(cyclic) == [2, 2, 1, 1]
        block = [two("A"), two("A"), two("B"), two("B")]
        trailing = records(["A", "A", "B", "B"], block, [1, 2, 1, 2, 999])
        @test verdict(trailing).ok && selected(trailing) == [1, 2, 1, 2]
        @test rejects(records(["A", "A", "B", "B"], block, [1, 1, 1, 2]),
            "duplicate physical CUDA ownership")
        @test rejects(records(["A", "A", "B", "B"], block, [1, 2]),
            "indexed by global rank")
        # `Bool <: Integer` in Julia, so `true` must not be taken as ordinal 1.
        for bad in (0, -1, 3, 1.0, true, "1")
            @test_throws "invalid visible ordinal" DU.__select_cuda_index(
                Any[bad, 2, 1, 2], 0, 4, 0, two("A"))
        end
        rs = records(["A", "A", "B", "B"], block, Any[true, 2, 1, 2])
        @test rejects(rs, "local CUDA device selection failed", "rank 0: ")
    end

    @testset "reordered, overlapping and mixed visibility" begin
        reordered = [two("A"), devs("A", 1, 0)]
        @test rejects(records(["A", "A"], reordered), "unsupported automatic visibility")
        rs = records(["A", "A"], reordered, [1, 1])
        @test verdict(rs).ok && [r.selected.uuid for r in rs] == ["A-gpu0", "A-gpu1"]
        overlap = [two("A"), devs("A", 1, 2)]
        @test rejects(records(["A", "A"], overlap), "unsupported automatic visibility")
        @test verdict(records(["A", "A"], overlap, [1, 1])).ok
        @test rejects(records(["A", "A"], overlap, [2, 1]), "duplicate physical")
        mixed = [devs("A", 0), two("A")]
        @test rejects(records(["A", "A"], mixed), "unsupported automatic visibility")
        @test verdict(records(["A", "A"], mixed, [1, 2])).ok
    end

    @testset "insufficient and missing devices reject" begin
        rs = records(["A", "A", "A"], [two("A"), two("A"), two("A")])
        @test !rs[3].ok && occursin("insufficient", rs[3].reason)
        @test rejects(rs, "insufficient")
        @test rejects(records(["A", "A"], [two("A"), Any[]]), "no CUDA device is visible")
        half = records(["A", "A"], [two("A"), two("A")]; functional=false)
        half = [half[1], records(["A", "A"], [two("A"), two("A")])[2]]
        @test rejects(half, "not functional on ranks [0]")
        none = records(["A", "A"], [two("A"), two("A")]; functional=false, force_cuda=false)
        @test verdict(none) == (; ok=true, cuda=false, reason="")
        none = records(["A", "A"], [two("A"), two("A")]; functional=false, force_cuda=true)
        @test rejects(none, "not functional on any rank")
    end

    # Every rank participates in the collective assignment—including ranks passing
    # `cuda_devices=missing`—so a rank-local shortcut never leaves peers blocked in MPI
    # collectives, and the root rejects requests that are not uniform across ranks.
    @testset "missing is a collective request" begin
        block = [two("A"), two("A"), two("B"), two("B")]
        hosts = ["A", "A", "B", "B"]
        # The production record builder makes no CUDA query for `missing`, even when
        # the caller reports CUDA as functional. Any query would either fail (CUDA not
        # loaded) or reach the `:local` hook after making a device current.
        stages = Symbol[]
        local_missing = try
            DU.CUDA_ASSIGNMENT_TEST_HOOK[] = (stage, _) -> push!(stages, stage)
            DU.__local_cuda_record(missing; rank=3, world=4, node_rank=1, node_size=2,
                group=2, host="B", processor="B", functional=true, required=true)
        finally
            DU.CUDA_ASSIGNMENT_TEST_HOOK[] = nothing
        end
        @test isempty(stages)
        @test local_missing.ok && !local_missing.functional && local_missing.request == "none"
        one = records(hosts, block, PerRank([nothing, nothing, nothing, missing]))
        @test rejects(one, "mixed `cuda_devices` requests", "`missing` on ranks [3]")
        v = DU.__cuda_root_verdict(one, 4)
        @test !v.ok && !v.cuda
        root = records(hosts, block, PerRank([missing, nothing, nothing, nothing]))
        @test rejects(root, "`missing` on ranks [0]")
        # The CPU path of MPIBackend is unchanged: `missing` everywhere selects nothing.
        cpu = records(hosts, block, missing; force_cuda=false)
        @test verdict(cpu) == (; ok=true, cuda=false, reason="")
        # A mixed request is rejected also when CUDA is not required.
        @test rejects(records(hosts, block, PerRank([nothing, missing, nothing, nothing]);
            force_cuda=false), "`missing` on ranks [1]")
        # NCCLBackend requires CUDA on every rank.
        @test rejects(records(hosts, block, missing), "`cuda_devices=missing` disables")
        # Ranks that call `initialize` with different backends are rejected together.
        mixed_backend = records(hosts, block)
        mixed_backend[2] = merge(mixed_backend[2], (; required=false))
        @test rejects(mixed_backend, "ranks disagree on the distributed backend",
            "not on ranks [1]")
    end

    # Visibility policy and CUDA requirements are determined solely from the gathered
    # per-rank records, never from the root rank's own arguments.
    @testset "visibility policy comes from the records, not from the root" begin
        hosts = ["A", "A", "B", "B"]
        reordered_b = [two("A"), two("A"), two("B"), devs("B", 1, 0)]
        # Host A automatic, host B explicit with valid unique owners: mixed, rejected.
        mixed = records(hosts, reordered_b, PerRank([nothing, nothing, [1, 2, 1, 1], [1, 2, 1, 1]]))
        DU.__validate_cuda_ownership(mixed)
        @test rejects(mixed, "mixed `cuda_devices` requests", "an explicit list on ranks [2, 3]")
        # An explicit root cannot override automatic peers' request kind.
        root_explicit = records(hosts, reordered_b, PerRank([[1, 2, 1, 1], nothing, nothing, nothing]))
        @test rejects(root_explicit, "an explicit list on ranks [0]")
        # The same physical mapping passes when every rank passes the list.
        uniform = records(hosts, reordered_b, [1, 2, 1, 1])
        @test verdict(uniform).ok && [r.selected.uuid for r in uniform] ==
            ["A-gpu0", "A-gpu1", "B-gpu0", "B-gpu1"]
        # And automatic everywhere rejects host B's reordered lists only.
        @test rejects(records(hosts, reordered_b), "unsupported automatic visibility on host B")
    end

    @testset "MPI topology must agree; scheduler fields are recorded only" begin
        good = records(["A", "A"], [two("A"), two("A")])
        @test rejects([good[1], merge(good[2], (; node_rank=0))], "node-local ranks")
        @test rejects([merge(good[1], (; node_size=3)), good[2]], "node-local size")
        @test rejects([good[1], merge(good[2], (; host="B"))], "spans hosts")
        split = records(["A", "B"], [two("A"), two("B")])
        @test rejects([split[1], merge(split[2], (; host="A"))], "appears in the shared-memory groups")
        # Scheduler variables are recorded, not enforced: children of a launcher
        # inside one Slurm task inherit that task's SLURM_PROCID and SLURM_LOCALID.
        inherited = Dict("SLURM_PROCID" => "0", "SLURM_LOCALID" => "0")
        @test verdict([merge(r, (; scheduler=inherited)) for r in good]).ok
        @test rejects(reverse(good), "ordered by world rank")
        @test_throws "expected 2 assignment records" DU.__cuda_verdict(good[1:1], 2)
    end

    @testset "current device must be the selected device" begin
        rs = records(["A", "A"], [two("A"), two("A")])
        @test rejects([rs[1], merge(rs[2], (; current=dev("A", 0)))], "current CUDA device")
        @test rejects([rs[1], merge(rs[2], (; current=nothing))], "current CUDA device")
    end

    @testset "root verdict converts errors into a rejection" begin
        rs = records(["A", "A"], [two("A"), two("A")])
        @test DU.__cuda_root_verdict(rs, 2).ok
        try
            DU.CUDA_ASSIGNMENT_TEST_HOOK[] = (stage, data) ->
                stage === :root && error("injected root failure")
            v = DU.__cuda_root_verdict(rs, 2)
            @test !v.ok && occursin("injected root failure", v.reason)
        finally
            DU.CUDA_ASSIGNMENT_TEST_HOOK[] = nothing
        end
        v = DU.__cuda_root_verdict(rs[1:1], 2)
        @test !v.ok && occursin("expected 2", v.reason)
    end

    @testset "construction check without a validated assignment" begin
        saved = DU.CUDA_ASSIGNMENT[]
        try
            DU.CUDA_ASSIGNMENT[] = nothing
            r = DU.__cuda_construction_local(0, 2)
            @test !r.ok && occursin("no validated CUDA assignment", r.reason)
            DU.CUDA_ASSIGNMENT[] = (; rank=1, world=2, ordinal=1, uuid="A-gpu1")
            r = DU.__cuda_construction_local(0, 2)
            @test !r.ok && occursin("differs from the validated assignment", r.reason)
        finally
            DU.CUDA_ASSIGNMENT[] = saved
        end
        ok = [(; ok=true, rank=0, reason=""), (; ok=true, rank=1, reason="")]
        @test DU.__cuda_construction_verdict(ok, 2).ok
        # Aggregation only: the distributed NCCL test changes a real device after
        # `initialize` to exercise the UUID comparison.
        bad = [ok[1], (; ok=false, rank=1, reason="injected failure")]
        v = DU.__cuda_construction_verdict(bad, 2)
        @test !v.ok && occursin("rank 1: injected failure", v.reason)
        @test !DU.__cuda_construction_verdict(reverse(ok), 2).ok
    end
end
