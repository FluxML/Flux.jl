module FluxCUDAExt

using CUDA: CUDA, CuArray
using ChainRulesCore: ChainRulesCore, AbstractZero, NoTangent, unthunk
using Flux: Flux, BFloat16
using Flux.Losses: _check_label_shape, _throw_invalid_labels, _islabels, _upcast, _upcasttype, _downcast
import Flux.Losses: _logitce
using NNlib: within_gradient

# `CUDA.used_memory` returns `missing` without a stream-ordered pool.
Flux.Train._used_memory(::Type{<:Flux.CUDADevice}) = coalesce(CUDA.used_memory(), nothing)

const LogitCEFloat = Union{Float16,BFloat16,Float32,Float64}
const LOGITCE_MAX_THREADS = 512
const LOGITCE_INVALID_LABEL = Int32(1)
const LOGITCE_NONFINITE_PEAK = Int32(2)

function _use_cuda_logitce(logits, labels, dims)
    return dims == 1 && ndims(labels) > 0 && _islabels(logits, labels, dims) && isconcretetype(eltype(logits)) &&
        0 < length(labels) <= typemax(Int32)
end

function _logitce(logits::CuArray{<:LogitCEFloat}, labels::CuArray{<:Integer}, dims::Integer)
    if _use_cuda_logitce(logits, labels, dims) && !within_gradient(logits)
        result = _cuda_logitce(logits, labels, false)
        isnothing(result) || return first(result)
    end
    return invoke(_logitce, Tuple{AbstractArray,AbstractArray,Integer}, logits, labels, dims)
end

function ChainRulesCore.rrule(::typeof(_logitce), logits::CuArray{<:LogitCEFloat}, labels::CuArray{<:Integer}, dims::Integer)
    result = _use_cuda_logitce(logits, labels, dims) ? _cuda_logitce(logits, labels, true) : nothing
    if isnothing(result)
        return invoke(ChainRulesCore.rrule, Tuple{typeof(_logitce),AbstractArray,AbstractArray,Integer},
            _logitce, logits, labels, dims)
    end
    loss, stats = result
    function logitce_pullback(Δ)
        Δ = unthunk(Δ)
        Δ isa AbstractZero && return NoTangent(), Δ, NoTangent(), NoTangent()
        classes, batch = size(logits, 1), length(stats)
        seed = Δ isa AbstractArray ? reshape(Δ, 1, batch) : Δ
        dx = similar(logits)
        reshape(dx, classes, batch) .= _cuda_logitce_grad.(
            reshape(logits, classes, batch), Base.OneTo(classes), reshape(stats, 1, batch), seed)
        return NoTangent(), dx, NoTangent(), NoTangent()
    end
    return loss, logitce_pullback
end

@inline function _cuda_logitce_grad(x::T, row, (label, peak, invtotal, target_grad), Δ) where {T}
    grad = ifelse(row == label, target_grad, exp(_upcast(x) - peak) * invtotal)
    return _downcast(T, grad * Δ)
end

function _cuda_logitce(logits, labels, save_stats)
    _check_label_shape(size(logits), labels, 1)
    classes, batch = size(logits, 1), length(labels)
    T = _upcasttype(eltype(logits))
    loss = similar(logits, T, size(labels))
    stats = save_stats ? similar(logits, Tuple{Int,T,T,T}, batch) : nothing
    status = CUDA.zeros(Int32, 1)
    # Aim for at most eight logits per thread, up to a 512-thread block.
    threads = min(nextpow(2, max(32, cld(classes, 8))), LOGITCE_MAX_THREADS)
    CUDA.@cuda threads=threads blocks=batch _cuda_logitce_kernel!(loss, stats, status, logits, labels, classes)
    # Report invalid labels before returning, even when the caller keeps the loss on the device.
    flags = CUDA.@allowscalar status[1]
    iszero(flags & LOGITCE_INVALID_LABEL) || _throw_invalid_labels(labels, classes)
    # Let NNlib's logsumexp handle nonfinite maxima, as in the generic loss.
    return iszero(flags) ? (loss, stats) : nothing
end

@inline function _logitce_block_reduce(op, value, init, scratch, column)
    for offset in (16, 8, 4, 2, 1)
        value = op(value, CUDA.shfl_xor_sync(CUDA.FULL_MASK, value, offset))
    end
    warps = CUDA.blockDim().x ÷ Int32(32)
    warps == 1 && return value

    lane = CUDA.laneid()
    warp = (CUDA.threadIdx().x - Int32(1)) ÷ Int32(32) + Int32(1)
    if lane == 1
        @inbounds scratch[warp, column] = value
    end
    CUDA.sync_threads()
    if warp == 1
        value = lane <= warps ? (@inbounds scratch[lane, column]) : init
        for offset in (8, 4, 2, 1)
            value = op(value, CUDA.shfl_down_sync(CUDA.FULL_MASK, value, offset))
        end
        if lane == 1
            @inbounds scratch[1, column] = value
        end
    end
    CUDA.sync_threads()
    return @inbounds scratch[1, column]
end

function _cuda_logitce_kernel!(loss, stats, status, logits, labels, classes)
    sample = Int(CUDA.blockIdx().x)
    thread = Int(CUDA.threadIdx().x)
    stride = Int(CUDA.blockDim().x)
    label = @inbounds labels[sample]
    if !(1 <= label <= classes)
        if thread == 1
            @inbounds CUDA.@atomic status[1] |= LOGITCE_INVALID_LABEL
        end
        return nothing
    end
    label = Int(label)
    offset = (sample - 1) * classes
    T = eltype(loss)
    # Separate slots keep the peak available while other warps start summing.
    scratch = CUDA.CuStaticSharedArray(T, (LOGITCE_MAX_THREADS ÷ 32, 2))

    peak = T(-Inf)
    @inbounds for row in thread:stride:classes
        peak = max(peak, _upcast(logits[offset + row]))
    end
    peak = _logitce_block_reduce(max, peak, T(-Inf), scratch, 1)
    if !isfinite(peak)
        if thread == 1
            @inbounds CUDA.@atomic status[1] |= LOGITCE_NONFINITE_PEAK
        end
        return nothing
    end

    # Keep the target separate so a small loss and target gradient survive rounding.
    others = zero(T)
    @inbounds for row in thread:stride:classes
        weight = exp(_upcast(logits[offset + row]) - peak)
        others += ifelse(row == label, zero(T), weight)
    end
    others = _logitce_block_reduce(+, others, zero(T), scratch, 2)
    if thread == 1
        gap = peak - _upcast(@inbounds logits[offset + label])
        total = exp(-gap) + others
        @inbounds loss[sample] = iszero(gap) ? log1p(others) : gap + log(total)
        if stats !== nothing
            invtotal = inv(total)
            @inbounds stats[sample] = (label, peak, invtotal, -others * invtotal)
        end
    end
    return nothing
end

# Load cuDNN, if installed, so that `using CUDA` is enough to obtain full CUDA/cuDNN support in Flux.
# This runs at load time rather than at the top level: Julia ≥ 1.13 precompile workers cannot load
# an undeclared dependency whose cache is not built yet, which left cuDNN silently out of the cache.
function __init__()
    ccall(:jl_generating_output, Cint, ()) == 1 && return
    try
        Base.require(Main, :cuDNN)
    catch
        @warn """Package cuDNN not found in current path.
        - Run `import Pkg; Pkg.add(\"cuDNN\")` to install the cuDNN package, then restart julia.
        - If cuDNN is not installed, some Flux functionalities will not be available when running on the GPU.
        """
    end
end

end
