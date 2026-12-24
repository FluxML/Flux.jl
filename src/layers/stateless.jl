
"""
    _match_eltype(layer, ::Type{T}, x)
    _match_eltype(layer, x)

This internal function corrects most layer input to match the type of the weights.
The second method uses `T = eltype(layer.weight)`.

It solves a common performance bug: Before, accidentally supplying `Float64` input,
or an activation function which produces `Float64`, would silently run the
entire forward pass in this precision.
"""
_match_eltype(layer, ::Type{T}, x::AbstractArray{T}) where {T} = x

# What to do when a layer gets input of higher precision than its parameters: "warn" (the
# default) or "error", which gives a stack trace. Set with the preference "precision_mismatch", see #2454.
function _check_precision_mismatch(mode)
  mode in ("warn", "error") || throw(ArgumentError(LazyString(
    "The Flux preference `precision_mismatch` must be \"warn\" or \"error\", got ", repr(mode), ".")))
  return mode
end
const PRECISION_MISMATCH = _check_precision_mismatch(@load_preference("precision_mismatch", "warn"))

function _precision_mismatch(mode, layer, ::Type{T}, x) where {T}
  mode == "error" && throw(ArgumentError(LazyString("Layer with ", T, " parameters got ",
    eltype(x), " input: ", summary(x), ", layer ", layer, ". This is an error because of the preference ",
    "`precision_mismatch = \"error\"`; with \"warn\", the default, the input is converted instead.")))
  if T == Float32
    @warn "Layer with Float32 parameters got Float64 input.
    The input will be converted, but any earlier layers may be very slow." layer summary(x) maxlog=1
  else
    @warn "Layer with Float16 parameters got Float32 input.
    The input will be converted, but may indicate a problem in earlier layers." layer summary(x) maxlog=1
  end
  return nothing
end

# A common mistake, print a friendly warning (or throw, see above), and fix it:
function _match_eltype(layer, ::Type{Float32}, x::AbstractArray{Float64})
  # This warning is the only reason this needs to take the layer.
  _precision_mismatch(PRECISION_MISMATCH, layer, Float32, x)
  convert(AbstractArray{Float32}, x)
end

# Bug in Float16 use?
function _match_eltype(layer, ::Type{Float16}, x::AbstractArray{Float32})
  _precision_mismatch(PRECISION_MISMATCH, layer, Float16, x)
  convert(AbstractArray{Float16}, x)
end

# Allow OneHot to reach specialisation of * etc:
_match_eltype(layer, ::Type, x::OneHotLike) = x

# Other floats, and integers, silently fix.
function _match_eltype(layer, ::Type{T}, x::AbstractArray{<:Union{AbstractFloat, Integer}}) where {T}
  convert(AbstractArray{T}, x)
end

# BFloat16 target: route through Flux's integer-domain conversion (`_to_bf16`), since
# the native `convert(_, BFloat16)` crashes on some LLVM versions (JuliaMath/BFloat16s.jl#107).
_match_eltype(layer, ::Type{BFloat16}, x::AbstractArray{<:Union{AbstractFloat, Integer}}) = _to_bf16(x)
_match_eltype(layer, ::Type{BFloat16}, x::AbstractArray{BFloat16}) = x
_match_eltype(layer, ::Type{BFloat16}, x::OneHotLike) = x

# Weird types like Nil, Dual, etc, we allow through:
_match_eltype(layer, ::Type, x::AbstractArray) = x

# 2-arg method, for common layers with layer.weight
# NB using _eltype gets Float64 from Tracker.TrackedArray{Float64}, not TrackedReal
_match_eltype(layer, x) = _match_eltype(layer, _eltype(layer.weight), x)

# Trivial rule:
function ChainRulesCore.rrule(::typeof(_match_eltype), layer, ::Type{T}, x::AbstractArray) where {T}
  _match_eltype(layer, T, x), dx -> (NoTangent(), ZeroTangent(), NoTangent(), dx)  # does not un-thunk dx
end
function ChainRulesCore.rrule(::typeof(_match_eltype), layer, x::AbstractArray)
  _match_eltype(layer, x), dx -> (ZeroTangent(), NoTangent(), dx)  # does not un-thunk dx
end

# We have to define our own flatten in order 
# to load previously saved models. 
# See #2195 #2204
"""
  flatten(x)

Same as [`MLUtils.flatten`](@ref), which 
should be preferred to this method existing 
only for backward compatibility.
"""
flatten(x) = MLUtils.flatten(x)

"""
    normalise(x; dims=ndims(x), eps=1f-5)

Same as [`NNlib.normalise`](@ref), to which this method forwards.
Kept for backward compatibility; prefer `NNlib.normalise` in new code.
"""
normalise(x::AbstractArray; kw...) = NNlib.normalise(x; kw...)
