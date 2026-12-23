
"""
    xlogx(x)

Return `x * log(x)` for `x ≥ 0`, handling `x == 0` by taking the limit from above, to get zero.
"""
xlogx(x) = xlogy(x, x)

"""
    xlogy(x, y[, ϵ])

Return `x * log(y + ϵ)`, and zero when `x == 0`. The default `ϵ` is zero.
"""
xlogy(x, y) = _mul_log(x, log(y))
xlogy(x, y, ϵ) = xlogy(x, y + ϵ)

function _mul_log(x, logy)
  result = x * logy
  ifelse(iszero(x), zero(result), result)
end

# Cache the log on the CPU. On the GPU it is cheaper to fuse it into each
# broadcast than to write and reread a temporary array.
_log_for_pullback(x, arg = x) = x isa AnyGPUArray ? broadcasted(log, arg) : log.(arg)

@adjoint function broadcasted(::typeof(xlogx), x::StridedArray{<:Real})
  logx = _log_for_pullback(x)
  function xlogx_back(Δ)
    dx = Zygote.lazy_cotangent(x, Δ, () -> Zygote.unbroadcast(x, Δ .* (logx .+ true)))
    return nothing, dx
  end
  return _mul_log.(x, logx), xlogx_back
end

@adjoint function broadcasted(::typeof(xlogy), x::Zygote.Numeric, y::Zygote.Numeric)
  res = xlogy.(x, y)
  res, Δ -> (nothing, Zygote.unbroadcast(x, xlogy.(Δ, y)), Zygote.unbroadcast(y, Δ .* x ./ y))
end

# Keep the shift inside the broadcast. The target x and the scalar ϵ are
# usually constants, so defer their gradients, including the reduction for ϵ.
@adjoint function broadcasted(::typeof(xlogy), x::Zygote.Numeric, y::Zygote.Numeric, ϵ::Real)
  logy = _log_for_pullback(y, broadcasted(+, y, ϵ))
  function xlogy_back(Δ)
    dx = Zygote.lazy_cotangent(x, Δ, () -> Zygote.unbroadcast(x, _mul_log.(Δ, logy)))
    dy = Δ .* x ./ (y .+ ϵ)
    dϵ = Zygote.lazy_cotangent(ϵ, () -> sum(dy))
    return nothing, dx, Zygote.unbroadcast(y, dy), dϵ
  end
  return _mul_log.(x, logy), xlogy_back
end

ChainRulesCore.@scalar_rule xlogy(x, y) (log(y), x/y)  # should help Diffractor's broadcasting
ChainRulesCore.@scalar_rule xlogx(x) (log(x) + true)

const LowPrecision = Union{Float16, BFloat16}

# Losses compute in Float32 for Float16/BFloat16 inputs, as low-precision sums stall or overflow.
# The pullback converts the gradient back, so that the model's backward pass stays in low precision.
_upcast(x) = x
_upcast(x::LowPrecision) = Float32(x)
_upcast(x::AbstractArray{<:LowPrecision}) = Float32.(x)

function ChainRulesCore.rrule(::typeof(_upcast), x::Union{LowPrecision, AbstractArray{<:LowPrecision}})
  T = eltype(x)
  _upcast_back(Δ) = (NoTangent(), _downcast(T, unthunk(Δ)))
  return _upcast(x), _upcast_back
end

_downcast(::Type{T}, Δ::Real) where {T} = T(Δ)
_downcast(::Type{BFloat16}, Δ::Real) = _to_bf16(Δ)
_downcast(::Type{T}, Δ::AbstractArray{<:Real}) where {T} = _downcast.(T, Δ)
_downcast(::Type, Δ) = Δ

# The eltype that `_upcast` converts to, for the defaults of keywords such as `eps`.
_upcasttype(::Type{T}) where {T} = T
_upcasttype(::Type{<:LowPrecision}) = Float32

function _check_sizes(ŷ::AbstractArray, y::AbstractArray)
  for d in 1:max(ndims(ŷ), ndims(y)) 
   size(ŷ,d) == size(y,d) || throw(DimensionMismatch(
      "loss function expects size(ŷ) = $(size(ŷ)) to match size(y) = $(size(y))"
    ))
  end
end
_check_sizes(ŷ, y) = nothing  # a number broadcasts in the pointwise losses, e.g. a constant target y = 1

ChainRulesCore.@non_differentiable _check_sizes(ŷ::Any, y::Any)

# Whether `y` holds class labels for `ŷ` along `dims` rather than having the size of `ŷ`: an
# integer array with dimension `dims` dropped, or a one-hot array along `dims == 1`.
_islabels(ŷ, y, dims) = false
_islabels(ŷ::AbstractArray, y::AbstractArray{<:Integer}, dims::Integer) = ndims(y) == ndims(ŷ) - 1
_islabels(ŷ::AbstractArray, y::OneHotArray{<:Any, <:Any, <:Any, <:AbstractArray}, dims::Integer) =
  dims == 1 && size(y) == size(ŷ)

# The entries `ŷ[.., y, ..]` picked along `dims` by the class labels `y`, with the size of `y`, or
# for a one-hot `y` the size of `ŷ` with `dims` reduced to 1, as when `y` is a dense array.
_gather_labels(ŷ::AbstractArray, y::AbstractArray, dims::Integer) =
  _gather(ŷ, _label_indices(ŷ, y, dims))

# `x[idx]` for linear indices `idx`. Unlike that of `getindex`, the gradient of `NNlib.gather` stays
# on the GPU. `_label_indices` checked the labels, so `gather` skips its own check, which on a GPU
# waits for the result. Overloaded for traced arrays in FluxReactantExt.
_gather(x::AbstractArray, idx::AbstractArray) = NNlib.gather(vec(x), idx; checkbounds = false)

# Linear indices into `ŷ`, viewed as a `prod(size(ŷ)[1:dims-1]) × size(ŷ, dims) × :` array,
# with the size of the entries that `_gather_labels` picks.
# The closures capture `sz`, not `ŷ`, so that Reactant doesn't trace these reductions.
function _label_indices(ŷ::AbstractArray, y::AbstractArray, dims::Integer)
  sz = size(ŷ)
  _check_labels(sz, y, dims)
  A = prod(d -> sz[d], 1:dims-1; init = 1)
  C = sz[dims]
  B = prod(d -> sz[d], dims+1:length(sz); init = 1)
  idx = (1:A) .+ A .* (reshape(y, A, B) .- 1) .+ (A * C) .* (0:B-1)'
  return reshape(idx, size(y))
end

function _label_indices(ŷ::AbstractArray, y::OneHotArray, dims::Integer)
  labels = _indices(y)
  return reshape(_label_indices(ŷ, labels, dims), 1, size(labels)...)
end

function _check_labels(sz::Dims, y::AbstractArray, dims::Integer)
  _check_label_shape(sz, y, dims)
  _check_label_values(y, sz[dims])
end

function _check_label_shape(sz::Dims, y::AbstractArray, dims::Integer)
  1 <= dims <= length(sz) || throw(ArgumentError(
    "dims = $dims is not a dimension of ŷ, which has size $sz"))
  ysz = ntuple(d -> sz[d < dims ? d : d + 1], Val(ndims(y)))
  size(y) == ysz || throw(DimensionMismatch(
    "with class labels, the loss expects size(y) = $ysz, the size of ŷ = $sz without dimension \
     dims = $dims, got size(y) = $(size(y))"))
end

# Overloaded for traced arrays in FluxReactantExt, whose values are unknown at trace time.
_check_label_values(y, C) = all(l -> 1 <= l <= C, y) || _throw_invalid_labels(y, C)
_throw_invalid_labels(y, C) = throw(ArgumentError(
  "class labels must be in 1:$C, got labels from $(minimum(y)) to $(maximum(y))"))

ChainRulesCore.@non_differentiable _islabels(::Any...)
ChainRulesCore.@non_differentiable _label_indices(::Any...)
