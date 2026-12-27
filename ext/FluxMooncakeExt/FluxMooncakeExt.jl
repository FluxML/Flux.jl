module FluxMooncakeExt

using ADTypes: AutoMooncake
using Mooncake: Mooncake
import Flux

function Flux.gradient(f::F, adtype::AutoMooncake, args::Vararg{Any,N}) where {F,N}
    return Flux.withgradient(f, adtype, args...)[2]
end

function Flux.withgradient(f::F, adtype::AutoMooncake, args::Vararg{Any,N}) where {F,N}
    config = Mooncake.Config(friendly_tangents=true)
    cache = Mooncake.prepare_pullback_cache(f, args...; config)
    # `prepare_pullback_cache` already runs the forward pass once to build the rule, and stores
    # a primal-typed buffer of the output `y = f(args...)`. We reuse it to learn the structure
    # of the output (without an extra forward pass) and to build the cotangent seed.
    yout = cache.y_cache
    seed = yout isa Union{Tuple, NamedTuple} ? _loss_seed(yout) : one(yout)
    # `value_and_pullback!!` does a single forward + reverse and returns the full output `y`,
    # so auxiliary outputs come for free in `val`.
    val, grads = Mooncake.value_and_pullback!!(cache, seed, f, args...)
    return (val=val, grad=grads[2:end])
end

# Auxiliary outputs: `f` returns a Tuple or NamedTuple whose first element is the scalar loss.
# We differentiate only the loss by seeding it with `one` and the auxiliary slots with zero
# cotangents, so the gradient flows through the loss alone while the whole output is returned.
_loss_seed(y::Tuple) = (one(first(y)), map(_zero_seed, Base.tail(y))...)
_loss_seed(y::NamedTuple{names}) where {names} =
    merge(NamedTuple{(names[1],)}((one(first(y)),)), map(_zero_seed, Base.tail(y)))

# A primal-typed zero cotangent. Numeric leaves are zeroed; non-differentiable leaves (e.g.
# strings) are passed through, since Mooncake maps them to `NoTangent` regardless of value.
_zero_seed(x::Number) = zero(x)
_zero_seed(x::AbstractArray{<:Number}) = zero(x)
_zero_seed(x::AbstractArray) = map(_zero_seed, x)
_zero_seed(x::Tuple) = map(_zero_seed, x)
_zero_seed(x::NamedTuple) = map(_zero_seed, x)
_zero_seed(x) = x

# The rules in `rules.jl` come from Mooncake's own `MooncakeFluxExt`, which Mooncake ships
# before 0.5.67. Its methods have the same signatures, so defining both would overwrite one
# with the other: ours are loaded only from Mooncake 0.5.67.
const MOONCAKE_SHIPS_RULES = pkgversion(Mooncake) < v"0.5.67"

MOONCAKE_SHIPS_RULES || include("rules.jl")

# `Flux._to_bf16` rounds through `reinterpret(UInt32, ...)` / `reinterpret(BFloat16, ...)`
# to avoid JuliaMath/BFloat16s.jl#107, which Mooncake refuses to bitcast during AD
# (see chalk-lab/Mooncake.jl#1406). Provide a straight-through rule for floating-point
# inputs and a zero derivative for integer inputs (used by `_match_eltype`).
const _BFloatInput = Union{Base.IEEEFloat, Flux.BFloat16}

Mooncake.@is_primitive Mooncake.DefaultCtx Tuple{typeof(Flux._to_bf16), _BFloatInput}

function Mooncake.frule!!(
    ::Mooncake.Dual{typeof(Flux._to_bf16)}, x::Mooncake.Dual{<:_BFloatInput}
)
    return Mooncake.Dual(
        Flux._to_bf16(Mooncake.primal(x)), Flux._to_bf16(Mooncake.tangent(x))
    )
end

function Mooncake.rrule!!(
    ::Mooncake.CoDual{typeof(Flux._to_bf16)}, x::Mooncake.CoDual{<:_BFloatInput}
)
    p = Mooncake.primal(x)
    _to_bf16_pullback(dy) = (Mooncake.NoRData(), oftype(p, dy))
    return Mooncake.zero_fcodual(Flux._to_bf16(p)), _to_bf16_pullback
end

Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(Flux._to_bf16), Integer}

end # module
