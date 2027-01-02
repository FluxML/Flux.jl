module FluxFiniteDifferencesExt

using Flux
using ADTypes: AutoFiniteDifferences
using FiniteDifferences

# `destructure` only collects trainable arrays; numeric fields inside a model are constants.
# A numeric argument passed directly to `gradient` should still be differentiated, so wrap
# such arguments in one-element arrays and unwrap them again when rebuilding.
const _FDReal = Union{AbstractFloat, Integer, Rational}
const _FDScalar = Union{_FDReal, Complex{<:_FDReal}}

_fd_scalar(x) = x isa _FDScalar && !(x isa Bool)

function _fd_wrap(x, like)
    _fd_scalar(x) || return x
    v = float(x)
    (like === nothing || like isa Vector) && return [v]
    return fill!(similar(like, typeof(v), 1), v)
end

_fd_extract(x, y) = _fd_scalar(x) ? only(y) : y

function _fd_destructure(args)
    any(_fd_scalar, args) || return Flux.destructure(args)
    base, _ = Flux.destructure(args)  # gives the type of array the other arguments live in
    like = isempty(base) ? nothing : base
    ps, re = Flux.destructure(map(x -> _fd_wrap(x, like), args))
    rebuild(p) = map(_fd_extract, args, re(p))
    return ps, rebuild
end

function Flux.gradient(f::F, adtype::AutoFiniteDifferences, args::Vararg{Any,N}) where {F, N}
    ps, re = _fd_destructure(args)
    gs = FiniteDifferences.grad(adtype.fdm, p -> f(re(p)...), ps)[1]
    return re(gs)
end

function Flux.withgradient(f::F, adtype::AutoFiniteDifferences, args::Vararg{Any,N}) where {F, N}
    ps, re = _fd_destructure(args)
    y = any(_fd_scalar, args) ? f(args...) : f(re(ps)...)
    loss = y isa Union{Tuple, NamedTuple} ? (p -> first(f(re(p)...))) : (p -> f(re(p)...))
    gs = FiniteDifferences.grad(adtype.fdm, loss, ps)[1]
    return (; val = y, grad = re(gs))
end

end # module
