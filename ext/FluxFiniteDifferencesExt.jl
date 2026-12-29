module FluxFiniteDifferencesExt

using Flux
using ADTypes: AutoFiniteDifferences
using FiniteDifferences

function Flux.gradient(f::F, adtype::AutoFiniteDifferences, args::Vararg{Any,N}) where {F, N}
    ps, re = Flux.destructure(args)
    gs = FiniteDifferences.grad(adtype.fdm, p -> f(re(p)...), ps)[1]
    return re(gs)
end

function Flux.withgradient(f::F, adtype::AutoFiniteDifferences, args::Vararg{Any,N}) where {F, N}
    ps, re = Flux.destructure(args)
    y = f(re(ps)...)
    loss = y isa Union{Tuple, NamedTuple} ? (p -> first(f(re(p)...))) : (p -> f(re(p)...))
    gs = FiniteDifferences.grad(adtype.fdm, loss, ps)[1]
    return (; val = y, grad = re(gs))
end

end # module
