module NilNumber

using NNlib
import Random
import SpecialFunctions

"""
    nil = Nil()

`Nil` is a singleton type with a single instance `nil`.
Unlike `Nothing` and `Missing` it is a number: `Nil <: Real <: Number`.
"""
struct Nil <: Real end

@doc @doc(Nil)
const nil = Nil()

Nil(::T) where T<:Number = nil
(::Type{T})(::Nil) where T<:Number = nil
Nil(::Nil) = nil  # resolves the ambiguity between the two methods above
Base.convert(::Type{Nil}, ::Number) = nil
Base.convert(::Type{T}, ::Nil) where {T<:Number} = zero(T)
Base.convert(::Type{Nil}, ::Nil) = nil

Base.float(::Type{Nil}) = Nil

for f in [:copy, :zero, :one, :oneunit,
          :+, :-, :abs, :abs2, :inv,
          :exp, :expm1, :log, :log1p, :log2, :log10,
          :sqrt, :cbrt, :exp2, :exp10, :conj,
          :sin, :cos, :tan, :asin, :acos, :atan,
          :sinh, :cosh, :tanh, :asinh, :acosh, :atanh,
          :sinpi, :cospi, :sinc]
  @eval Base.$f(::Nil) = nil
end

# These would also go through `float(x)`, and some of them recurse until a StackOverflowError
for f in [:tanpi, :sind, :cosd, :tand, :secd, :cscd, :cotd, :deg2rad, :rad2deg, :angle]
  @eval Base.$f(::Nil) = nil
end
# `floor`, `ceil`, `trunc` and `round` all call this method
Base.round(::Nil, ::RoundingMode) = nil

# The fallbacks `f(x::Real) = f(float(x))` don't work, since `float(nil)` is still `nil`, see #2588
for f in [:erf, :erfc, :erfcx, :erfi, :erfinv, :erfcinv, :logerfc, :logerfcx, :dawson,
          :gamma, :loggamma, :digamma, :trigamma, :invdigamma,
          :sinint, :cosint, :expint, :expintx, :expinti,
          :besselj0, :besselj1, :bessely0, :bessely1, :jinc]
  @eval SpecialFunctions.$f(::Nil) = nil
end

for f in [:+, :-, :*, :/, :^, :mod, :div, :rem, :atan, :hypot, :fld, :cld]
  @eval Base.$f(::Nil, ::Nil) = nil
end
# With a Nil and a number, these don't promote to two Nils, so they need their own methods
for f in [:fld, :cld]
  @eval Base.$f(::Nil, ::Real) = nil
  @eval Base.$f(::Real, ::Nil) = nil
end
# not `Real` for `hypot`, which would be ambiguous with ForwardDiff's `hypot(::Dual, ::Real)`
Base.hypot(::Nil, ::Union{AbstractFloat, Integer}) = nil
Base.hypot(::Union{AbstractFloat, Integer}, ::Nil) = nil
Base.fma(::Nil, ::Nil, ::Nil) = nil

Base.:<(::Nil, ::Nil) = true
Base.:<=(::Nil, ::Nil) = true

Base.isnan(::Nil) = false
Base.isfinite(::Nil) = true
Base.typemin(::Type{Nil}) = nil
Base.typemax(::Type{Nil}) = nil

Base.promote_rule(x::Type{Nil}, y::Type{<:Number}) = Nil

Random.rand(rng::Random.AbstractRNG, ::Random.SamplerType{Nil}) = nil

end  # module

using .NilNumber: Nil, nil

"""
    outputsize(m, inputsize::Tuple; padbatch=false)

Calculate the size of the output from model `m`, given the size of the input.
Obeys `outputsize(m, size(x)) == size(m(x))` for valid input `x` that returns an array.
When `m(x)` is a (possibly nested) `Tuple` of arrays, as from [`PairwiseFusion`](@ref)
or a recurrent cell, the result is the same nested `Tuple` of sizes.

Keyword `padbatch=true` is equivalent to using `(inputsize..., 1)`, and
returns the final size including this extra batch dimension.

This should be faster than calling `size(m(x))`. It uses a trivial number type,
which should work out of the box for custom layers.

If `m` is a `Tuple` or `Vector`, its elements are applied in sequence, like `Chain(m...)`.

# Examples
```jldoctest
julia> using Flux: outputsize

julia> outputsize(Dense(10 => 4), (10,); padbatch=true)
(4, 1)

julia> m = Chain(Conv((3, 3), 3 => 16), Conv((3, 3), 16 => 32));

julia> m(randn(Float32, 10, 10, 3, 64)) |> size
(6, 6, 32, 64)

julia> outputsize(m, (10, 10, 3); padbatch=true)
(6, 6, 32, 1)

julia> outputsize(m, (10, 10, 3, 64))
(6, 6, 32, 64)

julia> try outputsize(m, (10, 10, 7, 64)) catch e println(e) end
DimensionMismatch("layer Conv((3, 3), 3 => 16) expects size(input, 3) == 3, but got 10×10×7×64 Array{Flux.NilNumber.Nil, 4}")

julia> outputsize([Dense(10 => 4), Dense(4 => 2)], (10, 1)) # Vector of layers becomes a Chain
(2, 1)

julia> outputsize(Embedding(100 => 8), (12, 4))  # size of the array of indices
(8, 12, 4)

julia> outputsize(PairwiseFusion(+, Dense(10 => 5), Dense(5 => 3)), (10,), (5,))
((5,), (3,))

julia> outputsize(LSTMCell(3 => 5), (3, 4))
((5, 4), ((5, 4), (5, 4)))
```

For an [`Embedding`](@ref), `inputsizes` is the size of the array of vocabulary indices,
not of the corresponding one-hot array, which has one more dimension.
"""
function outputsize(m, inputsizes::Tuple...; padbatch=false)
  x = nil_input(padbatch, inputsizes...)
  return _size_or_sizes(m(x))
end

_size_or_sizes(y) = size(y)
_size_or_sizes(y::Tuple) = map(_size_or_sizes, y)

nil_input(pad::Bool, s::Tuple{Vararg{Integer}}) = pad ? fill(nil, (s...,1)) : fill(nil, s)
nil_input(pad::Bool, multi::Tuple{Vararg{Integer}}...) = nil_input.(pad, multi)
nil_input(pad::Bool, tup::Tuple{Vararg{Tuple}}) = nil_input(pad, tup...)


"""
    outputsize(m, x_size, y_size, ...; padbatch=false)

For model or layer `m` accepting multiple arrays as input,
this returns `size(m((x, y, ...)))` given `size_x = size(x)`, etc.

# Examples
```jldoctest
julia> x, y = rand(Float32, 5, 64), rand(Float32, 7, 64);

julia> par = Parallel(vcat, Dense(5 => 9), Dense(7 => 11));

julia> Flux.outputsize(par, (5, 64), (7, 64))
(20, 64)

julia> m = Chain(par, Dense(20 => 13), softmax);

julia> Flux.outputsize(m, (5,), (7,); padbatch=true)
(13, 1)

julia> par(x, y) == par((x, y)) == Chain(par, identity)((x, y))
true
```
Notice that `Chain` only accepts multiple arrays as a tuple,
while `Parallel` also accepts them as multiple arguments;
`outputsize` always supplies the tuple.
"""
outputsize

## make tuples and vectors be like Chains

outputsize(m::Tuple, input::Tuple...; padbatch=false) = outputsize(Chain(m...), input...; padbatch=padbatch)
outputsize(m::AbstractVector, input::Tuple...; padbatch=false) = outputsize(Chain(m...), input...; padbatch=padbatch)

## bypass statistics in normalization layers

for layer in (:BatchNorm, :InstanceNorm, :GroupNorm)  # LayerNorm works fine
  mindims = layer === :BatchNorm ? 2 : 3
  @eval function (l::$layer)(x::AbstractArray{Nil,N}) where N
    _norm_size_check(l, x, l.chs, $mindims)
    x
  end
end

## fixes for layers that don't work out of the box

# `Embedding` looks up columns by index, which a `Nil` is not. Here `size(x)` is the size of
# the array of indices, and the result is `(out, size(x)...)`, as for integer input.
# The `AbstractVector` method avoids an ambiguity with `(::Embedding)(::AbstractVector)`.
(m::Embedding)(x::AbstractVector{Nil}) = fill(nil, size(m.weight, 1), length(x))
(m::Embedding)(x::AbstractArray{Nil}) = fill(nil, size(m.weight, 1), size(x)...)

# `EmbeddingBag` reduces over the first dimension of the indices, so the result is
# `(out, size(x)[2:end]...)`, e.g. `(out,)` for one bag. A vector of bags, and the
# `(data, at)` form, then work through the existing methods, which call this one.
(m::EmbeddingBag)(x::AbstractArray{Nil}) = fill(nil, size(m.weight, 1), size(x)[2:end]...)

# `upsample_linear` (used by `Upsample(:bilinear)` and `Upsample(:trilinear)`) computes source
# indices from the values, which a `Nil` can't be used for. The output size is known, so return
# that directly. The methods taking `scale` compute `size` and call this one.
function NNlib.upsample_linear(x::AbstractArray{Nil,N}; size::Union{Integer, NTuple{<:Any,Integer}}, align_corners::Bool = true) where N
  length(size) == N-2 || error("The scale argument should be an NTuple with length $(N-2), but it has length $(length(size)).")
  fill(nil, size..., Base.size(x)[end-1:end]...)
end

for (fn, Dims) in ((:conv, DenseConvDims),)
  @eval begin
    function NNlib.$fn(a::AbstractArray{Nil}, b::AbstractArray{Nil}, dims::$Dims)
      fill(nil, NNlib.output_size(dims)..., NNlib.channels_out(dims), size(a)[end])
    end

    function NNlib.$fn(a::AbstractArray{<:Real}, b::AbstractArray{Nil}, dims::$Dims)
      NNlib.$fn(fill(nil, size(a)), b, dims)
    end

    function NNlib.$fn(a::AbstractArray{Nil}, b::AbstractArray{<:Real}, dims::$Dims)
      NNlib.$fn(a, fill(nil, size(b)), dims)
    end
  end
end

"""
    @autosize (size...,) Chain(Layer(_ => 2), Layer(_), ...)

Returns the specified model, with each `_` replaced by an inferred number,
for input of the given `size`.

The unknown sizes are usually the second-last dimension of that layer's input,
which Flux regards as the channel dimension.
(A few layers, `Dense`, [`Scale`](@ref), [`LayerNorm`](@ref), [`Attention`](@ref),
and the recurrent layers and cells such as [`LSTM`](@ref), instead always use the first dimension.)
The underscore may appear as an argument of a layer, or inside a `=>`.
It may be used in further calculations, such as `Dense(_ => _÷4)`.

# Examples
```
julia> @autosize (3, 1) Chain(Dense(_ => 2, sigmoid), BatchNorm(_, affine=false))
Chain(
  Dense(3 => 2, σ),                     # 8 parameters
  BatchNorm(2, affine=false),
) 

julia> img = [28, 28];

julia> @autosize (img..., 1, 32) Chain(              # size is only needed at runtime
          Chain(c = Conv((3,3), _ => 5; stride=2, pad=:same),
                p = MeanPool((3,3)),
                b = BatchNorm(_),
                f = Flux.flatten),
          Dense(_ => _÷4, relu, init=Flux.rand32),   # can calculate output size _÷4
          SkipConnection(Dense(_ => _, relu), +),
          Dense(_ => 10),
       )
Chain(
  Chain(
    c = Conv((3, 3), 1 => 5, pad=1, stride=2),  # 50 parameters
    p = MeanPool((3, 3)),
    b = BatchNorm(5),                   # 10 parameters, plus 10
    f = Flux.flatten,
  ),
  Dense(80 => 20, relu),                # 1_620 parameters
  SkipConnection(
    Dense(20 => 20, relu),              # 420 parameters
    +,
  ),
  Dense(20 => 10),                      # 210 parameters
)         # Total: 10 trainable arrays, 2_310 parameters,
          # plus 2 non-trainable, 10 parameters, summarysize 10.469 KiB.

julia> outputsize(ans, (28, 28, 1, 32))
(10, 32)
```

Limitations:
* While `@autosize (5, 32) Flux.Bilinear(_ => 7)` is OK, something like `Bilinear((_, _) => 7)` will fail.
* While `Scale(_)` and `LayerNorm(_)` are fine (and use the first dimension), `Scale(_,_)` and `LayerNorm(_,_)`
  will fail if `size(x,1) != size(x,2)`.
* `Embedding(_ => out)` is an error, as its `in` is the vocabulary size, which the input size does not give.
  Layers after an `Embedding` are fine, e.g. `@autosize (12, 4) Chain(Embedding(100 => 8), Dense(_ => 2))`.
  The same holds for `EmbeddingBag(_ => out)`.
"""
macro autosize(size, model)
  Meta.isexpr(size, :tuple) || error("@autosize's first argument must be a tuple, the size of the input")
  Meta.isexpr(model, :call) || error("@autosize's second argument must be something like Chain(layers...)")
  ex = _makelazy(model)
  @gensym m
  quote
    $m = $ex
    $outputsize($m, $size)
    $striplazy($m)
  end |> esc
end

function _makelazy(ex::Expr)
  n = _underscoredepth(ex)
  n == 0 && return ex
  n == 1 && error("@autosize doesn't expect an underscore here: ", ex)
  n == 2 && return :($LazyLayer($(string(ex)), $(_makefun(ex)), nothing))
  n > 2 && return Expr(ex.head, map(_makelazy, ex.args)...)
end
_makelazy(x) = x

function _underscoredepth(ex::Expr)
  # Meta.isexpr(ex, :tuple) && :_ in ex.args && return 10
  ex.head in (:call, :kw, :(->), :block, :parameters)  || return 0
  ex.args[1] === :(=>) && ex.args[2] === :_ && return 1
  m = maximum(_underscoredepth, ex.args)
  m == 0 ? 0 : m+1
end
_underscoredepth(ex) = Int(ex === :_)

function _makefun(ex)
  T = Meta.isexpr(ex, :call) ? ex.args[1] : Type
  @gensym x s
  Expr(:(->), x, Expr(:block, :($s = $autosizefor($T, $x)), _replaceunderscore(ex, s)))
end

"""
    autosizefor(T, x)

If an `_` in your layer's constructor (a type or factory function), used within `@autosize`,
should *not* mean the 2nd-last dimension, then you can overload this.

For instance `autosizefor(::Type{<:Dense}, x::AbstractArray) = size(x, 1)`
is needed to make `@autosize (2,3,4) Dense(_ => 5)` return 
`Dense(2 => 5)` rather than `Dense(3 => 5)`.
"""
autosizefor(::Any, x::AbstractArray) = size(x, max(1, ndims(x)-1))
autosizefor(::Type{<:Dense}, x::AbstractArray) = size(x, 1)
autosizefor(::Type{<:Embedding}, x::AbstractArray) = throw(ArgumentError(
  "@autosize cannot infer the `_` in `Embedding(_ => out)`, as this is the vocabulary size, not a size of the input"))
autosizefor(::Type{<:EmbeddingBag}, x::AbstractArray) = throw(ArgumentError(
  "@autosize cannot infer the `_` in `EmbeddingBag(_ => out)`, as this is the vocabulary size, not a size of the input"))
autosizefor(::Type{<:LayerNorm}, x::AbstractArray) = size(x, 1)
autosizefor(::Type{<:Scale}, x::AbstractArray) = size(x, 1)
autosizefor(::Type{<:Attention}, x::AbstractArray) = size(x, 1)
# Recurrent layers take `(in, len)` or `(in, len, batch_size)`, so the 2nd-last dimension
# may be the sequence length. The cells take `(in,)` or `(in, batch_size)`.
autosizefor(::Type{<:Union{RNN, LSTM, GRU, GRUv3, RNNCell, LSTMCell, GRUCell, GRUv3Cell}}, x::AbstractArray) =
  size(x, 1)

_replaceunderscore(e, s) = e === :_ ? s : e
_replaceunderscore(ex::Expr, s) = Expr(ex.head, map(a -> _replaceunderscore(a, s), ex.args)...)

mutable struct LazyLayer
  str::String
  make::Function
  layer
end

# The extra arguments may not be arrays, e.g. the `(h, c)` state of an `LSTMCell`.
function (l::LazyLayer)(x::AbstractArray, ys...)
  l.layer === nothing || return l.layer(x, ys...)
  made = l.make(x)  # for something like `Bilinear((_,__) => 7)`, perhaps need `make(xy...)`, later.
  y = made(x, ys...)
  l.layer = made  # mutate after we know that call worked
  return y
end

# Inside `@autosize`, a cell whose constructor contains `_` is a `LazyLayer` until it is called.
# `Recurrence` asks its cell for the initial state before calling it, so build the cell first,
# from one time step of the sequence, which is the input the cell itself receives.
function _recurrence_initialstates(cell::LazyLayer, x::AbstractArray)
  made = cell.layer
  if made === nothing
    made = cell.make(first(eachslice(x, dims = 2)))
    cell.layer = made
  end
  return initialstates(made)
end

function striplazy(m)
  fs, re = Functors.functor(m)
  re(map(striplazy, fs))
end
function striplazy(l::LazyLayer)
  l.layer === nothing || return l.layer
  error("LazyLayer should be initialised, e.g. by outputsize(model, size), before using stiplazy")
end

# Could make LazyLayer usable outside of @autosize, for instance allow Chain(@lazy Dense(_ => 2))?
# But then it will survive to produce weird structural gradients etc. 

function ChainRulesCore.rrule(l::LazyLayer, x)
  l(x), _ -> error("LazyLayer should never be used within a gradient. Call striplazy(model) first to remove all.")
end
function ChainRulesCore.rrule(::typeof(striplazy), m)
  striplazy(m), _ -> error("striplazy should never be used within a gradient")
end

Functors.functor(::Type{<:LazyLayer}, x) = error("LazyLayer should not be walked with Functors.jl, as the arrays which Flux.gpu wants to move may not exist yet.")

function Base.show(io::IO, l::LazyLayer)
  printstyled(io, "LazyLayer(", color=:light_black)
  if l.layer == nothing
    printstyled(io, l.str, color=:magenta)
  else
    printstyled(io, l.layer, color=:cyan)
  end
  printstyled(io, ")", color=:light_black)
end

_big_show(io::IO, l::LazyLayer, indent::Int=0, name=nothing) = _layer_show(io, l, indent, name)
