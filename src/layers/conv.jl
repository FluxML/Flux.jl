
# pad dims of x with dims of y until ndims(x) == ndims(y)
_paddims(x::Tuple, y::Tuple) = (x..., y[(end - (length(y) - length(x) - 1)):end]...)

expand(N, i::Tuple) = i
expand(N, i::Integer) = ntuple(_ -> i, N)

conv_reshape_bias(c) = conv_reshape_bias(c.bias, c.stride)
conv_reshape_bias(@nospecialize(bias), _) = bias
conv_reshape_bias(bias::AbstractVector, stride) = reshape(bias, map(_->1, stride)..., :, 1)

# Non-zero padding modes borrow the border-filling routines from NNlib.
# `:zeros` is handled natively by the convolution kernels (no pre-padding).
const _PAD_MODES = (:zeros, :circular, :reflect, :replicate, :symmetric)

# Without `repr` in the `Symbol` method: inferring it costs ~1 s on the first `Conv`,
# even when nothing is thrown (#2780).
function _check_pad_mode(pad_mode::Symbol)
  pad_mode in _PAD_MODES || throw(ArgumentError(
    lazy"Unsupported pad_mode :$(pad_mode). Supported modes are $(_PAD_MODES)."))
  return pad_mode
end
_check_pad_mode(pad_mode) =
  throw(ArgumentError(lazy"pad_mode must be a Symbol, got $(repr(pad_mode))."))
ChainRulesCore.@non_differentiable _check_pad_mode(::Any)

# Pad the spatial dimensions of `x` according to `pad_mode` (identity for `:zeros`,
# whose padding is applied by the convolution itself). `pad` is either an `N`-tuple
# `(p1, …, pN)` of symmetric per-dimension padding or a `2N`-tuple `(l1, r1, …, lN, rN)`
# covering the first `N = ndims(x)-2` dimensions.
# Dispatches on the mode, which is part of the layer's type, since Zygote doesn't infer
# which side of a branch is taken (#2926).
apply_pad(::Val{:zeros}, pad, x::AbstractArray) = x
apply_pad(::Val{:circular}, pad, x::AbstractArray) = _apply_pad(pad_circular, pad, x)
apply_pad(::Val{:reflect}, pad, x::AbstractArray) = _apply_pad(pad_reflect, pad, x)
apply_pad(::Val{:replicate}, pad, x::AbstractArray) = _apply_pad(pad_repeat, pad, x)
apply_pad(::Val{:symmetric}, pad, x::AbstractArray) = _apply_pad(pad_symmetric, pad, x)

function _apply_pad(padfun, pad, x::AbstractArray)
  dims = _pad_dims(x)
  return padfun(x, _expand_pad(pad, dims); dims)
end

# Expand an `N`-tuple of symmetric per-dimension padding `(p1, …, pN)` to the
# `2N`-tuple `(p1, p1, …, pN, pN)` expected by NNlib's `pad_*` functions.
_expand_pad(pad::NTuple{1, Integer}, ::Int) = (pad[1], pad[1])
_expand_pad(pad::NTuple{N, Integer}, ::NTuple{N, Int}) where {N} = _double_tuple(pad)
_expand_pad(pad::Tuple, _) = pad
_double_tuple(::Tuple{}) = ()
_double_tuple(t::Tuple) = (first(t), first(t), _double_tuple(Base.tail(t))...)
ChainRulesCore.@non_differentiable _expand_pad(::Any, ::Any)

# NNlib's `NTuple{2,Int}` pad methods (single spatial dim) take `dims::Int`,
# while the multi-dim methods take a tuple of dims.
_pad_dims(x::AbstractArray) = ndims(x) == 3 ? 1 : ntuple(identity, ndims(x) - 2)

# Padding handed to the convolution kernel: the stored amount for `:zeros`,
# and none otherwise (the input has already been padded by `apply_pad`).
_kernel_pad(::Val{:zeros}, pad) = pad
_kernel_pad(::Val, pad) = map(_ -> 0, pad)

calc_padding(lt, pad, k::NTuple{N,T}, dilation, stride) where {T,N} = expand(Val(2*N), pad)
# Route symbolic padding through `Val` so each mode gets its own specialized method.
calc_padding(lt, pad::Symbol, k::NTuple{N,T}, dilation, stride) where {N,T} =
  calc_padding(lt, Val(pad), k, dilation, stride)
calc_padding(lt, ::Val{P}, k::NTuple{N,T}, dilation, stride) where {P,N,T} =
  throw(ArgumentError("Unsupported padding $(repr(P)). The only symbolic padding is `:same`."))
function calc_padding(lt, ::Val{:same}, k::NTuple{N,T}, dilation, stride) where {N,T}
  #Ref: "A guide to convolution arithmetic for deep learning" https://arxiv.org/abs/1603.07285

  # Effective kernel size, including dilation
  k_eff = @. k + (k - 1) * (dilation - 1)
  # How much total padding needs to be applied?
  pad_amt = @. k_eff - 1
  # When the amount is odd, put the extra element on the right/bottom (larger index),
  # matching PyTorch/TensorFlow and keeping `Conv`/`ConvTranspose` mutually adjoint (#2431).
  return Tuple(mapfoldl(i -> [fld(i, 2), cld(i,2)], vcat, pad_amt))
end

"""
    Conv(filter, in => out, σ = identity;
         stride = 1, pad = 0, pad_mode = :zeros, dilation = 1, groups = 1, [bias, init])
    Conv(weight, [bias, activation; stride, pad, pad_mode, dilation])

Standard convolutional layer. `filter` is a tuple of integers
specifying the size of the convolutional kernel;
`in` and `out` specify the number of input and output channels.

Image data should be stored in WHCN order (width, height, channels, batch).
In other words, a 100×100 RGB image would be a `100×100×3×1` array,
and a batch of 50 would be a `100×100×3×50` array.
This has `N = 2` spatial dimensions, and needs a kernel size like `(5,5)`,
a 2-tuple of integers.

To take convolutions along `N` feature dimensions, this layer expects as input an array
with `ndims(x) == N+2`, where `size(x, N+1) == in` is the number of input channels,
and `size(x, ndims(x))` is (as always) the number of observations in a batch.
Then:
* `filter` should be a tuple of `N` integers.
* Keywords `stride` and `dilation` should each be either single integer,
  or a tuple with `N` integers.
* Keyword `pad` specifies the number of elements added to the borders of the data array. It can be
  - a single integer for equal padding all around,
  - a tuple of `N` integers, to apply the same padding at begin/end of each spatial dimension,
  - a tuple of `2*N` integers, for asymmetric padding, or
  - the symbol `:same`, to calculate padding such that the output and input sizes agree
    (`size(output,d) == ceil(size(x,d) / stride)` for each spatial dimension).
* Keyword `pad_mode` controls how the border elements are filled. One of
  `:zeros` (default), `:circular`, `:reflect`, `:replicate`, or `:symmetric`.
  See [`NNlib.pad_circular`](@ref) and friends for the meaning of each mode.
* Keyword `groups` is expected to be an `Int`. It specifies the number of groups
  to divide a convolution into.

Keywords to control initialization of the layer:
* `init` - Function used to generate initial weights. Defaults to `glorot_uniform`.
* `bias` - The initial bias vector is all zero by default. Trainable bias can be disabled entirely
  by setting this to `false`, or another vector can be provided such as `bias = randn(Float32, out)`.

The second form of the constructor allows you to pass in a pre-constructed weight matrix
and bias vector. This is useful when you want to initialize the weights yourself.

See also [`ConvTranspose`](@ref), [`DepthwiseConv`](@ref), [`CrossCor`](@ref).

# Examples

```jldoctest
julia> xs = rand(Float32, 100, 100, 3, 50); # a batch of 50 RGB images

julia> layer = Conv((5,5), 3 => 7, relu; bias = false)
Conv((5, 5), 3 => 7, relu, bias=false)  # 525 parameters

julia> layer(xs) |> size
(96, 96, 7, 50)

julia> Conv((5,5), 3 => 7; stride = 2)(xs) |> size
(48, 48, 7, 50)

julia> Conv((5,5), 3 => 7; stride = 2, pad = :same)(xs) |> size
(50, 50, 7, 50)

julia> Conv((1,1), 3 => 7; pad = (20,10,0,0))(xs) |> size
(130, 100, 7, 50)

julia> Conv((5,5), 3 => 7; stride = 2, dilation = 4)(xs) |> size
(42, 42, 7, 50)
```

```jldoctest
julia> weight = rand(Float32, 3, 4, 5);

julia> bias = zeros(Float32, 5);

julia> layer = Conv(weight, bias, sigmoid)  # expects 1 spatial dimension
Conv((3,), 4 => 5, σ)  # 65 parameters

julia> layer(randn(Float32, 100, 4, 64)) |> size
(98, 5, 64)

julia> Flux.trainables(layer) |> length
2
```
"""
struct Conv{N,M,F,A,V,P}
  σ::F
  weight::A
  bias::V
  stride::NTuple{N,Int}
  pad::NTuple{M,Int}
  dilation::NTuple{N,Int}
  groups::Int
  pad_mode::Symbol  # always equal to P

  function Conv(σ::F, weight::A, bias::V, stride::NTuple{N,Int}, pad::NTuple{M,Int},
                dilation::NTuple{N,Int}, groups::Int, pad_mode) where {N,M,F,A,V}
    P = _check_pad_mode(pad_mode)
    return new{N,M,F,A,V,P}(σ, weight, bias, stride, pad, dilation, groups, P)
  end
end

_pad_mode(::Conv{N,M,F,A,V,P}) where {N,M,F,A,V,P} = Val(P)

function Conv(w::AbstractArray{T,N}, b = true, σ = identity;
              stride = 1, pad = 0, dilation = 1, groups = 1, pad_mode = :zeros) where {T,N}

  @assert size(w, N) % groups == 0 "Output channel dimension must be divisible by groups."
  stride = expand(Val(N-2), stride)
  dilation = expand(Val(N-2), dilation)
  pad = calc_padding(Conv, pad, size(w)[1:N-2], dilation, stride)
  bias = create_bias(w, b, size(w, N))
  return Conv(σ, w, bias, stride, pad, dilation, groups, pad_mode)
end

function Conv(k::NTuple{N,Integer}, ch::Pair{<:Integer,<:Integer}, σ = identity;
            init = glorot_uniform, stride = 1, pad = 0, dilation = 1, groups = 1,
            bias = true, pad_mode = :zeros) where N

  weight = convfilter(k, ch; init, groups)
  Conv(weight, bias, σ; stride, pad, dilation, groups, pad_mode)
end

"""
    convfilter(filter::Tuple, in => out[; init = glorot_uniform])

Constructs a standard convolutional weight matrix with given `filter` and
channels from `in` to `out`.

Accepts the keyword `init` (default: `glorot_uniform`) to control the sampling
distribution.

This is internally used by the [`Conv`](@ref) layer.
"""
function convfilter(filter::NTuple{N,Integer}, ch::Pair{<:Integer,<:Integer};
          init = glorot_uniform, groups = 1) where N
  cin, cout = ch
  @assert cin % groups == 0 "Input channel dimension must be divisible by groups."
  @assert cout % groups == 0 "Output channel dimension must be divisible by groups."
  shape = (filter..., cin ÷ groups, cout)
  weight = _sizecheck(init, shape...)
  weight
end

@layer Conv

conv_dims(c::Conv, x::AbstractArray) =
  DenseConvDims(x, c.weight; stride = c.stride, padding = _kernel_pad(_pad_mode(c), c.pad),
                dilation = c.dilation, groups = c.groups)

ChainRulesCore.@non_differentiable conv_dims(::Any, ::Any)

function (c::Conv)(x::AbstractArray)
  _conv_size_check(c, x)
  xT = _match_eltype(c, x)
  xp = apply_pad(_pad_mode(c), c.pad, xT)
  cdims = conv_dims(c, xp)
  return NNlib.bias_act!(c.σ, conv(xp, c.weight, cdims), conv_reshape_bias(c))
end

_channels_in(l::Conv) = size(l.weight, ndims(l.weight)-1) * l.groups
_channels_out(l::Conv) = size(l.weight, ndims(l.weight))

function Base.show(io::IO, l::Conv)
  print(io, "Conv(", size(l.weight)[1:ndims(l.weight)-2])
  print(io, ", ", _channels_in(l), " => ", _channels_out(l))
  _print_conv_opt(io, l)
  print(io, ")")
end

function _print_conv_opt(io::IO, l)
  l.σ == identity || print(io, ", ", l.σ)
  all(==(0), l.pad) || print(io, ", pad=", _maybetuple_string(l.pad))
  if hasproperty(l, :pad_mode)
    (l.pad_mode === :zeros) || print(io, ", pad_mode=:", l.pad_mode)
  end
  all(==(1), l.stride) || print(io, ", stride=", _maybetuple_string(l.stride))
  all(==(1), l.dilation) || print(io, ", dilation=", _maybetuple_string(l.dilation))
  if hasproperty(l, :groups)
    (l.groups == 1) || print(io, ", groups=", l.groups)
  end
  (l.bias === false) && print(io, ", bias=false")
end

"""
    ConvTranspose(filter, in => out, σ=identity; stride=1, pad=0, outpad=0, dilation=1, [bias, init])
    ConvTranspose(weight, [bias, activation; stride, pad, outpad, dilation])

Standard convolutional transpose layer. `filter` is a tuple of integers
specifying the size of the convolutional kernel, while
`in` and `out` specify the number of input and output channels.

Note that `pad=:same` here tries to ensure `size(output,d) == size(x,d) * stride`.

To conserve [`Conv`](@ref) inversability when `stride > 1`, `outpad` can be used to increase the size
of the output in the desired dimensions. Whereas `pad` is used to zero-pad the input,
`outpad` only affects the output shape.

Parameters are controlled by additional keywords, with defaults
`init=glorot_uniform` and `bias=true`.

The second form of the constructor allows you to pass in a pre-constructed weight matrix
and bias vector. This is useful when you want to initialize the weights yourself.

See also [`Conv`](@ref) for more detailed description of keywords.

# Examples
```jldoctest
julia> xs = rand(Float32, 100, 100, 3, 50);  # a batch of 50 RGB images

julia> layer = ConvTranspose((5,5), 3 => 7, relu)
ConvTranspose((5, 5), 3 => 7, relu)  # 532 parameters

julia> layer(xs) |> size
(104, 104, 7, 50)

julia> ConvTranspose((5,5), 3 => 7, stride=2)(xs) |> size
(203, 203, 7, 50)

julia> ConvTranspose((5,5), 3 => 7, stride=2, outpad=1)(xs) |> size
(204, 204, 7, 50)

julia> ConvTranspose((5,5), 3 => 7, stride=3, pad=:same)(xs) |> size
(300, 300, 7, 50)
```

```jldoctest
julia> weight = rand(Float32, 3, 4, 5);

julia> bias = zeros(Float32, 4);

julia> layer = ConvTranspose(weight, bias, sigmoid)
ConvTranspose((3,), 5 => 4, σ)  # 64 parameters

julia> layer(randn(Float32, 100, 5, 64)) |> size  # transposed convolution will increase the dimension size (upsampling)
(102, 4, 64)

julia> Flux.trainables(layer) |> length
2
```
"""
struct ConvTranspose{N,M,F,A,V}
  σ::F
  weight::A
  bias::V
  stride::NTuple{N,Int}
  pad::NTuple{M,Int}
  outpad::NTuple{N,Int}
  dilation::NTuple{N,Int}
  groups::Int
end

_channels_in(l::ConvTranspose)  = size(l.weight)[end]
_channels_out(l::ConvTranspose) = size(l.weight)[end-1]*l.groups

function ConvTranspose(w::AbstractArray{T,N}, bias = true, σ = identity;
                      stride = 1, pad = 0, outpad = 0, dilation = 1, groups = 1) where {T,N}
  stride = expand(Val(N-2), stride)
  dilation = expand(Val(N-2), dilation)
  pad = calc_padding(ConvTranspose, pad, size(w)[1:N-2], dilation, stride)
  b = create_bias(w, bias, size(w, N-1) * groups)
  outpad = expand(Val(N-2), outpad)
  return ConvTranspose(σ, w, b, stride, pad, outpad, dilation, groups)
end

function ConvTranspose(k::NTuple{N,Integer}, ch::Pair{<:Integer,<:Integer}, σ = identity;
                      init = glorot_uniform, stride = 1, pad = 0, outpad = 0, dilation = 1,
                      groups = 1,
                      bias = true,
                      ) where N

  weight = convfilter(k, reverse(ch); init, groups)                    
  ConvTranspose(weight, bias, σ; stride, pad, outpad, dilation, groups)
end

@layer ConvTranspose

function conv_transpose_dims(c::ConvTranspose, x::AbstractArray)
  # Calculate combined pad in each dimension
  nd = ndims(x) - 2
  if length(c.pad) == nd
    # Handle symmetric non-constant padding
    combined_pad = ntuple(i -> 2 * c.pad[i], nd)
  else
    combined_pad = ntuple(i -> c.pad[2i-1] + c.pad[2i], nd)
  end

  # Calculate size of "input", from ∇conv_data()'s perspective...
  calc_dim(xsz, wsz, stride, dilation, pad, outpad) = (xsz - 1) * stride + 1 + (wsz - 1) * dilation - pad + outpad
  I = map(calc_dim, size(x)[1:end-2], size(c.weight)[1:end-2], c.stride, c.dilation, combined_pad, c.outpad)
  C_in = size(c.weight)[end-1] * c.groups
  batch_size = size(x)[end]

  # Create DenseConvDims() that looks like the corresponding conv()
  w_size = size(c.weight)
  return DenseConvDims((I..., C_in, batch_size), w_size;
                      stride=c.stride,
                      padding=c.pad,
                      dilation=c.dilation,
                      groups=c.groups,
  )
end

ChainRulesCore.@non_differentiable conv_transpose_dims(::Any, ::Any)

function (c::ConvTranspose)(x::AbstractArray)
  _conv_size_check(c, x)
  cdims = conv_transpose_dims(c, x)
  xT = _match_eltype(c, x)
  NNlib.bias_act!(c.σ, ∇conv_data(xT, c.weight, cdims), conv_reshape_bias(c))
end

function Base.show(io::IO, l::ConvTranspose)
  print(io, "ConvTranspose(", size(l.weight)[1:ndims(l.weight)-2])
  print(io, ", ", _channels_in(l), " => ", _channels_out(l))
  _print_conv_opt(io, l)
  all(==(0), l.outpad) || print(io, ", outpad=", l.outpad)
  print(io, ")")
end

function calc_padding(::Type{ConvTranspose}, ::Val{:same}, k::NTuple{N,T}, dilation, stride) where {N,T}
  # The output size is `(n - 1) * stride + k_eff - pad_amt`, which is `n * stride`
  # when the total padding is `k_eff - stride`, with `k_eff` the dilated kernel size.
  k_eff = @. k + (k - 1) * (dilation - 1)
  pad_amt = @. k_eff - stride
  return Tuple(mapfoldl(i -> [fld(i, 2), cld(i,2)], vcat, pad_amt))
end

"""
    DepthwiseConv(filter, in => out, σ=identity; stride=1, pad=0, dilation=1, [bias, init])
    DepthwiseConv(weight::AbstractArray, [bias, activation; stride, pad, dilation])
    
Return a depthwise convolutional layer, that is a [`Conv`](@ref) layer with number of
groups equal to the number of input channels.

A `weight` array has size `(filter..., in, multiplier)`, with `weight[.., c, m]` the `m`-th
filter of input channel `c`, which gives output channel `(c-1) * multiplier + m`.

See [`Conv`](@ref) for a description of the arguments.

# Examples

```jldoctest
julia> xs = rand(Float32, 100, 100, 3, 50);  # a batch of 50 RGB images

julia> layer = DepthwiseConv((5,5), 3 => 6, relu; bias=false)
Conv((5, 5), 3 => 6, relu, groups=3, bias=false)  # 150 parameters 

julia> layer(xs) |> size
(96, 96, 6, 50)

julia> DepthwiseConv((5, 5), 3 => 9, stride=2, pad=2)(xs) |> size
(50, 50, 9, 50)
```
"""
function DepthwiseConv(k::NTuple{<:Any,Integer}, ch::Pair{<:Integer,<:Integer}, σ = identity;
            stride = 1, pad = 0, dilation = 1, bias = true, init = glorot_uniform, pad_mode = :zeros)
  Conv(k, ch, σ; groups=ch.first, stride, pad, dilation, bias, init, pad_mode)
end

function DepthwiseConv(w::AbstractArray{T,N}, bias = true, σ = identity;
                  stride = 1, pad = 0, dilation = 1, pad_mode = :zeros) where {T,N}
  # `w[.., c, m]` is filter `m` of input channel `c`. With `groups = in`, output channel
  # `(c-1) * multiplier + m` is the one that sees input channel `c`, so put `m` first.
  w1 = size(w, N) == 1 ? w : permutedims(w, (ntuple(identity, N-2)..., N, N-1))
  w2 = reshape(w1, size(w)[1:end-2]..., 1, :)
  Conv(w2, bias, σ; groups = size(w)[end-1], stride, pad, dilation, pad_mode)
end


"""
    CrossCor(filter, in => out, σ=identity; stride=1, pad=0, dilation=1, [bias, init])
    CrossCor(weight::AbstractArray, [bias, activation; stride, pad, dilation])

Standard cross correlation layer. `filter` is a tuple of integers
specifying the size of the convolutional kernel;
`in` and `out` specify the number of input and output channels.

Parameters are controlled by additional keywords, with defaults
`init=glorot_uniform` and `bias=true`.

The second form of the constructor allows you to pass in a pre-constructed weight matrix
and bias vector. This is useful when you want to initialize the weights yourself

See also [`Conv`](@ref) for more detailed description of keywords.

# Examples

```jldoctest
julia> xs = rand(Float32, 100, 100, 3, 50);  # a batch of 50 RGB images

julia> layer = CrossCor((5,5), 3 => 6, relu; bias=false)
CrossCor((5, 5), 3 => 6, relu, bias=false)  # 450 parameters

julia> layer(xs) |> size
(96, 96, 6, 50)

julia> CrossCor((5,5), 3 => 7, stride=3, pad=(2,0))(xs) |> size
(34, 32, 7, 50)
```

```jldoctest
julia> weight = rand(Float32, 3, 4, 5);

julia> bias = zeros(Float32, 5);

julia> layer = CrossCor(weight, bias, relu)
CrossCor((3,), 4 => 5, relu)  # 65 parameters

julia> layer(randn(Float32, 100, 4, 64)) |> size
(98, 5, 64)
```
"""
struct CrossCor{N,M,F,A,V,P}
  σ::F
  weight::A
  bias::V
  stride::NTuple{N,Int}
  pad::NTuple{M,Int}
  dilation::NTuple{N,Int}
  pad_mode::Symbol  # always equal to P

  function CrossCor(σ::F, weight::A, bias::V, stride::NTuple{N,Int}, pad::NTuple{M,Int},
                    dilation::NTuple{N,Int}, pad_mode) where {N,M,F,A,V}
    P = _check_pad_mode(pad_mode)
    return new{N,M,F,A,V,P}(σ, weight, bias, stride, pad, dilation, P)
  end
end

_pad_mode(::CrossCor{N,M,F,A,V,P}) where {N,M,F,A,V,P} = Val(P)
ChainRulesCore.@non_differentiable _pad_mode(::Any)

_channels_in(l::CrossCor) = size(l.weight, ndims(l.weight)-1)

function CrossCor(w::AbstractArray{T,N}, bias = true, σ = identity;
                  stride = 1, pad = 0, dilation = 1, pad_mode = :zeros) where {T,N}
  stride = expand(Val(N-2), stride)
  dilation = expand(Val(N-2), dilation)
  pad = calc_padding(CrossCor, pad, size(w)[1:N-2], dilation, stride)
  b = create_bias(w, bias, size(w, N))
  return CrossCor(σ, w, b, stride, pad, dilation, pad_mode)
end

function CrossCor(k::NTuple{N,Integer}, ch::Pair{<:Integer,<:Integer}, σ = identity;
                  init = glorot_uniform, stride = 1, pad = 0, dilation = 1,
                  bias = true, pad_mode = :zeros) where N

  weight = convfilter(k, ch, init = init)
  return CrossCor(weight, bias, σ; stride, pad, dilation, pad_mode)
end

@layer CrossCor

function crosscor(x, w, ddims::DenseConvDims)
  ddims = DenseConvDims(ddims, F=true)
  return conv(x, w, ddims)
end

crosscor_dims(c::CrossCor, x::AbstractArray) =
  DenseConvDims(x, c.weight; stride = c.stride, padding = _kernel_pad(_pad_mode(c), c.pad),
                dilation = c.dilation)

ChainRulesCore.@non_differentiable crosscor_dims(::Any, ::Any)

function (c::CrossCor)(x::AbstractArray)
  _conv_size_check(c, x)
  xT = _match_eltype(c, x)
  xp = apply_pad(_pad_mode(c), c.pad, xT)
  cdims = crosscor_dims(c, xp)
  return NNlib.bias_act!(c.σ, crosscor(xp, c.weight, cdims), conv_reshape_bias(c))
end

function Base.show(io::IO, l::CrossCor)
  print(io, "CrossCor(", size(l.weight)[1:ndims(l.weight)-2])
  print(io, ", ", size(l.weight, ndims(l.weight)-1), " => ", size(l.weight, ndims(l.weight)))
  _print_conv_opt(io, l)
  print(io, ")")
end

function _conv_size_check(layer, x::AbstractArray)
  ndims(x) == ndims(layer.weight) || throw(DimensionMismatch(LazyString("layer ", layer,
    " expects ndims(input) == ", ndims(layer.weight), ", but got ", summary(x))))
  d = ndims(x)-1
  n = _channels_in(layer)
  size(x,d) == n || throw(DimensionMismatch(LazyString("layer ", layer,
    lazy" expects size(input, $d) == $n, but got ", summary(x))))
end
ChainRulesCore.@non_differentiable _conv_size_check(::Any, ::Any)

"""
    _sizecheck(f, sz::Integer...)

Ensures that the output of `f(sz...)` has the expected shape `sz`.

Constructs a tensor using the function `f` with the given size `sz` and verifies that its shape matches `sz`.  
If the shape does not match, a `DimensionMismatch` error is thrown.

This is internally used to validate weight initialization functions.
"""
function _sizecheck(f, sz::Integer...)
  W = f(sz...)
  size(W) == sz || throw(DimensionMismatch(
      lazy"Weight shape mismatch: expected $(sz), got $(size(W))",
  ))
  W
end

"""
    AdaptiveMaxPool(out::NTuple)

Adaptive max pooling layer. Calculates the necessary window size
such that its output has `size(y)[1:N] == out`.

Expects as input an array with `ndims(x) == N+2`, i.e. channel and
batch dimensions, after the `N` feature dimensions, where `N = length(out)`.

See also [`MaxPool`](@ref), [`AdaptiveMeanPool`](@ref).

# Examples
```jldoctest
julia> xs = rand(Float32, 100, 100, 3, 50);  # batch of 50 RGB images

julia> AdaptiveMaxPool((25, 25))(xs) |> size
(25, 25, 3, 50)

julia> MaxPool((4,4))(xs) ≈ AdaptiveMaxPool((25, 25))(xs)
true
```
"""
struct AdaptiveMaxPool{S, O}
  out::NTuple{O, Int}
  function AdaptiveMaxPool(out::NTuple{O, Int}) where O
    _adaptive_pool_out_check(AdaptiveMaxPool, out)
    return new{O + 2, O}(out)
  end
end

function (a::AdaptiveMaxPool)(x::AbstractArray)
  _pool_size_check(a, a.out, x)
  insize = size(x)[1:end-2]
  outsize = a.out
  _adaptive_pool_size_check(a, insize)
  stride = insize .÷ outsize
  k = insize .- (outsize .- 1) .* stride
  pad = 0
  pdims = PoolDims(x, k; padding=pad, stride=stride)
  return maxpool(x, pdims)
end

function Base.show(io::IO, a::AdaptiveMaxPool)
  print(io, "AdaptiveMaxPool(", a.out, ")")
end

"""
    AdaptiveMeanPool(out::NTuple)

Adaptive mean pooling layer. Calculates the necessary window size
such that its output has `size(y)[1:N] == out`.

Expects as input an array with `ndims(x) == N+2`, i.e. channel and
batch dimensions, after the `N` feature dimensions, where `N = length(out)`.

See also [`MaxPool`](@ref), [`AdaptiveMaxPool`](@ref).

# Examples
```jldoctest
julia> xs = rand(Float32, 100, 100, 3, 50);  # batch of 50 RGB images

julia> AdaptiveMeanPool((25, 25))(xs) |> size
(25, 25, 3, 50)

julia> MeanPool((4,4))(xs) ≈ AdaptiveMeanPool((25, 25))(xs)
true
```
"""
struct AdaptiveMeanPool{S, O}
  out::NTuple{O, Int}
  function AdaptiveMeanPool(out::NTuple{O, Int}) where O
    _adaptive_pool_out_check(AdaptiveMeanPool, out)
    return new{O + 2, O}(out)
  end
end

function (a::AdaptiveMeanPool)(x::AbstractArray)
  _pool_size_check(a, a.out, x)
  insize = size(x)[1:end-2]
  outsize = a.out
  _adaptive_pool_size_check(a, insize)
  stride = insize .÷ outsize
  k = insize .- (outsize .- 1) .* stride
  pad = 0
  pdims = PoolDims(x, k; padding=pad, stride=stride)
  return meanpool(x, pdims)
end

function Base.show(io::IO, a::AdaptiveMeanPool)
  print(io, "AdaptiveMeanPool(", a.out, ")")
end

"""
    GlobalMaxPool()

Global max pooling layer.

Transforms (w,h,c,b)-shaped input into (1,1,c,b)-shaped output,
by performing max pooling on the complete (w,h)-shaped feature maps.

See also [`MaxPool`](@ref), [`GlobalMeanPool`](@ref).

```jldoctest
julia> xs = rand(Float32, 100, 100, 3, 50);

julia> m = Chain(Conv((3,3), 3 => 7), GlobalMaxPool());

julia> m(xs) |> size
(1, 1, 7, 50)

julia> GlobalMaxPool()(rand(3,5,7)) |> size  # preserves 2 dimensions
(1, 5, 7)
```
"""
struct GlobalMaxPool end

function (g::GlobalMaxPool)(x)
  # Input size
  x_size = size(x)
  # Kernel size
  k = x_size[1:end-2]
  # Pooling dimensions
  pdims = PoolDims(x, k)

  return maxpool(x, pdims)
end

function Base.show(io::IO, g::GlobalMaxPool)
  print(io, "GlobalMaxPool()")
end

"""
    GlobalMeanPool()

Global mean pooling layer.

Transforms (w,h,c,b)-shaped input into (1,1,c,b)-shaped output,
by performing mean pooling on the complete (w,h)-shaped feature maps.

```jldoctest
julia> xs = rand(Float32, 100, 100, 3, 50);

julia> m = Chain(Conv((3,3), 3 => 7), GlobalMeanPool());

julia> m(xs) |> size
(1, 1, 7, 50)
```
"""
struct GlobalMeanPool end

function (g::GlobalMeanPool)(x)
  # Input size
  x_size = size(x)
  # Kernel size
  k = x_size[1:end-2]
  # Pooling dimensions
  pdims = PoolDims(x, k)

  return meanpool(x, pdims)
end

function Base.show(io::IO, g::GlobalMeanPool)
  print(io, "GlobalMeanPool()")
end

"""
    MaxPool(window::NTuple; pad=0, stride=window)

Max pooling layer, which replaces all pixels in a block of
size `window` with one.

Expects as input an array with `ndims(x) == N+2`, i.e. channel and
batch dimensions, after the `N` feature dimensions, where `N = length(window)`.

By default the window size is also the stride in each dimension.
The keyword `pad` accepts the same options as for the `Conv` layer,
including `:same`.

See also [`Conv`](@ref), [`MeanPool`](@ref), [`AdaptiveMaxPool`](@ref), [`GlobalMaxPool`](@ref).

# Examples

```jldoctest
julia> xs = rand(Float32, 100, 100, 3, 50);  # batch of 50 RGB images

julia> m = Chain(Conv((5, 5), 3 => 7, pad=:same), MaxPool((5, 5), pad=:same))
Chain(
  Conv((5, 5), 3 => 7, pad=2),          # 532 parameters
  MaxPool((5, 5), pad=2),
)

julia> m[1](xs) |> size
(100, 100, 7, 50)

julia> m(xs) |> size
(20, 20, 7, 50)

julia> layer = MaxPool((5,), pad=2, stride=(3,))  # one-dimensional window
MaxPool((5,), pad=2, stride=3)

julia> layer(rand(Float32, 100, 7, 50)) |> size
(34, 7, 50)
```
"""
struct MaxPool{N,M}
  k::NTuple{N,Int}
  pad::NTuple{M,Int}
  stride::NTuple{N,Int}
end

function MaxPool(k::NTuple{N,Integer}; pad = 0, stride = k) where N
  stride = expand(Val(N), stride)
  pad = calc_padding(MaxPool, pad, k, 1, stride)
  return MaxPool(k, pad, stride)
end

function (m::MaxPool)(x)
  _pool_size_check(m, m.k, x)
  pdims = PoolDims(x, m.k; padding=m.pad, stride=m.stride)
  return maxpool(x, pdims)
end

function Base.show(io::IO, m::MaxPool)
  print(io, "MaxPool(", m.k)
  all(==(0), m.pad) || print(io, ", pad=", _maybetuple_string(m.pad))
  m.stride == m.k || print(io, ", stride=", _maybetuple_string(m.stride))
  print(io, ")")
end

_maybetuple_string(pad) = string(pad)
_maybetuple_string(pad::Tuple) = all(==(pad[1]), pad) ? string(pad[1])  : string(pad)

"""
    MeanPool(window::NTuple; pad=0, stride=window)

Mean pooling layer, averaging all pixels in a block of size `window`.

Expects as input an array with `ndims(x) == N+2`, i.e. channel and
batch dimensions, after the `N` feature dimensions, where `N = length(window)`.

By default the window size is also the stride in each dimension.
The keyword `pad` accepts the same options as for the `Conv` layer,
including `:same`.

See also [`Conv`](@ref), [`MaxPool`](@ref), [`AdaptiveMeanPool`](@ref).

# Examples

```jldoctest
julia> xs = rand(Float32, 100, 100, 3, 50);

julia> m = Chain(Conv((5,5), 3 => 7), MeanPool((5,5), pad=:same))
Chain(
  Conv((5, 5), 3 => 7),                 # 532 parameters
  MeanPool((5, 5), pad=2),
)

julia> m[1](xs) |> size
(96, 96, 7, 50)

julia> m(xs) |> size
(20, 20, 7, 50)
```
"""
struct MeanPool{N,M}
  k::NTuple{N,Int}
  pad::NTuple{M,Int}
  stride::NTuple{N,Int}
end

function MeanPool(k::NTuple{N,Integer}; pad = 0, stride = k) where N
  stride = expand(Val(N), stride)
  pad = calc_padding(MeanPool, pad, k, 1, stride)
  return MeanPool(k, pad, stride)
end

function (m::MeanPool)(x)
  _pool_size_check(m, m.k, x)
  pdims = PoolDims(x, m.k; padding=m.pad, stride=m.stride)
  return meanpool(x, pdims)
end

function Base.show(io::IO, m::MeanPool)
  print(io, "MeanPool(", m.k)
  all(==(0), m.pad) || print(io, ", pad=", _maybetuple_string(m.pad))
  m.stride == m.k || print(io, ", stride=", _maybetuple_string(m.stride))
  print(io, ")")
end

function _pool_size_check(layer, tup::Tuple, x::AbstractArray)
  N = length(tup) + 2
  ndims(x) == N || throw(DimensionMismatch(LazyString("layer ", layer,
    " expects ndims(input) == ", N, ", but got ", summary(x))))
end
ChainRulesCore.@non_differentiable _pool_size_check(::Any, ::Any)

function _adaptive_pool_out_check(layer, out::Tuple)
  all(>(0), out) || throw(ArgumentError(LazyString(layer,
    " requires strictly positive output dimensions, got ", out)))
end

function _adaptive_pool_size_check(layer, insize::Tuple)
  all(insize .>= layer.out) || throw(DimensionMismatch(LazyString("layer ", layer,
    " needs an input at least as large as its output size ", layer.out,
    " in each spatial dimension, but got spatial size ", insize)))
end
ChainRulesCore.@non_differentiable _adaptive_pool_size_check(::Any, ::Any)

