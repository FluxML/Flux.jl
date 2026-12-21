@nospecialize  # just for this file, for startup time

# This is called by @layer and returns an expression:
function _macro_big_show(ex)
  quote
    # Entry point:
    function Base.show(io::IO, m::MIME"text/plain", x::$ex)
      if get(io, :typeinfo, nothing) === nothing  # e.g. top level in REPL
        _big_show(io, x)
      elseif !get(io, :compact, false)  # e.g. printed inside a Vector, but not a Matrix
        _layer_show(io, x)
      else
        show(io, x)
      end
    end

    # Don't show Chain(Tuple(...)), always splat that. And ignore non-trainable buffers:
    Flux._show_children(x::$ex) = _flat_children(trainable(x))
  end
end

# This is called by @layer :named and returns an expression:
function _macro_named_show(ex)
    quote
        function Base.show(io::IO, m::MIME"text/plain", x::$ex)
            if get(io, :typeinfo, nothing) === nothing  # e.g. top level in REPL
                _big_show(io, x)
            elseif !get(io, :compact, false)  # e.g. printed inside a Vector, but not a Matrix
                _layer_show(io, x)
            else
                show(io, x)
            end
        end

        Flux._show_children(x::$ex) = Functors.children(x)
    end
end

function _big_show(io::IO, obj, indent::Int=0, name=nothing)
  children = _show_children(obj)
  if all(_show_leaflike, children)
    # This check may not be useful anymore: it tries to infer when to stop the recursion by looking for grandkids,
    # but once all layers use @layer, they stop the recursion by defining a method for _big_show.
    _layer_show(io, obj, indent, name)
  else
    pre, post = _show_pre_post(obj)
    println(io, " "^indent, isnothing(name) ? "" : "$name = ", pre)
    if obj isa Chain{<:NamedTuple} || obj isa NamedTuple
      # then we insert names -- can this be done more generically?
      for k in Base.keys(obj)
        _big_show(io, obj[k], indent+2, k)
      end
    elseif obj isa Parallel{<:Any, <:NamedTuple} || obj isa PairwiseFusion{<:Any, <:NamedTuple}
      _big_show(io, obj.connection, indent+2)
      for k in Base.keys(obj)
        _big_show(io, obj[k], indent+2, k)
      end
    elseif children isa NamedTuple
      for k in Base.keys(children)
        _big_show(io, children[k], indent+2, k)
      end
    else
      for c in children
        _big_show(io, c, indent+2)
      end
    end
    if indent == 0  # i.e. this is the outermost container
      print(io, rpad(post, 2))
      _big_finale(io, obj)
    else
      println(io, " "^indent, post, ",")
    end
  end
end

for Fix in (:Fix1, :Fix2)
  pre = string(Fix, "(")
  @eval function _big_show(io::IO, obj::Base.$Fix, indent::Int=0, name=nothing)
    println(io, " "^indent, isnothing(name) ? "" : "$name = ", $pre)
    _big_show(io, obj.f, indent+2)
    _big_show(io, obj.x, indent+2)
    println(io, " "^indent, ")", ",")
  end
end

_show_pre_post(obj) = string(nameof(typeof(obj)), "("), ")"
_show_pre_post(::AbstractVector) = "[", "]"
_show_pre_post(::NamedTuple) = "(;", ")"

_show_leaflike(x) = Functors.isleaf(x)  # mostly follow Functors, except for:

# note the covariance of tuple, using <:T causes warning or error
_show_leaflike(::Tuple{Vararg{Number}}) = true         # e.g. stride of Conv
_show_leaflike(::Tuple{Vararg{AbstractArray}}) = true  # e.g. parameters of LSTMcell
_show_leaflike(::Tuple{}) = true                       # e.g. empty tuple
_show_leaflike(::AbstractArray{<:Number}) = true       # e.g. transposed arrays

_show_children(x) = trainable(x)
# This used to have methods for Chain, Maxout, Parallel, PairwiseFusion. Now @layer instead
# writes a method to use this function. It flattens the Tuple within Chain etc.
# (The remaining special cases are for printing of layer names when a NamedTuple, above.)
function _flat_children(x)
    alpha = map(f -> getfield(x, f), fieldnames(typeof(x)))
    beta = map(y -> y isa Union{Tuple, NamedTuple} ? y : (y,), alpha)
    gamma = ((beta...)...,)
end

# This is called by @layer :noexpand, on layers which should be treated like Dense, and returns an expression:
function _macro_layer_show(ex)
  quote
    # Entry point:
    function Base.show(io::IO, m::MIME"text/plain", x::$ex)
      if !get(io, :compact, false)
        _layer_show(io, x)
      else
        show(io, x)
      end
    end

    # Exit from _big_show recursion:
    Flux._big_show(io::IO, obj::$ex, indent::Int=0, name=nothing) = _layer_show(io, obj, indent, name)
  end
end

function _layer_show(io::IO, layer, indent::Int=0, name=nothing)
  _str = isnothing(name) ? "" : "$name = "
  str = _str * _layer_string(io, layer)
  print(io, " "^indent, str, indent==0 ? "" : ",")
  ps = trainables(layer)
  if !isempty(ps)
    print(io, " "^max(2, (indent==0 ? 20 : 39) - indent - length(str)))
    npars = sum(length, ps; init=0)
    printstyled(io, "# ", underscorise(npars), " parameters"; color=:light_black)
    nonparam = last(_childarray_stats(layer)) - npars
    if nonparam > 0
      printstyled(io, ", plus ", underscorise(nonparam), indent==0 ? " non-trainable" : ""; color=:light_black)
    end
    _nan_show(io, ps)
  end
  indent==0 || println(io)
end

_layer_string(io::IO, layer) = sprint(show, layer, context=io)
# _layer_string(::IO, a::AbstractArray) = summary(layer)  # sometimes too long e.g. CuArray
function _layer_string(::IO, a::AbstractArray)
  full = string(typeof(a))
  comma = findfirst(',', full)
  short = isnothing(comma) ? full : full[1:comma] * "...}"
  Base.dims2string(size(a)) * " " * short
end

function _big_finale(io::IO, m)
  ps = trainables(m)
  if length(ps) > 2
    npars = sum(length, ps; init=0)
    pars = underscorise(npars)
    bytes = Base.format_bytes(Base.summarysize(m))
    narrays, nvalues = _childarray_stats(m)
    noncnt = narrays - length(ps)
    if noncnt > 0
      nonparam = underscorise(nvalues - npars)
      printstyled(io, " "^08, "# Total: ", length(ps), " trainable arrays, "; color=:light_black)
      println(io, pars, " parameters,")
      printstyled(io, " "^10, "# plus ", noncnt, " non-trainable, ", nonparam, " parameters, summarysize "; color=:light_black)
      print(io, bytes, ".")
    else
      printstyled(io, " "^18, "# Total: ", length(ps), " arrays, "; color=:light_black)
      print(io, pars, " parameters, ", bytes, ".")
    end
  end
end

# Match trainables' handling of tied weights, but include non-trainable arrays too.
# fcollect visits shared leaves once. Counting only leaves skips wrappers such as Adjoint.
function _childarray_stats(x)
  narrays = nvalues = 0
  for a in Functors.fcollect(x)
    if a isa AbstractArray{<:Number} && Functors.isleaf(a)
      narrays += 1
      nvalues += length(a)
    end
  end
  return narrays, nvalues
end

# utility functions

underscorise(n::Integer) =
  join(reverse(join.(reverse.(Iterators.partition(digits(n), 3)))), '_')

function _nan_show(io::IO, x)
  if !isempty(x) && _all(iszero, x)
    printstyled(io, "  (all zero)", color=:cyan)
  elseif _any(isnan, x)
    printstyled(io, "  (some NaN)", color=:red)
  elseif _any(isinf, x)
    printstyled(io, "  (some Inf)", color=:red)
  end
end

@specialize  # un-does @nospecialze at the top of this file

_any(f, xs::AbstractArray{<:Number}) = any(f, xs)
# _any(f, xs::Union{Tuple,NamedTuple,Zygote.Params}) = any(x -> _any(f, x), xs)
_any(f, xs) = any(x -> _any(f, x), xs)
_any(f, x::Number) = f(x)
# _any(f, x) = false

_all(f, xs) = !_any(!f, xs)

#=

julia> struct Tmp2; x; y; end;

julia> t = Tmp2([Dense(2,3), randn(3,4)'], (x=1:4, y=Dense(3,4), z=rand(3)))
Tmp2(Any[Dense(2 => 3), [-0.559390071462934 -0.6357914190386781 -0.8516823037180543; -2.187495592853204 -0.6807254521505784 -1.2334639710489697; -0.12790952072543338 -1.4672700459421741 1.3687526519721238; 0.5232171922680576 -1.012045481192333 1.4953790632112915]], (x = 1:4, y = Dense(3 => 4), z = [0.29222096031585143, 0.6562195256556428, 0.9741896713499167]))

julia> Chain(t)
Chain(
  Tmp2(
    [
      Dense(2 => 3),                    # 9 parameters
      4×3 Adjoint{Float64,...},         # 12 parameters
    ],
    (;
      x = 4-element UnitRange{Int64},
      y = Dense(3 => 4),                # 16 parameters
      z = 3-element Vector{Float64},    # 3 parameters
    ),
  ),
)         # Total: 6 trainable arrays, 40 parameters,
          # plus 1 non-trainable, 4 parameters, summarysize 620 bytes.


julia> Flux.@layer Tmp2

julia> t
Tmp2(
  [
    Dense(2 => 3),                      # 9 parameters
    4×3 Adjoint{Float64,...},           # 12 parameters
  ],
  4-element UnitRange{Int64},
  Dense(3 => 4),                        # 16 parameters
  3-element Vector{Float64},            # 3 parameters
)         # Total: 6 trainable arrays, 40 parameters,
          # plus 1 non-trainable, 4 parameters, summarysize 620 bytes.

julia> Chain(t)
Chain(
  Tmp2(
    [
      Dense(2 => 3),                    # 9 parameters
      4×3 Adjoint{Float64,...},         # 12 parameters
    ],
    4-element UnitRange{Int64},
    Dense(3 => 4),                      # 16 parameters
    3-element Vector{Float64},          # 3 parameters
  ),
)         # Total: 6 trainable arrays, 40 parameters,
          # plus 1 non-trainable, 4 parameters, summarysize 620 bytes.
=#
