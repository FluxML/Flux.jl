module FluxBSONExt

using Flux: Conv, CrossCor, _restore_layer
using BSON: BSON

# BSON calls this instead of `newstruct` when `T` lacks a type parameter, that is for layers
# saved up to Flux 0.16.16.
function BSON.newstruct_raw(cache, T::Type{<:Union{Conv,CrossCor}}, d, init)
  fields = map(x -> BSON.raise_recursive(x, cache, init), d[:data])
  return cache[d] = _restore_layer(T, fields)
end

end # module
