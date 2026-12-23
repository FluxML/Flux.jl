# All losses follow the conventions listed in docs/src/reference/models/losses.md

# In this file, doctests which differ in the printed Float32 values won't fail
```@meta
DocTestFilters = r"[0-9\.]+f0"
```

"""
    mae(ŷ, y; agg = mean)

Return the loss corresponding to mean absolute error:

    agg(abs.(ŷ .- y))

# Example
```jldoctest
julia> y_model = [1.1, 1.9, 3.1];

julia> Flux.mae(y_model, 1:3)
0.10000000000000009
```
"""
function mae(ŷ, y; agg = mean)
  ŷ, y = _upcast(ŷ), _upcast(y)
  _check_sizes(ŷ, y)
  agg(abs.(ŷ .- y))
end

"""
    mse(ŷ, y; agg = mean)

Return the loss corresponding to mean square error:

    agg((ŷ .- y) .^ 2)

See also: [`mae`](@ref), [`msle`](@ref), [`crossentropy`](@ref).

# Example
```jldoctest
julia> y_model = [1.1, 1.9, 3.1];

julia> y_true = 1:3;

julia> Flux.mse(y_model, y_true)
0.010000000000000018
```
"""
function mse(ŷ, y; agg = mean)
  ŷ, y = _upcast(ŷ), _upcast(y)
  _check_sizes(ŷ, y)
  agg(abs2.(ŷ .- y))
end

"""
    msle(ŷ, y; agg = mean, eps = eps(eltype(ŷ)))

The loss corresponding to mean squared logarithmic errors, calculated as

    agg((log.(ŷ .+ ϵ) .- log.(y .+ ϵ)) .^ 2)

The `ϵ == eps` term provides numerical stability.
Penalizes an under-estimation more than an over-estimatation.

# Example
```jldoctest
julia> Flux.msle(Float32[1.1, 2.2, 3.3], 1:3)
0.009084041f0

julia> Flux.msle(Float32[0.9, 1.8, 2.7], 1:3)
0.011100831f0
```
"""
function msle(ŷ, y; agg = mean, eps::Real = epseltype(ŷ))
  ŷ, y = _upcast(ŷ), _upcast(y)
  ϵ = ofeltype(ŷ, eps)
  _check_sizes(ŷ, y)
  agg((log.((ŷ .+ ϵ) ./ (y .+ ϵ))) .^2 )
end

function _huber_metric(abs_error, δ)
    #TODO: remove ignore_derivatives when Zygote can handle this function with CuArrays
    temp = Zygote.ignore_derivatives(abs_error .<  δ)
    x = ofeltype(abs_error, 0.5)
    ((abs_error * abs_error) * temp) * x + δ * (abs_error - x * δ) * (1 - temp)
end

"""
    huber_loss(ŷ, y; delta = 1, agg = mean)

Return the [Huber loss](https://en.wikipedia.org/wiki/Huber_loss)
given the prediction `ŷ` and true values `y`, aggregated by `agg`. The threshold `delta` must be
positive (`delta > 0`).

                 | 0.5 * |ŷ - y|^2,            for |ŷ - y| <= δ
    Huber loss = |
                 |  δ * (|ŷ - y| - 0.5 * δ), otherwise

# Example

```jldoctest
julia> ŷ = [1.1, 2.1, 3.1];

julia> Flux.huber_loss(ŷ, 1:3)  # default δ = 1 > |ŷ - y|
0.005000000000000009

julia> Flux.huber_loss(ŷ, 1:3, delta=0.05)  # changes behaviour as |ŷ - y| > δ
0.003750000000000005
```
"""
function huber_loss(ŷ, y; agg = mean, delta::Real = 1)
    delta > 0 || throw(DomainError(delta, "delta must be positive"))
    ŷ, y = _upcast(ŷ), _upcast(y)
    δ = ofeltype(ŷ, delta)
    _check_sizes(ŷ, y)
    abs_error = abs.(ŷ .- y)

    agg(_huber_metric.(abs_error, δ))
 end
"""
    label_smoothing(y::AbstractArray, α; dims::Int=1)
    label_smoothing(y::Number, α; dims::Int=0)

Returns smoothed labels, meaning the confidence on label values are relaxed.

When `y` is given as one-hot vector or batch of one-hot, its calculated as

    y .* (1 - α) .+ α / size(y, dims)

when `y` is given as a number or batch of numbers for binary classification,
its calculated as

    y .* (1 - α) .+ α / 2

in which case the labels are squeezed towards `0.5`.

α is a number in interval (0, 1) called the smoothing factor. Higher the
value of α larger the smoothing of `y`.

`dims` denotes the one-hot dimension, unless `dims=0` which denotes the application
of label smoothing to binary distributions encoded in a single number.

# Example
```jldoctest
julia> y = Flux.onehotbatch([1, 1, 1, 0, 1, 0], 0:1)
2×6 OneHotMatrix(::Vector{UInt32}) with eltype Bool:
 ⋅  ⋅  ⋅  1  ⋅  1
 1  1  1  ⋅  1  ⋅

julia> y_smoothed = Flux.label_smoothing(y, 0.2f0)
2×6 Matrix{Float32}:
 0.1  0.1  0.1  0.9  0.1  0.9
 0.9  0.9  0.9  0.1  0.9  0.1

julia> y_sim = softmax(y .* log(2f0))
2×6 Matrix{Float32}:
 0.333333  0.333333  0.333333  0.666667  0.333333  0.666667
 0.666667  0.666667  0.666667  0.333333  0.666667  0.333333

julia> y_dis = vcat(y_sim[2,:]', y_sim[1,:]')
2×6 Matrix{Float32}:
 0.666667  0.666667  0.666667  0.333333  0.666667  0.333333
 0.333333  0.333333  0.333333  0.666667  0.333333  0.666667

julia> Flux.crossentropy(y_sim, y) < Flux.crossentropy(y_sim, y_smoothed)
true

julia> Flux.crossentropy(y_dis, y) > Flux.crossentropy(y_dis, y_smoothed)
true
```
"""
function label_smoothing(y::Union{AbstractArray,Number}, α::Number; dims::Int = y isa Number ? 0 : 1)
    0 < α < 1 || throw(ArgumentError("α must be between 0 and 1"))
    if dims == 0
        n = 2
    elseif y isa AbstractArray && 1 <= dims <= ndims(y)
        n = size(y, dims)
    elseif y isa Number || ndims(y) == 0
        throw(ArgumentError("`dims` must be 0 for scalar or 0-dimensional `y`, got $dims"))
    else
        throw(ArgumentError("`dims` must be 0 or in 1:$(ndims(y)), got $dims"))
    end
    return y .* (1 - α) .+ α * 1 // n
end

"""
    crossentropy(ŷ, y; dims = 1, eps = eps(eltype(ŷ)), agg = mean)

Return the cross entropy between the given probability distributions;
calculated as

    agg(-sum(y .* log.(ŷ .+ ϵ); dims))

Cross entropy is typically used as a loss in multi-class classification,
in which case the labels `y` are given in a one-hot format.
`dims` specifies the dimension (or the dimensions) containing the class probabilities.
The prediction `ŷ` is supposed to sum to one across `dims`,
as would be the case with the output of a [softmax](@ref Softmax) operation.

For numerical stability, it is recommended to use [`logitcrossentropy`](@ref)
rather than `softmax` followed by `crossentropy` .

`y` can also hold integer class labels in `1:size(ŷ, dims)`, with the size of `ŷ` without
dimension `dims`, e.g. a vector of length `size(ŷ, 2)` for a matrix `ŷ` and `dims = 1`.
The loss is then `agg(-log.(ŷ[y] .+ ϵ))`, where `ŷ[y]` are the entries of `ŷ` picked along `dims`
by the labels, which `agg = identity` returns with the size of `y`.
This gives the same loss as the one-hot encoding of `y`, without building it.
For a single sample, i.e. a vector `ŷ`, the label is a 0-dimensional array such as `fill(2)`.

Use [`label_smoothing`](@ref) to smooth the true labels as preprocessing before
computing the loss.

See also: [`logitcrossentropy`](@ref), [`binarycrossentropy`](@ref), [`logitbinarycrossentropy`](@ref).

# Example
```jldoctest
julia> y_label = Flux.onehotbatch([0, 1, 2, 1, 0], 0:2)
3×5 OneHotMatrix(::Vector{UInt32}) with eltype Bool:
 1  ⋅  ⋅  ⋅  1
 ⋅  1  ⋅  1  ⋅
 ⋅  ⋅  1  ⋅  ⋅

julia> y_model = softmax(reshape(-7:7, 3, 5) .* 1f0)
3×5 Matrix{Float32}:
 0.0900306  0.0900306  0.0900306  0.0900306  0.0900306
 0.244728   0.244728   0.244728   0.244728   0.244728
 0.665241   0.665241   0.665241   0.665241   0.665241

julia> sum(y_model; dims=1)
1×5 Matrix{Float32}:
 1.0  1.0  1.0  1.0  1.0

julia> Flux.crossentropy(y_model, y_label)
1.6076053f0

julia> 5 * ans ≈ Flux.crossentropy(y_model, y_label; agg=sum)
true

julia> y_smooth = Flux.label_smoothing(y_label, 0.15f0)
3×5 Matrix{Float32}:
 0.9   0.05  0.05  0.05  0.9
 0.05  0.9   0.05  0.9   0.05
 0.05  0.05  0.9   0.05  0.05

julia> Flux.crossentropy(y_model, y_smooth)
1.5776052f0

julia> Flux.crossentropy(y_model, [1, 2, 3, 2, 1])  # integer class labels
1.6076053f0
```
"""
function crossentropy(ŷ::AbstractArray, y::AbstractArray; dims = 1, agg = mean, eps::Real = epseltype(ŷ))
  ϵ = ofeltype(ŷ, eps)
  _islabels(ŷ, y, dims) && return agg(.-log.(_upcast(_gather_labels(ŷ, y, dims)) .+ ϵ))
  ŷ, y = _upcast(ŷ), _upcast(y)
  _check_sizes(ŷ, y)
  agg(.-sum(xlogy.(y, ŷ, ϵ); dims = dims))
end

"""
    logitcrossentropy(ŷ, y; dims = 1, agg = mean)

Return the cross entropy calculated by

    agg(-sum(y .* logsoftmax(ŷ; dims); dims))

This is mathematically equivalent to `crossentropy(softmax(ŷ), y)`,
but is more numerically stable than using functions [`crossentropy`](@ref)
and [softmax](@ref Softmax) separately.

As for [`crossentropy`](@ref), `y` can also hold integer class labels in `1:size(ŷ, dims)`,
with the size of `ŷ` without dimension `dims`. The loss is then
`agg(logsumexp(ŷ; dims) .- ŷ[y])`, with `ŷ[y]` the entries of `ŷ` picked along `dims` by the labels,
and has the size of `y` for `agg = identity`.

See also: [`binarycrossentropy`](@ref), [`logitbinarycrossentropy`](@ref), [`label_smoothing`](@ref).

# Example
```jldoctest
julia> y_label = Flux.onehotbatch(collect("abcabaa"), 'a':'c')
3×7 OneHotMatrix(::Vector{UInt32}) with eltype Bool:
 1  ⋅  ⋅  1  ⋅  1  1
 ⋅  1  ⋅  ⋅  1  ⋅  ⋅
 ⋅  ⋅  1  ⋅  ⋅  ⋅  ⋅

julia> y_model = reshape(vcat(-9:0, 0:9, 7.5f0), 3, 7)
3×7 Matrix{Float32}:
 -9.0  -6.0  -3.0  0.0  2.0  5.0  8.0
 -8.0  -5.0  -2.0  0.0  3.0  6.0  9.0
 -7.0  -4.0  -1.0  1.0  4.0  7.0  7.5

julia> Flux.logitcrossentropy(y_model, y_label)
1.5791205f0

julia> Flux.crossentropy(softmax(y_model), y_label)
1.5791197f0

julia> Flux.logitcrossentropy(y_model, [1, 2, 3, 1, 2, 1, 1])  # integer class labels
1.5791205f0
```
"""
function logitcrossentropy(ŷ::AbstractArray, y::AbstractArray; dims = 1, agg = mean)
  _islabels(ŷ, y, dims) && return agg(_logitce(ŷ, y, dims))
  ŷ, y = _upcast(ŷ), _upcast(y)
  _check_sizes(ŷ, y)
  agg(.-sum(y .* logsoftmax(ŷ; dims = dims); dims = dims))
end

# `logsumexp(ŷ; dims) .- ŷ[y]` for class labels `y`, with the size of `_gather_labels(ŷ, y, dims)`,
# in Float32 for low-precision `ŷ`. Its rule writes the cotangent `(softmax(ŷ; dims) .- onehot(y)) .* Δ`
# in the eltype of `ŷ`: a broadcast over `ŷ`, then an update of the entries of the labels.
function _logitce(ŷ::AbstractArray, y::AbstractArray, dims::Integer)
  ŷy = _upcast(_gather_labels(ŷ, y, dims))  # checks the labels before reducing ŷ
  return reshape(logsumexp(ŷ; dims), size(ŷy)) .- ŷy
end

function ChainRulesCore.rrule(::typeof(_logitce), ŷ::AbstractArray, y::AbstractArray, dims::Integer)
  idx = _label_indices(ŷ, y, dims)
  ŷy = _upcast(_gather(ŷ, idx))
  lse = logsumexp(ŷ; dims)
  function _logitce_back(Δ)
    # For a vector `ŷ` and 0-dimensional labels, the loss and `Δ` are scalars.
    Δ = unthunk(Δ)
    T, lseΔ = float(eltype(ŷ)), tuple.(lse, Δ isa AbstractArray ? reshape(Δ, size(lse)) : Δ)
    # On the CPU, this broadcast vectorizes with `lse` and `Δ` in one array, and without
    # comparing the classes to the labels.
    dŷ = _logitce_grad.(T, ŷ, lseΔ, false)
    # `idx` comes from the checked labels, so the view skips the check of `dŷ[idx]`, which
    # on a GPU reads its result back to the host.
    Base.unsafe_view(vec(dŷ), idx) .= _logitce_grad.(T, ŷy, reshape(lseΔ, size(idx)), true)
    return NoTangent(), dŷ, NoTangent(), NoTangent()
  end
  return reshape(lse, size(ŷy)) .- ŷy, _logitce_back
end

# Inlined, so that NNlib's `_exp`, unlike Base's `exp`, vectorizes on the CPU.
@inline _logitce_grad(::Type{T}, x, (lse, Δ), isy) where {T} = _downcast(T, (NNlib._exp(_upcast(x) - lse) - isy) * Δ)

"""
    binarycrossentropy(ŷ, y; agg = mean, eps = eps(eltype(ŷ)))

Return the binary cross-entropy loss, computed as

    agg(@.(-y * log(ŷ + ϵ) - (1 - y) * log(1 - ŷ + ϵ)))

Where typically, the prediction `ŷ` is given by the output of a [sigmoid](@ref man-activations) activation.
The `ϵ == eps` term is included to avoid infinity. Using [`logitbinarycrossentropy`](@ref) is recommended
over `binarycrossentropy` for numerical stability.

Use [`label_smoothing`](@ref) to smooth the `y` value as preprocessing before
computing the loss.

See also: [`crossentropy`](@ref), [`logitcrossentropy`](@ref).

# Examples
```jldoctest
julia> y_bin = Bool[1,0,1]
3-element Vector{Bool}:
 1
 0
 1

julia> y_prob = softmax(reshape(vcat(1:3, 3:5), 2, 3) .* 1f0)
2×3 Matrix{Float32}:
 0.268941  0.5  0.268941
 0.731059  0.5  0.731059

julia> Flux.binarycrossentropy(y_prob[2,:], y_bin)
0.43989f0

julia> all(p -> 0 <= p <= 1, y_prob[2,:])  # else DomainError
true

julia> y_hot = Flux.onehotbatch(y_bin, 0:1)
2×3 OneHotMatrix(::Vector{UInt32}) with eltype Bool:
 ⋅  1  ⋅
 1  ⋅  1

julia> Flux.crossentropy(y_prob, y_hot)
0.43989f0
```
"""
function binarycrossentropy(ŷ, y; agg = mean, eps::Real = epseltype(ŷ))
  ŷ, y = _upcast(ŷ), _upcast(y)
  ϵ = ofeltype(ŷ, eps)
  _check_sizes(ŷ, y)
  agg(@.(-xlogy(y, ŷ, ϵ) - xlogy(1 - y, 1 - ŷ, ϵ)))
end

"""
    logitbinarycrossentropy(ŷ, y; agg = mean)

Return the binary cross-entropy loss of the logits `ŷ`, computed as

    agg(@.((1 - y) * ŷ - logσ(ŷ)))

Mathematically equivalent to
[`binarycrossentropy(σ(ŷ), y)`](@ref) but is more numerically stable.

See also: [`crossentropy`](@ref), [`logitcrossentropy`](@ref).

# Examples
```jldoctest
julia> y_bin = Bool[1,0,1];

julia> y_model = Float32[2, -1, pi]
3-element Vector{Float32}:
  2.0
 -1.0
  3.1415927

julia> Flux.logitbinarycrossentropy(y_model, y_bin)
0.160832f0

julia> Flux.binarycrossentropy(sigmoid.(y_model), y_bin)
0.16083185f0
```
"""
function logitbinarycrossentropy(ŷ, y; agg = mean)
  ŷ, y = _upcast(ŷ), _upcast(y)
  _check_sizes(ŷ, y)
  agg(@.((1 - y) * ŷ - logσ(ŷ)))
end

"""
    kldivergence(ŷ, y; dims = 1, agg = mean, eps = eps(eltype(ŷ)))

Return the
[Kullback-Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)
between the given probability distributions, calculated as

    agg(sum(y .* log.(y) .- y .* log.(ŷ .+ ϵ); dims))

where the terms with `y == 0` are zero.
`dims` specifies the dimension (or the dimensions) containing the probabilities.

The KL divergence is a measure of how much one probability distribution is different
from the other. It is always non-negative, and zero only when both the distributions are equal.

# Example
```jldoctest
julia> p1 = [1 0; 0 1]
2×2 Matrix{Int64}:
 1  0
 0  1

julia> p2 = fill(0.5, 2, 2)
2×2 Matrix{Float64}:
 0.5  0.5
 0.5  0.5

julia> Flux.kldivergence(p2, p1) ≈ log(2)
true

julia> Flux.kldivergence(p2, p1; agg = sum) ≈ 2log(2)
true

julia> Flux.kldivergence(p2, p2; eps = 0)  # about -2e-16 with the regulator
0.0

julia> Flux.kldivergence(p1, p2; eps = 0)  # about 17.3 with the regulator
Inf
```
"""
function kldivergence(ŷ::AbstractArray, y::AbstractArray; dims = 1, agg = mean, eps::Real = epseltype(ŷ))
  ŷ, y = _upcast(ŷ), _upcast(y)
  _check_sizes(ŷ, y)
  # The entropy of a one-hot target is zero, so the loss is the cross-entropy, from the label path
  y isa OneHotArray && _islabels(ŷ, y, dims) && return crossentropy(ŷ, y; dims, agg, eps)
  # Reduce entropy and cross-entropy by `dims`, then aggregate their per-dims
  # KL values once. Use crossentropy to retain its one-hot label fast path.
  # For a Bool or integer target (e.g. one-hot) `xlogx.(y)` is Float64, which would
  # promote the loss, so compute the entropy in the float type of ŷ instead.
  ylogy = eltype(y) <: AbstractFloat ? xlogx.(y) : xlogx.(float(eltype(ŷ)).(y))
  entropy = sum(ylogy; dims = dims)
  cross_entropy = crossentropy(ŷ, y; dims, agg = identity, eps)
  agg(entropy .+ cross_entropy)
end

"""
    poisson_loss(ŷ, y; agg = mean, eps = eps(eltype(ŷ)))

Return the loss of [Poisson regression](https://en.wikipedia.org/wiki/Poisson_regression), calculated as

    agg(ŷ .- y .* log.(ŷ .+ ϵ))

This is the negative log-likelihood of the counts `y` given their predicted means `ŷ`,
up to a term that doesn't depend on `ŷ`.
The `ϵ == eps` term is included to avoid infinity.

# Example
```jldoctest
julia> y_model = [1, 3, 3];  # predicted means

julia> Flux.poisson_loss(y_model, 1:3)
0.502312852219817
```
"""
function poisson_loss(ŷ, y; agg = mean, eps::Real = epseltype(ŷ))
  ŷ, y = _upcast(ŷ), _upcast(y)
  ϵ = ofeltype(ŷ, eps)
  _check_sizes(ŷ, y)
  agg(ŷ .- xlogy.(y, ŷ, ϵ))
end

"""
    hinge_loss(ŷ, y; agg = mean)

Return the [hinge_loss](https://en.wikipedia.org/wiki/Hinge_loss) given the
prediction `ŷ` and true labels `y` (containing 1 or -1); calculated as

    agg(max.(0, 1 .- ŷ .* y))

Usually used with classifiers like Support Vector Machines.
See also: [`squared_hinge_loss`](@ref)

# Example
```jldoctest
julia> y_true = [1, -1, 1, 1];

julia> y_pred = [0.1, 0.3, 1, 1.5];

julia> Flux.hinge_loss(y_pred, y_true)
0.55

julia> Flux.hinge_loss(y_pred[1], y_true[1]) != 0  # same sign but |ŷ| < 1
true

julia> Flux.hinge_loss(y_pred[end], y_true[end]) == 0  # same sign but |ŷ| >= 1
true

julia> Flux.hinge_loss(y_pred[2], y_true[2]) != 0 # opposite signs
true
```
"""
function hinge_loss(ŷ, y; agg = mean)
  ŷ, y = _upcast(ŷ), _upcast(y)
  _check_sizes(ŷ, y)
  agg(max.(0, 1 .- ŷ .* y))
end

"""
    squared_hinge_loss(ŷ, y; agg = mean)

Return the squared hinge_loss loss given the prediction `ŷ` and true labels `y`
(containing 1 or -1); calculated as

    agg((max.(0, 1 .- ŷ .* y)) .^ 2)

Usually used with classifiers like Support Vector Machines.
See also: [`hinge_loss`](@ref)

# Example
```jldoctest
julia> y_true = [1, -1, 1, 1];

julia> y_pred = [0.1, 0.3, 1, 1.5];

julia> Flux.squared_hinge_loss(y_pred, y_true)
0.625

julia> Flux.squared_hinge_loss(y_pred[1], y_true[1]) != 0
true

julia> Flux.squared_hinge_loss(y_pred[end], y_true[end]) == 0
true

julia> Flux.squared_hinge_loss(y_pred[2], y_true[2]) != 0
true
```
"""
function squared_hinge_loss(ŷ, y; agg = mean)
  ŷ, y = _upcast(ŷ), _upcast(y)
  _check_sizes(ŷ, y)
  agg((max.(0, 1 .- ŷ .* y)) .^ 2)
end

"""
    dice_coeff_loss(ŷ, y; dims = 1:ndims(ŷ), agg = mean, smooth = 1)

Return a loss based on the dice coefficient.
Used in the [V-Net](https://arxiv.org/abs/1606.04797) image segmentation
architecture.
The dice coefficient is similar to the F1_score. Loss calculated as:

    agg(1 .- (2 .* sum(ŷ .* y; dims) .+ smooth) ./ (sum(ŷ.^2; dims) .+ sum(y.^2; dims) .+ smooth))

By default the sums run over all dimensions, which gives a single coefficient for the whole batch.
Use `dims = 1:ndims(ŷ)-1` to compute one per sample, and then aggregate them by `agg`.

# Example
```jldoctest
julia> y_pred = [1.1, 2.1, 3.1];

julia> Flux.dice_coeff_loss(y_pred, 1:3)
0.000992391663909964

julia> 1 - Flux.dice_coeff_loss(y_pred, 1:3)  # ~ F1 score for image segmentation
0.99900760833609

julia> Flux.dice_coeff_loss([0.9 0.2; 0.1 0.6], [1 0; 0 1], dims=1, agg=identity)  # one per sample
1×2 Matrix{Float64}:
 0.0070922  0.0833333
```
"""
function dice_coeff_loss(ŷ::AbstractArray, y::AbstractArray; dims = 1:ndims(ŷ), agg = mean, smooth = 1)
  ŷ, y = _upcast(ŷ), _upcast(y)
  s = ofeltype(ŷ, smooth)
  _check_sizes(ŷ, y)
  intersection = sum(y .* ŷ; dims)
  denom = sum(y .^ 2 .+ ŷ .^ 2; dims)
  agg(1 .- (2 .* intersection .+ s) ./ (denom .+ s))
end

"""
    tversky_loss(ŷ, y; dims = 1:ndims(ŷ), agg = mean, beta = 0.7)

Return the [Tversky loss](https://arxiv.org/abs/1706.05721).
Used with imbalanced data to give more weight to false negatives.
Larger `β == beta` weigh recall more than precision (by placing more emphasis on false negatives).
Calculated as:

    agg(1 .- (TP .+ 1) ./ (TP .+ (1 - β) .* FP .+ β .* FN .+ 1))

where `TP = sum(y .* ŷ; dims)`, `FP = sum((1 .- y) .* ŷ; dims)` and `FN = sum(y .* (1 .- ŷ); dims)`
count the true positives, false positives and false negatives.
As for [`dice_coeff_loss`](@ref), use `dims = 1:ndims(ŷ)-1` to compute one value per sample.

# Example
```jldoctest
julia> y = [0, 1, 0, 1, 1, 1];

julia> Flux.tversky_loss([1, 1, 1, 1, 1, 1], y)  # two false positives
0.1071428571428571

julia> Flux.tversky_loss([0, 1, 0, 1, 0, 0], y)  # two false negatives
0.31818181818181823
```
"""
function tversky_loss(ŷ::AbstractArray, y::AbstractArray; dims = 1:ndims(ŷ), agg = mean, beta::Real = 0.7)
  ŷ, y = _upcast(ŷ), _upcast(y)
  β = ofeltype(ŷ, beta)
  _check_sizes(ŷ, y)
  tp = sum(y .* ŷ; dims)
  # TP + (1 - β) FP + β FN = (1 - β) (TP + FP) + β (TP + FN)
  denom = sum((1 - β) .* ŷ .+ β .* y; dims)
  agg(1 .- (tp .+ 1) ./ (denom .+ 1))
end

"""
    binary_focal_loss(ŷ, y; agg=mean, gamma=2, eps=eps(eltype(ŷ)))

Return the [binary_focal_loss](https://arxiv.org/pdf/1708.02002.pdf), calculated as

    agg(@.(-(1 - p_t)^γ * log(p_t + ϵ)))

where `p_t = y * ŷ + (1 - y) * (1 - ŷ)`, `γ == gamma` and `ϵ == eps`.
The input, 'ŷ', is expected to be a probability (i.e. [sigmoid](@ref man-activations) output).

For hard labels `y ∈ {0, 1}`, `gamma = 0` gives the binary cross-entropy loss,
[`Losses.binarycrossentropy`](@ref).

For `0 < gamma < 1`, the derivative of the modulating factor is singular at
`p_t = 1`; a saturated, correctly classified prediction can therefore have a
`NaN` gradient. Use `gamma ≥ 1` when finite gradients at that endpoint are required.

See also: [`Losses.focal_loss`](@ref) for multi-class setting

# Example
```jldoctest
julia> y = [0  1  0
            1  0  1]
2×3 Matrix{Int64}:
 0  1  0
 1  0  1

julia> ŷ = [0.268941  0.5  0.268941
            0.731059  0.5  0.731059]
2×3 Matrix{Float64}:
 0.268941  0.5  0.268941
 0.731059  0.5  0.731059

julia> Flux.binary_focal_loss(ŷ, y) ≈ 0.0728675615927385
true
```
"""
function binary_focal_loss(ŷ, y; agg=mean, gamma=2, eps::Real=epseltype(ŷ))
    ŷ, y = _upcast(ŷ), _upcast(y)
    γ = gamma isa Integer ? gamma : ofeltype(ŷ, gamma)
    ϵ = ofeltype(ŷ, eps)
    _check_sizes(ŷ, y)
    p_t = y .* ŷ  + (1 .- y) .* (1 .- ŷ)
    ce = .-log.(p_t .+ ϵ)
    weight = (1 .- p_t) .^ γ
    loss = weight .* ce
    agg(loss)
end

"""
    focal_loss(ŷ, y; dims=1, agg=mean, gamma=2, eps=eps(eltype(ŷ)))

Return the [focal_loss](https://arxiv.org/pdf/1708.02002.pdf)
which can be used in classification tasks with highly imbalanced classes.
It down-weights well-classified examples and focuses on hard examples. Calculated as

    agg(-sum(@.(y * (1 - ŷ)^γ * log(ŷ + ϵ)); dims))

The input, 'ŷ', is expected to be normalized (i.e. [softmax](@ref Softmax) output).

The modulating factor, `γ == gamma`, controls the down-weighting strength.
For `γ == 0`, the loss is mathematically equivalent to [`Losses.crossentropy`](@ref).
As for [`Losses.binary_focal_loss`](@ref), use `gamma ≥ 1` when finite gradients at `ŷ == 1` are required.

# Example
```jldoctest
julia> y = [1  0  0  0  1
            0  1  0  1  0
            0  0  1  0  0]
3×5 Matrix{Int64}:
 1  0  0  0  1
 0  1  0  1  0
 0  0  1  0  0

julia> ŷ = softmax(reshape(-7:7, 3, 5) .* 1f0)
3×5 Matrix{Float32}:
 0.0900306  0.0900306  0.0900306  0.0900306  0.0900306
 0.244728   0.244728   0.244728   0.244728   0.244728
 0.665241   0.665241   0.665241   0.665241   0.665241

julia> Flux.focal_loss(ŷ, y) ≈ 1.1277571935622628
true
```

See also: [`Losses.binary_focal_loss`](@ref) for binary (not one-hot) labels

"""
function focal_loss(ŷ::AbstractArray, y::AbstractArray; dims=1, agg=mean, gamma=2, eps::Real=epseltype(ŷ))
  ŷ, y = _upcast(ŷ), _upcast(y)
  γ = gamma isa Integer ? gamma : ofeltype(ŷ, gamma)
  ϵ = ofeltype(ŷ, eps)
  _check_sizes(ŷ, y)
  agg(sum(@. -y * (1 - ŷ)^γ * log(ŷ + ϵ); dims))
end

"""
    siamese_contrastive_loss(ŷ, y; margin = 1, agg = mean)

Return the [contrastive loss](http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf)
which can be useful for training Siamese Networks. It is given by

    agg(@. (1 - y) * ŷ^2 + y * max(0, margin - ŷ)^2)

where `ŷ` is the distance between the inputs of a pair, and `y` is 0 for similar pairs and 1 for dissimilar ones.
Specify `margin` to set the baseline for distance at which pairs are dissimilar.

# Example
```jldoctest
julia> ŷ = [0.5, 1.5, 2.5];

julia> Flux.siamese_contrastive_loss(ŷ, [0, 1, 1])
0.08333333333333333

julia> Flux.siamese_contrastive_loss(ŷ, [0, 1, 1], margin = 2)
0.16666666666666666
```
"""
function siamese_contrastive_loss(ŷ, y; agg = mean, margin::Real = 1)
    ŷ, y = _upcast(ŷ), _upcast(y)
    _check_sizes(ŷ, y)
    margin < 0 && throw(DomainError(margin, "Margin must be non-negative"))
    m = ofeltype(ŷ, margin)
    return agg(@. (1 - y) * ŷ^2 + y * max(0, m - ŷ)^2)
end

```@meta
DocTestFilters = nothing
```
