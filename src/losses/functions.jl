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
  _check_sizes(ŷ, y)
  agg((log.((ŷ .+ eps) ./ (y .+ eps))) .^2 )
end

function _huber_metric(abs_error, δ)
    #TODO: remove ignore_derivatives when Zygote can handle this function with CuArrays
    temp = Zygote.ignore_derivatives(abs_error .<  δ)
    x = ofeltype(abs_error, 0.5)
    ((abs_error * abs_error) * temp) * x + δ * (abs_error - x * δ) * (1 - temp)
end

function _check_huber_delta(delta::Real)
    delta > 0 || throw(DomainError(delta, "delta must be positive"))
    return nothing
end
ChainRulesCore.@non_differentiable _check_huber_delta(::Any)

"""
    huber_loss(ŷ, y; delta = 1, agg = mean)

Return the mean of the [Huber loss](https://en.wikipedia.org/wiki/Huber_loss)
given the prediction `ŷ` and true values `y`. The threshold `delta` must be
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
    _check_huber_delta(delta)
    ŷ, y = _upcast(ŷ), _upcast(y)
    δ = ofeltype(ŷ, delta)
    _check_huber_delta(δ)
    _check_sizes(ŷ, y)
    abs_error = abs.(ŷ .- y)

    agg(_huber_metric.(abs_error, δ))
 end
"""
    label_smoothing(y::Union{Number, AbstractArray}, α; dims::Int=1)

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
function label_smoothing(y::Union{AbstractArray,Number}, α::Number; dims::Int = 1)
    if !(0 < α < 1)
        throw(ArgumentError("α must be between 0 and 1"))
    end
    if dims == 0
        y_smoothed = y .* (1 - α) .+ α*1//2
    elseif dims == 1
        y_smoothed = y .* (1 - α) .+ α* 1 // size(y, 1)
    else
        throw(ArgumentError("`dims` should be either 0 or 1"))
    end
    return y_smoothed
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
function crossentropy(ŷ, y; dims = 1, agg = mean, eps::Real = epseltype(ŷ))
  _islabels(ŷ, y, dims) && return agg(.-log.(_upcast(_gather_labels(ŷ, y, dims)) .+ eps))
  ŷ, y = _upcast(ŷ), _upcast(y)
  _check_sizes(ŷ, y)
  agg(.-sum(xlogy.(y, ŷ .+ eps); dims = dims))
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
function logitcrossentropy(ŷ, y; dims = 1, agg = mean)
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

julia> all(p -> 0 < p < 1, y_prob[2,:])  # else DomainError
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
  _check_sizes(ŷ, y)
  agg(@.(-xlogy(y, ŷ + eps) - xlogy(1 - y, 1 - ŷ + eps)))
end

"""
    logitbinarycrossentropy(ŷ, y; agg = mean)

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
between the given probability distributions.

The `dims` keyword specifies the dimension reduced to compute each KL value.
The aggregator `agg` is applied once to the array of per-`dims` KL values.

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
function kldivergence(ŷ, y; dims = 1, agg = mean, eps::Real = epseltype(ŷ))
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
    poisson_loss(ŷ, y; agg = mean)

Return how much the predicted distribution `ŷ` diverges from the expected Poisson
distribution `y`; calculated as -

    sum(ŷ .- y .* log.(ŷ)) / size(y, 2)

[More information.](https://peltarion.com/knowledge-center/documentation/modeling-view/build-an-ai-model/loss-functions/poisson).

# Example
```jldoctest
julia> y_model = [1, 3, 3];  # data should only take integral values

julia> Flux.poisson_loss(y_model, 1:3)
0.5023128522198171
```
"""
function poisson_loss(ŷ, y; agg = mean)
  ŷ, y = _upcast(ŷ), _upcast(y)
  _check_sizes(ŷ, y)
  agg(ŷ .- xlogy.(y, ŷ))
end

"""
    hinge_loss(ŷ, y; agg = mean)

Return the [hinge_loss](https://en.wikipedia.org/wiki/Hinge_loss) given the
prediction `ŷ` and true labels `y` (containing 1 or -1); calculated as

    sum(max.(0, 1 .- ŷ .* y)) / size(y, 2)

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
    squared_hinge_loss(ŷ, y)

Return the squared hinge_loss loss given the prediction `ŷ` and true labels `y`
(containing 1 or -1); calculated as

    sum((max.(0, 1 .- ŷ .* y)).^2) / size(y, 2)

Usually used with classifiers like Support Vector Machines.
See also: [`hinge_loss`](@ref)

# Example
```jldoctes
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
    dice_coeff_loss(ŷ, y; smooth = 1)

Return a loss based on the dice coefficient.
Used in the [V-Net](https://arxiv.org/abs/1606.04797) image segmentation
architecture.
The dice coefficient is similar to the F1_score. Loss calculated as:

    1 - 2*sum(|ŷ .* y| + smooth) / (sum(ŷ.^2) + sum(y.^2) + smooth)

# Example
```jldoctest
julia> y_pred = [1.1, 2.1, 3.1];

julia> Flux.dice_coeff_loss(y_pred, 1:3)
0.000992391663909964

julia> 1 - Flux.dice_coeff_loss(y_pred, 1:3)  # ~ F1 score for image segmentation
0.99900760833609
```
"""
function dice_coeff_loss(ŷ, y; smooth = 1)
  ŷ, y = _upcast(ŷ), _upcast(y)
  s = ofeltype(ŷ, smooth)
  _check_sizes(ŷ, y)
  intersection = _sumall(y .* ŷ)
  denom = _sumall(y .^ 2 .+ ŷ .^ 2)
  sum(1 .- (2 .* intersection .+ s) ./ (denom .+ s))
end

"""
    tversky_loss(ŷ, y; beta = 0.7)

Return the [Tversky loss](https://arxiv.org/abs/1706.05721).
Used with imbalanced data to give more weight to false negatives.
Larger `β == beta` weigh recall more than precision (by placing more emphasis on false negatives).
Calculated as:

    1 - sum(|y .* ŷ| + 1) / (sum(y .* ŷ + (1 - β)*(1 .- y) .* ŷ + β*y .* (1 .- ŷ)) + 1)

"""
function tversky_loss(ŷ, y; beta::Real = 0.7)
  ŷ, y = _upcast(ŷ), _upcast(y)
  β = ofeltype(ŷ, beta)
  _check_sizes(ŷ, y)
  #TODO add agg
  tp = _sumall(y .* ŷ)
  fp = _sumall((1 .- y) .* ŷ)
  fn = _sumall(y .* (1 .- ŷ))
  sum(1 .- (tp .+ 1) ./ (tp .+ β .* fp .+ (1 - β) .* fn .+ 1))
end

"""
    binary_focal_loss(ŷ, y; agg=mean, gamma=2, eps=eps(eltype(ŷ)))

Return the [binary_focal_loss](https://arxiv.org/pdf/1708.02002.pdf)
The input, 'ŷ', is expected to be normalized (i.e. [softmax](@ref Softmax) output).

For hard labels `y ∈ {0, 1}`, `gamma = 0` gives the binary cross-entropy loss.
The stabilizing `eps` is added inside the logarithm, as in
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
    _check_sizes(ŷ, y)
    p_t = y .* ŷ  + (1 .- y) .* (1 .- ŷ)
    ce = .-log.(p_t .+ eps)
    weight = (1 .- p_t) .^ γ
    loss = weight .* ce
    agg(loss)
end

"""
    focal_loss(ŷ, y; dims=1, agg=mean, gamma=2, eps=eps(eltype(ŷ)))

Return the [focal_loss](https://arxiv.org/pdf/1708.02002.pdf)
which can be used in classification tasks with highly imbalanced classes.
It down-weights well-classified examples and focuses on hard examples.
The input, 'ŷ', is expected to be normalized (i.e. [softmax](@ref Softmax) output).

The modulating factor, `γ == gamma`, controls the down-weighting strength.
For `gamma == 0`, the loss matches [`Losses.crossentropy`](@ref) (for array targets
`y` of the same size as `ŷ`). The stabilizing `eps` is added inside
`xlogy(y, ŷ + eps)`, as in [`Losses.crossentropy`](@ref).

For `0 < gamma < 1`, the derivative of the modulating factor is singular at
`ŷ = 1`; a saturated prediction (`ŷ == 1`) can therefore have a non-finite
(`Inf` or `NaN`) gradient. Use `gamma ≥ 1` (or `gamma == 0`) when finite
gradients at that endpoint are required.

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
function focal_loss(ŷ, y; dims=1, agg=mean, gamma=2, eps::Real=epseltype(ŷ))
  ŷ, y = _upcast(ŷ), _upcast(y)
  γ = gamma isa Integer ? gamma : ofeltype(ŷ, gamma)
  _check_sizes(ŷ, y)
  iszero(γ) && return agg(sum(@. -xlogy(y, ŷ + eps); dims))
  agg(sum(@. -(1 - ŷ)^γ * xlogy(y, ŷ + eps); dims))
end

"""
    siamese_contrastive_loss(ŷ, y; margin = 1, agg = mean)

Return the [contrastive loss](http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf)
which can be useful for training Siamese Networks. It is given by

    agg(@. (1 - y) * ŷ^2 + y * max(0, margin - ŷ)^2)

Specify `margin` to set the baseline for distance at which pairs are dissimilar.

# Example
```jldoctest
julia> ŷ = [0.5, 1.5, 2.5];

julia> Flux.siamese_contrastive_loss(ŷ, 1:3)
-4.833333333333333

julia> Flux.siamese_contrastive_loss(ŷ, 1:3, margin = 2)
-4.0
```
"""
function siamese_contrastive_loss(ŷ, y; agg = mean, margin::Real = 1)
    ŷ, y = _upcast(ŷ), _upcast(y)
    _check_sizes(ŷ, y)
    margin < 0 && throw(DomainError(margin, "Margin must be non-negative"))
    return agg(@. (1 - y) * ŷ^2 + y * max(0, margin - ŷ)^2)
end

```@meta
DocTestFilters = nothing
```
