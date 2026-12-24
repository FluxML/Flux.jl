```@meta
CollapsedDocStrings = true
```

# [Loss Functions](@id man-losses)

Flux provides a large number of common loss functions used for training machine learning models.
They are grouped together in the `Flux.Losses` module.

Loss functions for supervised learning typically expect as inputs a target `y`, and a prediction `ŷ` from your model.
In Flux's convention, the order of the arguments is the following

```julia
loss(ŷ, y)
```

Flux's loss functions have an optional argument `agg`, denoting the type of aggregation performed over the
batch:

```julia
loss(ŷ, y)                         # defaults to `mean`
loss(ŷ, y, agg=sum)                # use `sum` for reduction
loss(ŷ, y, agg=x->sum(x, dims=2))  # partial reduction
loss(ŷ, y, agg=x->mean(w .* x))    # weighted mean
loss(ŷ, y, agg=identity)           # no aggregation.
```

## Conventions

The losses below follow the same rules, except `ctc_loss`, which comes from NNlib.
There are three kinds of losses, which differ in the values that they aggregate, and that `agg = identity` returns:

| Kind      | Losses | One value for each |
|:----------|:-------|:-------------------|
| pointwise | `mae`, `mse`, `msle`, `huber_loss`, `binarycrossentropy`, `logitbinarycrossentropy`, `poisson_loss`, `hinge_loss`, `squared_hinge_loss`, `binary_focal_loss`, `siamese_contrastive_loss` | entry of `ŷ` |
| class     | `crossentropy`, `logitcrossentropy`, `kldivergence`, `focal_loss` | slice of `ŷ` along `dims`, by default the first dimension |
| overlap   | `dice_coeff_loss`, `tversky_loss` | slice of `ŷ` along `dims`, by default all dimensions |

- `ŷ` and `y` are arrays of the same size, up to trailing dimensions of length 1.
  Pointwise losses also take numbers, such as the constant target in `binarycrossentropy(ŷ, 1)`,
  while `crossentropy` and `logitcrossentropy` also take integer class labels.
- `agg` is applied once, to all the values.
- Empty batches get no special treatment: the `mean` of no values is `NaN`, and their `sum` is zero.
- The loss has the float type of `ŷ` and `y`, to which keywords such as `eps` and `delta` are converted.
- `eps` is only added inside logarithms, and keeps the loss finite when a prediction is exactly 0 or 1.
- The values of `ŷ` and `y` are not checked, except for class labels out of range.
  For example, `crossentropy` doesn't check that the probabilities sum to one.

Losses compute in `Float32` when `ŷ` or `y` hold `Float16` or `BFloat16` numbers, such as the output
of a model converted with [`f16`](@ref Flux.f16) or [`bf16`](@ref Flux.bf16), and return a `Float32`.
Sums in low precision are inaccurate: a `BFloat16` sum stops growing once it is a few hundred times
larger than each term, and a `Float16` one overflows past 65504.
The gradients with respect to `ŷ` and `y` keep their element type, so that the rest of the backward
pass stays in low precision. The default `eps = eps(eltype(ŷ))` of some losses is then `eps(Float32)`.

## Weighted losses

To weight a loss, multiply its values by the weights in `agg`. The table above gives the size of the values.
Pointwise losses have one for each entry of `ŷ`, so this gives more weight to the positive labels
of a binary classification problem:

```jldoctest weighted_losses
julia> using Flux, Statistics

julia> ŷ = [0.5 -1.0 2.0];  # logits

julia> y = [1 1 0];

julia> w = ifelse.(y .== 1, 3, 1)
1×3 Matrix{Int64}:
 3  3  1

julia> Flux.logitbinarycrossentropy(ŷ, y, agg = x -> mean(w .* x))
2.4963146753793204
```

Class losses have one value for each observation, so its weight is the one of its target class.
Dividing by the sum of the weights makes this a weighted average:

```jldoctest weighted_losses
julia> ŷ = [1.0 0.0 2.0; 0.0 1.0 0.0; 0.0 0.0 1.0];  # logits, 3 classes × 3 observations

julia> labels = [1, 3, 2];

julia> class_weights = [1.0, 2.0, 5.0];

julia> w = class_weights[labels]
3-element Vector{Float64}:
 1.0
 5.0
 2.0

julia> Flux.logitcrossentropy(ŷ, labels, agg = x -> sum(w .* x) / sum(w))
1.6404850265601334

julia> y = Flux.onehotbatch(labels, 1:3);

julia> w = sum(class_weights .* y, dims = 1)
1×3 Matrix{Float64}:
 1.0  5.0  2.0

julia> Flux.logitcrossentropy(ŷ, y, agg = x -> sum(w .* x) / sum(w))
1.6404850265601334
```

Weights for each observation, instead of each class, are passed directly as `w`.

!!! warning
    Make sure that `w` and the values have the same size. For `N` observations, the values are a vector
    if the target contains integer labels, but a `1×N` matrix if it is one-hot. In the latter case, a vector
    of `N` weights broadcasts to an `N×N` matrix, which gives a wrong loss without any error.

## Function listing

```@docs
Flux.Losses.mae
Flux.Losses.mse
Flux.Losses.msle
Flux.Losses.huber_loss
Flux.Losses.label_smoothing
Flux.Losses.crossentropy
Flux.Losses.logitcrossentropy
Flux.Losses.binarycrossentropy
Flux.Losses.logitbinarycrossentropy
Flux.Losses.kldivergence
Flux.Losses.poisson_loss
Flux.Losses.hinge_loss
Flux.Losses.squared_hinge_loss
Flux.Losses.dice_coeff_loss
Flux.Losses.tversky_loss
Flux.Losses.binary_focal_loss
Flux.Losses.focal_loss
Flux.Losses.siamese_contrastive_loss
ctc_loss
```
