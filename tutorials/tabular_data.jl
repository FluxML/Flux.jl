# Tabular Data: Iris Classification

# Source: [tutorials/tabular_data.jl](https://github.com/FluxML/Flux.jl/blob/master/tutorials/tabular_data.jl)
# Run from the Flux.jl repository root:
# ```sh
# julia --project=tutorials/tabular_data -e 'using Pkg; Pkg.instantiate(); include("tutorials/tabular_data.jl")'
# ```

# This tutorial classifies Iris flowers by species using four measured features.
# For a regression example with Flux, see the guide's [Fitting a Line
# tutorial](../guide/models/overview.md#man-overview).

using Flux, Random, Statistics
using MLUtils: load_iris

# ## Load the data as a feature matrix

# `load_iris` returns a numeric matrix and the feature names in matching row
# order. Each row is one feature and each column is one flower, so `X` has the
# shape `(features, observations)`. This is the matrix form a Flux model expects.

X_raw, species, feature_names = load_iris()
X = Float32.(X_raw)
classes = sort(unique(species))
@show feature_names size(X)

# ## Split by species and normalize

# We take 40 flowers of each species for training and keep 10 of each for the
# test split. The split is stratified, so both splits contain all three classes.

Random.seed!(2860)
rng = MersenneTwister(2860)
train_ids, test_ids = Int[], Int[]
for class in classes
    class_ids = findall(==(class), species)
    shuffle!(rng, class_ids)
    append!(train_ids, class_ids[1:40])
    append!(test_ids, class_ids[41:end])
end
shuffle!(rng, train_ids)
shuffle!(rng, test_ids)

X_train_raw, X_test_raw = X[:, train_ids], X[:, test_ids]
y_train, y_test = species[train_ids], species[test_ids]
@assert size(X_train_raw) == (length(feature_names), 120)
@assert size(X_test_raw) == (length(feature_names), 30)
@assert all(count(==(class), y_train) == 40 for class in classes)
@assert all(count(==(class), y_test) == 10 for class in classes)

# Fit the mean and standard deviation on training observations only, then apply
# those training statistics unchanged to the held-out test observations.

feature_mean = mean(X_train_raw; dims=2)
feature_scale = std(X_train_raw; dims=2)
X_train = (X_train_raw .- feature_mean) ./ feature_scale
X_test = (X_test_raw .- feature_mean) ./ feature_scale

# ## Establish a majority-class baseline

# A baseline that always predicts the most common training species gives a
# simple reference point. Here all classes are tied, so its test accuracy is
# one third.

class_counts = [count(==(class), y_train) for class in classes]
majority_class = classes[argmax(class_counts)]
majority_accuracy = mean(y_test .== majority_class)
@info "Majority-class test accuracy" majority_class majority_accuracy

# ## Train a linear classifier

# `Dense(4 => 3)` maps the four normalized measurements to three species logits.
# One-hot labels and `logitcrossentropy` train the classifier with mini-batches.

y_train_hot = Flux.onehotbatch(y_train, classes)
train_data = Flux.DataLoader((X_train, y_train_hot); batchsize=16, shuffle=true)
model = Dense(4 => 3)
loss(model, x, y) = Flux.logitcrossentropy(model(x), y)
opt_state = Flux.setup(Adam(0.03f0), model)

for _ in 1:100
    Flux.train!(loss, model, train_data, opt_state)
end

# ## Evaluate on the held-out flowers

# Use the test split once, after fitting the model. Compare its score with the
# majority baseline to see whether the measurements add predictive value.

test_predictions = Flux.onecold(model(X_test), classes)
test_accuracy = mean(test_predictions .== y_test)
@info "Iris test accuracy" test_accuracy majority_accuracy
