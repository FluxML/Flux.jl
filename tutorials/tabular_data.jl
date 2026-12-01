# Tabular Data: Regression and Classification

# Source: [tutorials/tabular_data.jl](https://github.com/FluxML/Flux.jl/blob/master/tutorials/tabular_data.jl)
# Run from the Flux.jl repository root:
# ```sh
# julia --project=tutorials/tabular_data -e 'using Pkg; Pkg.instantiate(); include("tutorials/tabular_data.jl")'
# ```

# This tutorial brings together the two former regression tutorials. We use
# the Iris dataset, a small table with four flower measurements and three
# species labels. Each column is one observation; each row is one feature.

using Flux, Random, Statistics, Plots
using MLUtils: load_iris

# ## Load and split the data

# Iris contains 150 observations and four measurements per flower. We predict
# petal length from the other measurements, then classify each flower's species
# from all four. `load_iris` ships with MLUtils, so the example needs no dataset
# download. We shuffle before splitting because the rows are grouped by species.

X_raw, species, feature_names = load_iris()
X = Float32.(X_raw)
classes = sort(unique(species))
Random.seed!(2860)
permutation = randperm(size(X, 2))
train_idx, test_idx = permutation[1:120], permutation[121:end]
X_train, X_test = X[:, train_idx], X[:, test_idx]
species_train = species[train_idx]
species_test = species[test_idx]
y_class_train = Flux.onehotbatch(species_train, classes)
y_class_test = Flux.onehotbatch(species_test, classes)

# Predict petal length (feature 3) from the remaining three measurements.
regression_features = [1, 2, 4]
X_reg_train, X_reg_test = X[regression_features, train_idx], X[regression_features, test_idx]
y_reg_train, y_reg_test = X[3:3, train_idx], X[3:3, test_idx]

# The held-out columns are never passed to `train!`. Keeping them separate lets
# us estimate how well each model handles observations it did not train on.

# ## Regression

# A `Dense` layer maps three measurements to a petal-length prediction. Mean
# squared error penalizes the difference between prediction and target.

regression_model = Chain(Dense(3 => 16, relu), Dense(16 => 1))
regression_loss(m, x, y) = Flux.mse(m(x), y)
regression_data = Flux.DataLoader((X_reg_train, y_reg_train); batchsize=16, shuffle=true)
regression_opt = Flux.setup(Adam(0.01f0), regression_model)
regression_history = Float32[]

for epoch in 1:100
    Flux.train!(regression_loss, regression_model, regression_data, regression_opt)
    push!(regression_history, regression_loss(regression_model, X_reg_test, y_reg_test))
end

regression_test_mse = last(regression_history)

# ## Classification

# A second model returns three scores. `logitcrossentropy` compares those scores
# with one-hot labels. We report accuracy only on the held-out observations.

classification_model = Chain(Dense(4 => 16, relu), Dense(16 => length(classes)))
classification_loss(m, x, y) = Flux.logitcrossentropy(m(x), y)
classification_data = Flux.DataLoader((X_train, y_class_train); batchsize=16, shuffle=true)
classification_opt = Flux.setup(Adam(0.01f0), classification_model)

for _ in 1:100
    Flux.train!(classification_loss, classification_model, classification_data, classification_opt)
end

test_predictions = Flux.onecold(classification_model(X_test), classes)
test_labels = Flux.onecold(y_class_test, classes)
classification_test_accuracy = mean(test_predictions .== test_labels)

# ## Inspect the results

# Plotting the regression model's held-out loss shows whether it improves as
# training proceeds. The final classification score is likewise computed on
# the held-out split.

@info "Held-out regression MSE" regression_test_mse
@info "Held-out classification accuracy" classification_test_accuracy
@info "Iris feature names" feature_names
plot(regression_history; xlabel="Epoch", ylabel="Test MSE", label="Regression", title="Iris held-out regression")
