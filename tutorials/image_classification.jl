# Image Classification with FashionMNIST

# Source: [tutorials/image_classification.jl](https://github.com/FluxML/Flux.jl/blob/master/tutorials/image_classification.jl)
# Run from the Flux.jl repository root:
# ```sh
# julia --project=tutorials/image_classification -e 'using Pkg; Pkg.instantiate(); include("tutorials/image_classification.jl")'
# ```

# This tutorial trains a LeNet-style convolutional network (CNN) to classify
# FashionMNIST clothing images. We first inspect labeled examples, then track
# validation accuracy while training, save the model, and evaluate the held-out
# test set once at the end.

using Flux, HuggingFaceDatasets, JLD2, Random, Plots

# ## Load and inspect the images

# [HuggingFaceDatasets.jl](https://github.com/JuliaGenAI/HuggingFaceDatasets.jl)
# downloads the images from the Hugging Face Hub, and the same code loads most
# other datasets there. It runs the Python `datasets` library, which it installs
# in this tutorial's environment the first time you load it.

# Each image is 28 × 28 pixels, with values from 0 to 255 that we scale to
# between 0 and 1. The dataset stores observations in the last
# dimension, so a batch of images starts as `(height, width, batch)`. A
# convolution expects `(height, width, channels, batch)`; we add the singleton
# grayscale channel when preparing each split below.

Random.seed!(2860)
dataset = load_dataset("zalando-datasets/fashion_mnist").with_format("julia")
train_split, test_split = dataset["train"][:], dataset["test"][:]
train_images, train_labels = train_split["image"] ./ 255f0, train_split["label"]
test_images, test_labels = test_split["image"] ./ 255f0, test_split["label"]

@assert size(train_images)[1:2] == (28, 28)
@assert size(test_images)[1:2] == (28, 28)

label_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
classes = 0:9
selected_ids = randperm(size(train_images, 3))[1:25_000]
train_ids, validation_ids = selected_ids[1:20_000], selected_ids[20_001:end]
X_train, X_validation = train_images[:, :, train_ids], train_images[:, :, validation_ids]
y_train, y_validation = train_labels[train_ids], train_labels[validation_ids]
@assert 0f0 <= minimum(X_train) <= maximum(X_train) <= 1f0

# The titles name the category for each displayed image. Looking at the
# examples helps connect the array values to the classification labels.

image_grid = plot(layout=(2, 5), size=(800, 360), legend=false)
for i in 1:10
    heatmap!(image_grid, X_train[:, :, i]'; subplot=i, color=:grays,
             aspect_ratio=:equal, axis=nothing, ticks=nothing, colorbar=false,
             title=label_names[Int(y_train[i]) + 1])
end
image_grid

# ## Prepare mini-batches

# `DataLoader` slices the last dimension into batches. For the CNN, the full
# training tensor has shape `(28, 28, 1, 20_000)` and each batch has shape
# `(28, 28, 1, batch_size)`. Labels are stored as one-hot class-by-batch arrays.

y_train_hot = Flux.onehotbatch(y_train, classes)
y_validation_hot = Flux.onehotbatch(y_validation, classes)
X_train_conv = reshape(X_train, 28, 28, 1, size(X_train, 3))
X_validation_conv = reshape(X_validation, 28, 28, 1, size(X_validation, 3))
train_data = Flux.DataLoader((X_train_conv, y_train_hot); batchsize=128, shuffle=true)
validation_data = Flux.DataLoader((X_validation_conv, y_validation_hot); batchsize=512)

# Keep this line on CPU for the default tutorial run. To train on an NVIDIA GPU,
# add CUDA.jl and cuDNN.jl to this tutorial's environment, load CUDA, and switch
# to `gpu_device()`. Flux loads cuDNN automatically when it is installed.
# ```sh
# julia --project=tutorials/image_classification -e 'using Pkg; Pkg.add(["CUDA", "cuDNN"])'
# ```
# Then use `using CUDA` and replace the device line below with
# `device = gpu_device()`. For Apple or AMD GPUs, load Metal or AMDGPU instead.
# For compiled training, load Reactant and use `reactant_device()`.

device = cpu_device()
train_data = train_data |> device
validation_data = validation_data |> device

# ## Build and train the CNN

# Two convolution and pooling stages learn local image patterns while reducing
# the spatial dimensions from 28 × 28 to 4 × 4. The dense readout maps those
# features to the ten clothing categories.

function build_cnn()
    Chain(
        Conv((5, 5), 1 => 16, relu),
        MaxPool((2, 2)),
        Conv((5, 5), 16 => 32, relu),
        MaxPool((2, 2)),
        Flux.flatten,
        Dense(32 * 4 * 4 => 128, relu),
        Dense(128 => 10),
    )
end

cnn = build_cnn() |> device

loss(model, x, y) = Flux.logitcrossentropy(model(x), y)
accuracy(model, loader) = begin
    correct, count = 0, 0
    for (x, y) in loader
        predicted = Flux.onecold(cpu(model(x)), classes)
        actual = Flux.onecold(cpu(y), classes)
        correct += sum(predicted .== actual)
        count += length(actual)
    end
    correct / count
end

opt_state = Flux.setup(Adam(0.001f0), cnn)
validation_accuracy = Float32[]

for epoch in 1:8
    Flux.train!(loss, cnn, train_data, opt_state)
    score = accuracy(cnn, validation_data)
    push!(validation_accuracy, score)
    @info "CNN validation accuracy" epoch score
end

plot(1:length(validation_accuracy), validation_accuracy; marker=:circle,
     xlabel="Epoch", ylabel="Validation accuracy", ylim=(0, 1),
     label="CNN", title="FashionMNIST validation accuracy")

# ## Optional MLP baseline

# An MLP flattens each image and does not use the fact that nearby pixels are
# related. Run this alternative only if you want a baseline comparison.
# ```julia
# mlp = Chain(Dense(28 * 28 => 128, relu), Dense(128 => 10)) |> device
# mlp_train_data = Flux.DataLoader((Flux.flatten(X_train), y_train_hot);
#                                  batchsize=128, shuffle=true) |> device
# mlp_validation_data = Flux.DataLoader((Flux.flatten(X_validation), y_validation_hot);
#                                       batchsize=512) |> device
# mlp_opt_state = Flux.setup(Adam(0.001f0), mlp)
# mlp_validation_accuracy = Float32[]
# for epoch in 1:8
#     Flux.train!(loss, mlp, mlp_train_data, mlp_opt_state)
#     push!(mlp_validation_accuracy, accuracy(mlp, mlp_validation_data))
# end
# ```

# ## Save and reload the model

# Save only the CPU model state. A fresh model with the same architecture can
# then load it without requiring GPU support. Use validation data here so the
# held-out test split remains untouched until the final evaluation.

checkpoint_dir = mktempdir()
checkpoint_path = joinpath(checkpoint_dir, "fashionmnist-cnn.jld2")
JLD2.jldsave(checkpoint_path; model_state=Flux.state(cpu(cnn)))
saved_state = JLD2.load(checkpoint_path, "model_state")
reloaded_cnn = Flux.loadmodel!(build_cnn(), saved_state)
validation_sample = X_validation_conv[:, :, :, 1:4]
@assert isapprox(reloaded_cnn(validation_sample), cpu(cnn)(validation_sample))

# ## Evaluate the held-out test set

# The test set was not used for training, validation, model selection, or the
# save/load check. We compute its accuracy once, after the model is finalized.

X_test_conv = reshape(test_images, 28, 28, 1, size(test_images, 3))
y_test_hot = Flux.onehotbatch(test_labels, classes)
test_data = Flux.DataLoader((X_test_conv, y_test_hot); batchsize=512) |> device
test_predictions, test_truth = Int[], Int[]
for (x, y) in test_data
    append!(test_predictions, Flux.onecold(cpu(cnn(x)), classes))
    append!(test_truth, Flux.onecold(cpu(y), classes))
end
test_accuracy = sum(test_predictions .== test_truth) / length(test_truth)
@info "CNN test accuracy" test_accuracy

# Inspect up to ten test images the final model classified incorrectly. The
# displayed true and predicted labels help show what kinds of examples remain
# difficult after training.

misclassified = findall(test_predictions .!= test_truth)
if isempty(misclassified)
    @info "No test images were misclassified"
else
    n_misclassified = min(10, length(misclassified))
    error_grid = plot(layout=(2, 5), size=(800, 360), legend=false)
    for subplot in 1:n_misclassified
        image_id = misclassified[subplot]
        true_name = label_names[test_truth[image_id] + 1]
        predicted_name = label_names[test_predictions[image_id] + 1]
        heatmap!(error_grid, test_images[:, :, image_id]'; subplot=subplot,
                 color=:grays, aspect_ratio=:equal, axis=nothing, ticks=nothing,
                 colorbar=false, title="true: $true_name\npredicted: $predicted_name")
    end
    error_grid
end
