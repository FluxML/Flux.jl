# Image Classification with FashionMNIST

# Source: [tutorials/image_classification.jl](https://github.com/FluxML/Flux.jl/blob/master/tutorials/image_classification.jl)
# Run from the Flux.jl repository root:
# ```sh
# julia --project=tutorials/image_classification -e 'using Pkg; Pkg.instantiate(); include("tutorials/image_classification.jl")'
# ```

# We will classify clothing images in FashionMNIST, first with a multilayer
# perceptron (MLP), then with a small LeNet-style convolutional network. The
# workflow uses mini-batches, a held-out test set, optimizer state, and model
# persistence. The tutorial uses a fixed random subset of the training set to
# keep its CPU run practical; the complete test set remains held out.

using Flux, MLDatasets, JLD2, Random, Plots

# ## Load and prepare the data

# Each FashionMNIST image is 28 × 28 pixels and each label is an integer from
# 0 through 9. MLDatasets returns normalized `Float32` pixel values and image
# arrays with observations in the last dimension: `(height, width,
# observations)`. A convolution adds a singleton channel dimension, giving
# `(height, width, channels, observations)`.

ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"
Random.seed!(2860)
train_images, train_labels = FashionMNIST(:train)[:]
test_images, test_labels = FashionMNIST(:test)[:]

@assert size(train_images)[1:2] == (28, 28)
@assert size(test_images)[1:2] == (28, 28)

train_ids = randperm(size(train_images, 3))[1:20_000]
X_train = train_images[:, :, train_ids]
X_test = test_images
@assert 0f0 <= minimum(X_train) <= maximum(X_train) <= 1f0
y_train = train_labels[train_ids]
y_test = test_labels
classes = 0:9
y_train_hot = Flux.onehotbatch(y_train, classes)
y_test_hot = Flux.onehotbatch(y_test, classes);

# `DataLoader` slices the last dimension into batches and shuffles the training
# observations on each pass. The test loader keeps a stable order.

train_mlp = Flux.DataLoader((Flux.flatten(X_train), y_train_hot); batchsize=128, shuffle=true)
test_mlp = Flux.DataLoader((Flux.flatten(X_test), y_test_hot); batchsize=512)
X_train_conv = reshape(X_train, 28, 28, 1, size(X_train, 3))
X_test_conv = reshape(X_test, 28, 28, 1, size(X_test, 3))
train_conv = Flux.DataLoader((X_train_conv, y_train_hot); batchsize=128, shuffle=true)
test_conv = Flux.DataLoader((X_test_conv, y_test_hot); batchsize=512)

# For CPU, this line needs no optional packages. To use a supported native GPU,
# load CUDA, AMDGPU, or Metal and replace it with `device = gpu_device()`. For
# compiled CPU or accelerator training, load Reactant and use
# `device = reactant_device()`. Move both model and loader with the selected
# device; Flux moves each batch as it is read.

device = cpu_device()

function accuracy(model, loader)
    correct, count = 0, 0
    for (x, y) in loader
        predicted = Flux.onecold(cpu(model(x)), classes)
        actual = Flux.onecold(cpu(y), classes)
        correct += sum(predicted .== actual)
        count += length(actual)
    end
    return correct / count
end

# ## Start with an MLP

# The MLP treats each image as a 784-value vector. It learns without using the
# fact that adjacent pixels belong to nearby parts of an image.

mlp = Chain(Dense(784 => 128, relu), Dense(128 => 10)) |> device
mlp_train_loader = train_mlp |> device
mlp_test_loader = test_mlp |> device
loss(m, x, y) = Flux.logitcrossentropy(m(x), y)
mlp_opt = Flux.setup(Adam(0.001f0), mlp)
mlp_accuracy = Float32[]

for epoch in 1:3
    Flux.train!(loss, mlp, mlp_train_loader, mlp_opt)
    score = accuracy(mlp, mlp_test_loader)
    push!(mlp_accuracy, score)
    @info "MLP test accuracy" epoch score
end

# ## Use image structure with a CNN

# Convolutions detect local patterns, ReLU adds a nonlinearity, and max pooling
# reduces the spatial size. The final dense layers map the learned image
# features to ten class scores. Two valid 5 × 5 convolutions and two 2 × 2
# pooling operations reduce 28 × 28 pixels to 4 × 4 feature maps.

function build_cnn()
    Chain(
        Conv((5, 5), 1 => 8, relu),
        MaxPool((2, 2)),
        Conv((5, 5), 8 => 16, relu),
        MaxPool((2, 2)),
        Flux.flatten,
        Dense(16 * 4 * 4 => 64, relu),
        Dense(64 => 10),
    )
end

cnn = build_cnn() |> device
cnn_train_loader = train_conv |> device
cnn_test_loader = test_conv |> device
cnn_opt = Flux.setup(Adam(0.001f0), cnn)
cnn_accuracy = Float32[]

for epoch in 1:3
    Flux.train!(loss, cnn, cnn_train_loader, cnn_opt)
    score = accuracy(cnn, cnn_test_loader)
    push!(cnn_accuracy, score)
    @info "CNN test accuracy" epoch score
end

# Compare held-out test accuracy. These short CPU runs illustrate the workflow;
# extending the epoch count and using all 60,000 training examples improves it.

plot(1:3, [mlp_accuracy cnn_accuracy]; marker=:circle, xlabel="Epoch", ylabel="Test accuracy", label=["MLP" "CNN"], ylim=(0, 1), title="FashionMNIST test accuracy")

# ## Save and reload the trained model

# Save the CPU model state so the file can be loaded without GPU support. A new
# model with the same architecture receives the saved parameters.

checkpoint_dir = mktempdir()
checkpoint_path = joinpath(checkpoint_dir, "fashionmnist-cnn.jld2")
JLD2.jldsave(checkpoint_path; model_state=Flux.state(cpu(cnn)))
saved_state = JLD2.load(checkpoint_path, "model_state")
reloaded_cnn = Flux.loadmodel!(build_cnn(), saved_state)
sample = X_test_conv[:, :, :, 1:4]
@assert isapprox(reloaded_cnn(sample), cpu(cnn)(sample))

# The state-only JLD2 pattern is the same one used by the [Saving & Loading
# guide](../guide/saving.md). To resume training, save and restore the optimizer
# state as well.
