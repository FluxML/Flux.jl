# Sequence Classification with an RNN

# Source: [tutorials/sequence_classification.jl](https://github.com/FluxML/Flux.jl/blob/master/tutorials/sequence_classification.jl)
# Run from the Flux.jl repository root:
# ```sh
# julia --project=tutorials/sequence_classification -e 'using Pkg; Pkg.instantiate(); include("tutorials/sequence_classification.jl")'
# ```

# A sequence classifier needs to read tokens in order. In this example, each
# sequence contains one `A`, one `B`, and two each of `C`, `D`, and `E`. The
# task is to predict whether `A` comes before `B`; both classes therefore have
# exactly the same number of every token.

using Flux, Random

# ## Make a balanced dataset

# Every example has eight tokens. We generate distinct examples for each class,
# then make a stratified train/test split. A fixed random seed makes the data
# and results reproducible.

tokens = ["A", "B", "C", "D", "E"]
token_id = Dict(token => i for (i, token) in enumerate(tokens))
sequence_length = 8
n_per_class = 600
Random.seed!(2860)
rng = MersenneTwister(2860)

function sample_sequences(n, a_before_b, rng)
    sequences = Vector{Vector{Int}}()
    seen = Set{NTuple{8, Int}}()
    distractors = [token_id["C"], token_id["C"], token_id["D"], token_id["D"], token_id["E"], token_id["E"]]

    while length(sequences) < n
        positions = randperm(rng, sequence_length)[1:2]
        a_position, b_position = a_before_b ? (positions[1], positions[2]) : (positions[2], positions[1])
        sequence = zeros(Int, sequence_length)
        sequence[a_position] = token_id["A"]
        sequence[b_position] = token_id["B"]
        distractor_positions = [i for i in 1:sequence_length if i != a_position && i != b_position]
        shuffled_distractors = shuffle(rng, distractors)
        sequence[distractor_positions] = shuffled_distractors

        key = Tuple(sequence)
        if !(key in seen)
            push!(seen, key)
            push!(sequences, sequence)
        end
    end

    return sequences
end

a_before_b = sample_sequences(n_per_class, true, rng)
b_before_a = sample_sequences(n_per_class, false, rng)
is_a_before_b(sequence) = findfirst(==(token_id["A"]), sequence) < findfirst(==(token_id["B"]), sequence)
@assert all(is_a_before_b, a_before_b)
@assert all(sequence -> !is_a_before_b(sequence), b_before_a)
n_train = 480

train_sequences = vcat(a_before_b[1:n_train], b_before_a[1:n_train])
train_labels = vcat(fill(2, n_train), fill(1, n_train))
test_sequences = vcat(a_before_b[n_train+1:end], b_before_a[n_train+1:end])
test_labels = vcat(fill(2, n_per_class - n_train), fill(1, n_per_class - n_train))

# One-hot encoding stacks examples along the third dimension, producing the
# RNN input shape `(features, time, batch)`. Labels are class-by-batch matrices.

function encode_batch(sequences)
    encoded = [Matrix{Float32}(Flux.onehotbatch(sequence, eachindex(tokens))) for sequence in sequences]
    return cat(encoded...; dims=3)
end

x_train = encode_batch(train_sequences)
y_train = Flux.onehotbatch(train_labels, 1:2)
x_test = encode_batch(test_sequences)
y_test = Flux.onehotbatch(test_labels, 1:2)

@assert size(x_train) == (length(tokens), sequence_length, length(train_sequences))
@assert size(x_test) == (length(tokens), sequence_length, length(test_sequences))
all_sequences = vcat(a_before_b, b_before_a)
@assert all(count(==(token_id["A"]), sequence) == 1 for sequence in all_sequences)
@assert all(count(==(token_id["B"]), sequence) == 1 for sequence in all_sequences)
@assert all(count(==(token_id["C"]), sequence) == 2 for sequence in all_sequences)
@assert all(count(==(token_id["D"]), sequence) == 2 for sequence in all_sequences)
@assert all(count(==(token_id["E"]), sequence) == 2 for sequence in all_sequences)

train_data = Flux.DataLoader((x_train, y_train); batchsize=64, shuffle=true)
test_data = Flux.DataLoader((x_test, y_test); batchsize=64)
@show size(first(train_data)[1]) size(first(train_data)[2])

# ## Build a recurrent classifier

# `RNN` processes all time steps in each batch. Selecting the last state gives
# one vector per sequence; a dense layer maps it to the two order classes.

struct OrderClassifier{R, D, H}
    rnn::R
    readout::D
    h0::H
end

Flux.@layer OrderClassifier trainable=(rnn, readout)

function OrderClassifier(input_size, hidden_size, output_size)
    return OrderClassifier(
        RNN(input_size => hidden_size),
        Dense(hidden_size => output_size),
        zeros(Float32, hidden_size),
    )
end

function (model::OrderClassifier)(x)
    states = model.rnn(x, model.h0)
    return model.readout(states[:, end, :])
end

model = OrderClassifier(length(tokens), 16, 2)
loss(m, x, y) = Flux.logitcrossentropy(m(x), y)
opt_state = Flux.setup(Adam(0.01f0), model)

# ## Train and evaluate

# We train on mini-batches and report accuracy only on the held-out sequences.

function accuracy(model, loader)
    correct, count = 0, 0
    for (x, y) in loader
        predicted = Flux.onecold(model(x), 1:2)
        actual = Flux.onecold(y, 1:2)
        correct += sum(predicted .== actual)
        count += length(actual)
    end
    return correct / count
end

for epoch in 1:20
    Flux.train!(loss, model, train_data, opt_state)
    @info "Order task test accuracy" epoch accuracy=accuracy(model, test_data)
end

example = [token_id[t] for t in ["C", "A", "D", "B", "E", "C", "D", "E"]]
example_x = encode_batch([example])
classes = ["B before A", "A before B"]
prediction = classes[Flux.onecold(model(example_x), 1:2)]
@info "Example prediction" sequence=join(tokens[example]) prediction
