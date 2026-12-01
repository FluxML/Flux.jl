# Character-Level Name Classification with an RNN

# Sequence classification assigns one label to a whole ordered input. Here the
# input is a person's name, represented as a sequence of characters, and the
# label is a language group. The compact name list is embedded in this script,
# so the example does not download data during CI.

using Flux, Random

# ## Prepare names as character sequences

# Each character maps to one vocabulary index. We turn each name into a matrix
# with one one-hot character vector per column. Names have different lengths,
# so they remain individual sequences rather than being padded into one batch.

alphabet = collect("abcdefghijklmnopqrstuvwxyz")
char_to_id = Dict(c => i for (i, c) in enumerate(alphabet))
Random.seed!(2860)
languages = ["English", "French", "Italian", "Spanish"]
names_by_language = [
    ["smith", "jones", "taylor", "brown", "wilson", "davis", "miller", "clark", "hall", "young", "walker", "king", "wright", "scott", "green", "adams", "nelson", "carter", "mitchell", "turner", "baker", "cooper", "foster", "bell", "ward"],
    ["martin", "bernard", "thomas", "robert", "richard", "petit", "durand", "leroy", "moreau", "simon", "laurent", "lefevre", "roux", "faure", "blanc", "garnier", "chevalier", "francois", "legrand", "boyer", "rousseau", "perrier", "boucher", "fontaine", "andre"],
    ["rossi", "russo", "ferrari", "esposito", "bianchi", "romano", "colombo", "ricci", "marino", "greco", "bruno", "gallo", "conti", "costa", "fontana", "giordano", "mancini", "rinaldi", "caruso", "lombardi", "barba", "riva", "deluca", "villa", "moretti"],
    ["garcia", "martinez", "lopez", "gonzalez", "rodriguez", "fernandez", "sanchez", "ramirez", "torres", "flores", "rivera", "gomez", "diaz", "cruz", "morales", "ortiz", "castillo", "romero", "alvarez", "ruiz", "navarro", "dominguez", "castro", "vargas", "herrera"],
]

function encode_name(name)
    ids = [char_to_id[c] for c in name]
    return Matrix{Float32}(Flux.onehotbatch(ids, 1:length(alphabet)))
end

# Keep the last two names per language for testing. The model only sees the
# other names during training.

train_data = Tuple{Matrix{Float32}, Vector{Float32}}[]
test_data = Tuple{Matrix{Float32}, Vector{Float32}}[]
for (language_id, names) in enumerate(names_by_language)
    label = vec(Matrix{Float32}(Flux.onehotbatch([language_id], 1:length(languages))))
    append!(train_data, [(encode_name(name), label) for name in names[1:end-2]])
    append!(test_data, [(encode_name(name), label) for name in names[end-1:end]])
end

first_sequence, first_label = first(train_data)
@show size(first_sequence) length(first_label) languages[first_label .== 1]

# ## Build a recurrent classifier

# The `RNN` reads a complete sequence of shape `(features, timesteps)` and
# returns one hidden vector per time step. The final hidden vector summarizes
# the name and feeds a dense layer that returns one score per language.

struct NameClassifier{R, D, H}
    rnn::R
    dense::D
    h0::H
end

Flux.@layer NameClassifier trainable=(rnn, dense)

function NameClassifier(input_size::Int, hidden_size::Int, output_size::Int)
    NameClassifier(RNN(input_size => hidden_size), Dense(hidden_size => output_size), zeros(Float32, hidden_size))
end

function (model::NameClassifier)(sequence)
    states = model.rnn(sequence, model.h0)
    return model.dense(states[:, end])
end

model = NameClassifier(length(alphabet), 32, length(languages))
loss(m, x, y) = Flux.logitcrossentropy(m(x), y)
opt_state = Flux.setup(Adam(0.01f0), model)
rng = MersenneTwister(2860)

# `train!` accepts a collection of `(sequence, label)` tuples. Each item is one
# whole, variable-length name; the optimizer state is initialized once and
# reused across epochs.

for epoch in 1:100
    shuffle!(rng, train_data)
    Flux.train!(loss, model, train_data, opt_state)
end

# ## Evaluate on unseen names

correct = sum(Flux.onecold(model(x), languages) == Flux.onecold(y, languages) for (x, y) in test_data)
test_accuracy = correct / length(test_data)
@info "Held-out name accuracy" test_accuracy

example_name = "martinez"
example_prediction = Flux.onecold(model(encode_name(example_name)), languages)
@info "Predicted language group" example_name example_prediction
