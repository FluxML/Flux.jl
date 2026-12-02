using Documenter
using Flux, NNlib, Functors, MLUtils, Optimisers,
      OneHotArrays, Zygote, ChainRulesCore, Plots, MLDatasets, Statistics, 
      DataFrames, JLD2, MLDataDevices, MLCore, Mooncake
using MLCore: numobs, getobs, getobs!

ENV["DATADEPS_ALWAYS_ACCEPT"] = true

DocMeta.setdocmeta!(Flux, :DocTestSetup, :(using Flux); recursive = true)

makedocs(
    ## This should be
    ## modules = [Flux], checkdocs = :all,
    ## but we get errors.
    modules = [Flux, NNlib, Functors, MLUtils, MLCore, Zygote, OneHotArrays, Optimisers, ChainRulesCore, MLDataDevices],
    sitename = "Flux",
    doctest = false,   # the explicit doctest(Flux) below checks manual pages
    checkdocs = :none, # :all, :exports, :none
    # checkdocs_ignored_modules =  [NNlib, Functors, MLUtils, Zygote, OneHotArrays, Optimisers, ChainRulesCore, MLDataDevices],
    warnonly = [:cross_references],
    format = Documenter.HTML(
        sidebar_sitename = false,
        analytics = "UA-36890222-9",
        assets = ["assets/flux.css"],
        prettyurls = get(ENV, "CI", nothing) == "true",
        size_threshold=1_000_000,
    ),
    pages = [
        "Welcome" => "index.md",
        "Getting Started" => [
            "Quick Start" => "guide/models/quickstart.md",
            "Fitting a Line" => "guide/models/overview.md",
        ],
        "Guide" => [
            "Gradients and Layers" => "guide/models/basics.md",
            "Custom Layers" => "tutorials/custom_layers.md",
            "Training" => "guide/training/training.md",
            "Recurrence" => "guide/models/recurrence.md",
            "Saving & Loading" => "guide/saving.md",
        ],
        "Hardware & Speed" => [
            "GPU Support" => "guide/gpu.md",
            "Compiling with Reactant" => "guide/reactant.md",
            "Performance Tips" => "guide/performance.md",
            "Mixed Precision" => "guide/mixed-precision.md",
            "Profiling" => "guide/profiling.md",
        ],
        "Tutorials" => [
            "Image Classification" => "tutorials/image_classification.md",
            "Tabular Data" => "tutorials/tabular_data.md",
            "Sequence Classification" => "tutorials/sequence_classification.md",
            "Models and Examples" => "tutorials/model_zoo.md",
        ],
        "Ecosystem" => "ecosystem.md",
        "Reference" => [
        # This essentially collects docstrings, with a bit of introduction.
            "Built-in Layers" => "reference/models/layers.md",
            "Activation Functions" => "reference/models/activation.md",
            "Weight Initialisation" => "reference/utilities.md",
            "Loss Functions" => "reference/models/losses.md",
            "Training API" => "reference/training/reference.md",
            "Optimisation Rules" => "reference/training/optimisers.md",
            "Shape Inference" => "reference/outputsize.md",
            "Flat vs. Nested" => "reference/destructure.md",
            "Callback Helpers" => "reference/training/callbacks.md",
            "Gradients" => "reference/training/gradients.md",
            "Transfer Data to GPU -- MLDataDevices.jl" => "reference/data/mldatadevices.md",
            "Batching Data -- MLUtils.jl" => "reference/data/mlutils.md",
            "OneHotArrays.jl" => "reference/data/onehot.md",
            "Low-level Operations -- NNlib.jl" => "reference/models/nnlib.md",
            "Nested Structures -- Functors.jl" => "reference/models/functors.md",
         ],
    ]
)

doctestfilters = [
    r"(?:\d+ bytes(?:\. [\d.]+ KiB)?|[\d.]+ KiB)" => "NNN bytes", # summary sizes vary between Julia versions
    r"0\.(?:449|45)f0" => "0.45f0",                # seeded normal samples vary by Julia version
]
doctest(Flux; doctestfilters) # only test Flux modules

deploydocs(
    repo = "github.com/FluxML/Flux.jl.git",
    target = "build",
    push_preview = true
)
