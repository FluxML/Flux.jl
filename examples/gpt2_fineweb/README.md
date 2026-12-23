# GPT-2 pretraining on FineWeb-Edu

Pretrains a **GPT-2** language model from scratch, following Karpathy's
[build-nanogpt](https://github.com/karpathy/build-nanogpt) reproduction of GPT-2 (124M): the same
architecture, data (the 10B-token sample of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)),
optimizer and schedule. The same training script comes in four versions, side by side:

| folder | framework | the training step |
| --- | --- | --- |
| [`flux-reactant/`](flux-reactant/) | Flux + [Reactant](https://github.com/EnzymeAD/Reactant.jl) | compiled into a single XLA program by `Flux.trainstep!`; no CUDA.jl. **The reference version.** |
| [`flux-cuda/`](flux-cuda/) | Flux + [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) | runs eagerly on `CuArray`s, differentiated by Zygote, with cuDNN's flash attention |
| [`lux-reactant-nitro/`](lux-reactant-nitro/) | Lux + [ReactantNitro](https://github.com/EnzymeAD/ReactantNitro.jl) | an XLA program compiled by Nitro, which runs the loop; differentiated by Enzyme |
| [`pytorch/`](pytorch/) | PyTorch | a port of the reference, for comparison |

The two Flux versions share everything but their entry point: [`flux-cuda/train.jl`](flux-cuda/train.jl)
includes the model, data pipeline, HellaSwag evaluation and training loop from
[`flux-reactant/`](flux-reactant/), and only chooses the device and the precision of matrix
multiplications. The Lux version includes the data pipeline of [`flux-reactant/`](flux-reactant/),
and writes the model, the optimizer and the evaluations as a Nitro experiment. The PyTorch port
reimplements them with the same presets, initialization, optimizer, schedule, evaluation and log
format. The four read the same tokenized data from `data/`, which whichever runs first writes.

## What it does

- **Data** — the documents are streamed from the Hub and tokenized with GPT-2's BPE (the
  `openai-community/gpt2` tokenizer), each prefixed with `<|endoftext|>`, and the token ids are
  packed into rows of `block_size + 1` tokens. On the first run, the rows are written to
  `data/<dataset>/` (2 bytes per token), which later runs load; `datasets` memory-maps them, and
  training reads them sequentially. In Julia, this goes through
  [HuggingFaceDatasets.jl](https://github.com/JuliaGenAI/HuggingFaceDatasets.jl) and
  [HuggingFaceTokenizers.jl](https://github.com/MurrellGroup/HuggingFaceTokenizers.jl).
- **Model** — GPT-2: token and learned position embeddings, a stack of pre-LayerNorm transformer
  blocks (causal attention with 12 heads, its queries, keys and values computed by one projection,
  and a GELU MLP), a final LayerNorm, and an output layer tied to the token embedding. The
  vocabulary is padded from 50257 to 50304 tokens. Weights are initialized as in GPT-2 (std 0.02,
  residual projections scaled by `1/√(2·n_layer)`).
- **Training** — `AdamW` (β = (0.9, 0.95), weight decay 0.1 on matrices only), gradient clipping,
  linear warmup and cosine decay of the learning rate, and gradient accumulation to reach 2^19
  tokens per optimizer step. By default, weights and activations are in bfloat16, LayerNorm
  parameters stay in `Float32`, and the optimizer updates `Float32` copies of the parameters.
- **Evaluation** — validation loss, text samples from the prompt *"Hello, I'm a language model,"*
  (top-k sampling) and, for FineWeb-Edu, [HellaSwag](https://rowanzellers.com/hellaswag)
  accuracy, every 250 steps. The Julia scripts save checkpoints with the model and optimizer
  state to resume from.

Two presets:

| preset | model | data | tokens/step | steps | tokens |
| --- | --- | --- | --- | --- | --- |
| `fineweb` | GPT-2 124M (12 layers, 768 wide, context 1024) | FineWeb-Edu `sample-10BT` | 2^19 | 19073 | 10B |
| `tinystories` | 30M (6 layers, 384 wide, context 512) | [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | 2^16 | 7232 | 474M (1 epoch) |

## Running

```console
$ cd examples/gpt2_fineweb/flux-reactant      # or flux-cuda
$ julia --project=. -e 'using Pkg; Pkg.instantiate()'
$ julia --project=. train.jl --preset tinystories
$ julia --project=. train.jl --preset fineweb

$ cd examples/gpt2_fineweb/lux-reactant-nitro
$ julia --project=. -e 'using Pkg; Pkg.instantiate()'
$ julia --threads=1,0 --project=. train.jl --preset tinystories

$ cd examples/gpt2_fineweb/pytorch
$ uv sync
$ uv run python train_gpt2.py --preset fineweb
```

The Flux environments use Flux from this checkout and NNlib 0.9.59 (0.9.60 with Reactant), which
include the Reactant mixed precision fix of NNlib 0.9.56
([NNlib.jl#872](https://github.com/FluxML/NNlib.jl/pull/872)).
The Lux environment uses registered releases only (Lux 1.31, ReactantNitro 0.2, Reactant 0.2.307).

The scripts share the preset, batch size, precision, learning-rate and evaluation options
(`--help` lists them), write `log/log.txt` in their own folder, and print the same training log
lines. The Julia versions also save resumable checkpoints. The first run with a preset
streams and tokenizes its dataset into `data/<dataset>/`: ~1 min and 0.95 GB for TinyStories,
~30 min (28.5 GB streamed) and 20 GB for FineWeb-Edu. See each folder's README for the details.

## Performance

Measured on **23 December 2026** on an **RTX 5090 (32 GB)** with driver 595.99. GPT-2 124M uses
`--preset fineweb --batchsize 16 --precision bf16`: 32 micro-batches of 16 × 1024 tokens per
optimizer step (2^19 tokens). Each run takes **eight optimizer steps**, with validation,
sampling, HellaSwag and checkpoints disabled. Steady rates use steps 2–8; the first step
includes compilation, but excludes package loading and data preparation. These are short
benchmarks, not full training runs.

Both Flux environments use Julia 1.13.5 (32 threads), Flux master at
[`9e70594`](https://github.com/FluxML/Flux.jl/commit/9e70594e65606cd56023a966f6c2be650c718432),
NNlib 0.9.62, Optimisers 0.4.14 and MLDataDevices 1.18.2. The CUDA.jl one uses CUDA.jl and
cuDNN.jl 6.6.0, GPUArrays 12.5.0, cuDNN 9.29 and Zygote 0.7.23; the Reactant one uses
Reactant 0.2.322. The Lux environment uses Julia 1.13.5 with `--threads=1,0`, Lux 1.33.0,
ReactantNitro 0.2.6, Optimisers 0.4.14, NNlib 0.9.62 and Reactant 0.2.322. PyTorch is
2.16.0+cu132, with cuDNN 9.28, `datasets` 5.2 and 16 CPU threads. Each compiled PyTorch run
starts with separate empty Inductor and Triton caches.

| | tokens/s | vs PyTorch `--compile` | first step | peak memory in use / reserved |
| --- | --- | --- | --- | --- |
| [Flux + Reactant](flux-reactant/) | 191k | 1.16× | 195 s | 9.9 / 16.0 GiB |
| [Lux + ReactantNitro](lux-reactant-nitro/) | 189k | 1.15× | 110 s | 11.3 / 16.0 GiB |
| [Flux + CUDA.jl](flux-cuda/) | 171k | 1.04× | 48.2 s | 19.2 / 19.3 GiB |
| [PyTorch](pytorch/), `--attn math` | 67k | 0.41× | 8.0 s | 26.3 / 27.4 GiB |
| [PyTorch](pytorch/), `--attn math --compile` | 107k | 0.65× | 17.7 s | 25.4 / 25.9 GiB |
| [PyTorch](pytorch/), `--attn flash` (the default) | 159k | 0.97× | 3.4 s | 16.5 / 16.7 GiB |
| [PyTorch](pytorch/), `--attn flash --compile` | 164k | 1.00× | 12.6 s | 16.5 / 16.8 GiB |

*tokens/s* is the steady rate, and the speedup is relative to PyTorch with flash attention and
`--compile`. The Lux row averages two runs, whose first steps took 116 and 104 s. The memory
peaks come from the same eight-step runs, including model/optimizer setup and the first step;
GiB means 2^30 bytes. These are allocator counters, not total device memory as reported by
`nvidia-smi`.

Reactant preallocation was disabled with `XLA_REACTANT_GPU_PREALLOCATE=false`; the scripts
otherwise reserve 90% of GPU memory. Its counters are `Reactant.XLA.allocatorstats()`'s
`peak_bytes_in_use` and `peak_pool_bytes`. CUDA uses the memory pool's `USED_MEM_HIGH` and
`RESERVED_MEM_HIGH`; PyTorch uses `max_memory_allocated()` and `max_memory_reserved()`.
Both Reactant versions reserve more than they use because the host queues micro-batches ahead
of the device.

To reproduce the Julia timing run from either Flux environment:

```console
$ XLA_REACTANT_GPU_PREALLOCATE=false julia --threads=32 --project=. train.jl --preset fineweb --steps 8 --eval-every 0 --hellaswag-every 0 --ckpt-every 0
```

and from the Lux environment:

```console
$ XLA_REACTANT_GPU_PREALLOCATE=false julia --threads=1,0 --project=. train.jl --preset fineweb --steps 8 --eval-every 0 --hellaswag-every 0 --ckpt-every 0
```

For PyTorch, use `--preset fineweb --steps 8 --eval-every 0 --hellaswag-every 0` and each
attention/compilation combination in the table. Set `TORCHINDUCTOR_CACHE_DIR` and
`TRITON_CACHE_DIR` to fresh directories for each compiled run, and `OMP_NUM_THREADS=16` and
`MKL_NUM_THREADS=16` to match the CPU thread count.

- **Reactant** compiles the forward pass, the backward pass and the optimizer update into one XLA
  program, which fuses the elementwise operations and plans the memory of the whole step. NNlib's
  `scaled_dot_product_attention`, which the attention calls, compiles to cuDNN's flash-attention
  kernels for bfloat16 inputs, in the forward and the backward pass
  ([Reactant.jl#3615](https://github.com/EnzymeAD/Reactant.jl/pull/3615)). Flux + Reactant is
  12% faster than CUDA.jl and 16% faster than compiled PyTorch with flash attention, with 60% of
  its memory in use. Its first step includes compiling that program, whose compile time grows
  quadratically with the number of arrays
  ([Reactant.jl#3511](https://github.com/EnzymeAD/Reactant.jl/issues/3511)): computing the
  queries, keys and values with one projection leaves 148 parameter arrays, each with its
  optimizer state. The activations stay in bfloat16 with `Float32` LayerNorm parameters, and
  under Reactant, NNlib computes LayerNorm's variance about a detached copy of the mean, which
  drops a zero gradient term from the backward pass
  ([NNlib.jl#920](https://github.com/FluxML/NNlib.jl/pull/920)).
- **Lux + ReactantNitro** compiles the same program through Nitro, which owns the loop,
  accumulating the gradients of the 32 micro-batches and updating the parameters with the
  optimizer. Its model calls `scaled_dot_product_attention` with `is_causal = true` too, and
  reaches 189k tokens/s, 1% below Flux + Reactant. Its first step takes 104–116 s, compared with
  195 s for Flux; why has not been investigated, but Nitro flattens the parameters and the
  optimizer state into one buffer per parameter group, which keeps the optimizer program from
  growing with the number of arrays
  ([Reactant.jl#3511](https://github.com/EnzymeAD/Reactant.jl/issues/3511)). Its
  precision policy is PyTorch's: `Float32` parameters, of which the model sees a bfloat16 copy,
  but for the LayerNorm ones, with LayerNorm and the loss computed in `Float32`. The 30M-parameter
  `tinystories` run trains to a validation loss close to the Flux version's (1.501 after 7000
  steps, against 1.488 after 7232), see [`lux-reactant-nitro/`](lux-reactant-nitro/#results).
- **Flux + Reactant and Lux + ReactantNitro** run the micro-batches the same way. `trainstep!`
  returns the loss on the device ([#2825](https://github.com/FluxML/Flux.jl/pull/2825)), and the
  training loop reads the 32 losses once every micro-batch of the step is queued, so that loading
  a batch overlaps the micro-batches before it, as Nitro does. Under Reactant, `AccumGrad` skips
  the optimizer update on the micro-batches that only accumulate
  ([Optimisers.jl#249](https://github.com/FluxML/Optimisers.jl/pull/249)), where Nitro runs a
  separate optimizer program once per step.
- **CUDA.jl** runs the attention as cuDNN's flash-attention kernels, LayerNorm and the
  cross-entropy as fused kernels. Flux 0.16.15 paces garbage collections between micro-batches
  and runs a full collection after the first step that compiles; no manual collections are needed.
- **PyTorch** runs eagerly too, with flash attention by default; `--attn math` materializes the
  attention matrix. `--compile` compiles the model, excluding the
  loss and optimizer update. Its precision policy differs from Flux's: it keeps `Float32`
  parameters, uses bfloat16 autocast, and casts logits to `Float32` for the loss. Flux uses
  bfloat16 weights with `Float32` LayerNorm parameters and master weights, and accumulates the
  loss in `Float32` without copying all the logits to that type. See [`pytorch/`](pytorch/).
