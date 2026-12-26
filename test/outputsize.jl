@testset "basic" begin
  m = Chain(Conv((3, 3), 3 => 16), Conv((3, 3), 16 => 32))
  @test outputsize(m, (10, 10, 3, 1)) == (6, 6, 32, 1)

  m = Dense(10 => 5)
  @test_throws DimensionMismatch outputsize(m, (5, 2)) == (5, 1)
  @test outputsize(m, (10,); padbatch=true) == (5, 1)

  m = Chain(Dense(10 => 8, σ), Dense(8 => 5), Dense(5 => 2))
  @test outputsize(m, (10,); padbatch=true) == (2, 1)
  @test outputsize(m, (10, 30)) == (2, 30)

  m = Chain(Dense(10 => 8, σ), Dense(8 => 4), Dense(5 => 2))
  @test_throws DimensionMismatch outputsize(m, (10,))

  m = Flux.Scale(10)
  @test outputsize(m, (10, 1)) == (10, 1)

  m = Maxout(() -> Conv((3, 3), 3 => 16), 2)
  @test outputsize(m, (10, 10, 3, 1)) == (8, 8, 16, 1)

  m = flatten
  @test outputsize(m, (5, 5, 3, 10)) == (75, 10)

  m = Flux.unsqueeze(dims=3)
  @test outputsize(m, (5, 7, 13)) == (5, 7, 1, 13)

  m = Flux.Bilinear((10, 10) => 7)
  @test outputsize(m, (10,)) == (7,)
  @test outputsize(m, (10, 32)) == (7, 32)

  m = Chain(Conv((3, 3), 3 => 16), BatchNorm(16), flatten, Dense(1024, 10))
  @test outputsize(m, (10, 10, 3, 50)) == (10, 50)
  @test outputsize(m, (10, 10, 3, 2)) == (10, 2)

  m = SkipConnection(Conv((3, 3), 3 => 16; pad = 1), (mx, x) -> cat(mx, x; dims = 3))
  @test outputsize(m, (10, 10, 3, 1)) == (10, 10, 19, 1)

  m = Parallel((mx, x) -> cat(mx, x; dims = 3), Conv((3, 3), 3 => 16; pad = 1), identity)
  @test outputsize(m, (10, 10, 3, 1)) == (10, 10, 19, 1)
end

@testset "embedding" begin
  # The input size is that of the array of indices, not of the one-hot array
  m = Embedding(100 => 8)
  @test outputsize(m, (12,)) == size(m(rand(1:100, 12))) == (8, 12)
  @test outputsize(m, (12, 4)) == size(m(rand(1:100, 12, 4))) == (8, 12, 4)
  @test outputsize(m, (5, 6, 7)) == size(m(rand(1:100, 5, 6, 7))) == (8, 5, 6, 7)
  @test outputsize(m, (12,); padbatch=true) == (8, 12, 1)

  m = Embedding(100 => 8; padding_idx=1)
  @test outputsize(m, (12, 4)) == size(m(rand(1:100, 12, 4))) == (8, 12, 4)

  m = Chain(Embedding(100 => 8), Dense(8 => 3), x -> sum(x; dims=2))
  @test outputsize(m, (12, 4)) == size(m(rand(1:100, 12, 4))) == (3, 1, 4)

  @test_throws DimensionMismatch outputsize(Chain(Embedding(100 => 8), Dense(7 => 3)), (12,))
end

@testset "embedding bag" begin
  # Each column of indices is one bag, reduced to one column of the output
  m = EmbeddingBag(100 => 8)
  @test outputsize(m, (5,)) == size(m(rand(1:100, 5))) == (8,)
  @test outputsize(m, (5, 3)) == size(m(rand(1:100, 5, 3))) == (8, 3)
  @test outputsize(m, (5, 3, 2)) == size(m(rand(1:100, 5, 3, 2))) == (8, 3, 2)
  @test outputsize(m, (5,); padbatch=true) == (8, 1)
  @test outputsize(EmbeddingBag(100 => 8, sum), (5, 3)) == (8, 3)

  # A vector of bags, and the `(data, at)` form, go through the same method
  nils(n) = fill(Flux.nil, n)
  @test size(m([nils(3), nils(4)])) == size(m([rand(1:100, 3), rand(1:100, 4)])) == (8, 2)
  @test size(m(nils(7), [1, 4])) == size(m(rand(1:100, 7), [1, 4])) == (8, 2)

  m = Chain(EmbeddingBag(100 => 8), Dense(8 => 3))
  @test outputsize(m, (5, 3)) == size(m(rand(1:100, 5, 3))) == (3, 3)

  @test_throws DimensionMismatch outputsize(Chain(EmbeddingBag(100 => 8), Dense(7 => 3)), (5,))
end

@testset "multiple inputs" begin
  m = Parallel(vcat, Dense(2 => 4, relu), Dense(3 => 6, relu))
  @test outputsize(m, (2,), (3,)) == (10,)
  @test outputsize(m, ((2,), (3,))) == (10,)
  @test outputsize(m, (2,), (3,); padbatch=true) == (10, 1)
  @test outputsize(m, (2,7), (3,7)) == (10, 7)

  m = Chain(m, Dense(10 => 13, tanh), softmax)
  @test outputsize(m, (2,), (3,)) == (13,)
  @test outputsize(m, ((2,), (3,))) == (13,)
  @test outputsize(m, (2,), (3,); padbatch=true) == (13, 1)
  @test outputsize(m, (2,7), (3,7)) == (13, 7)
end

@testset "tuple-valued outputs" begin
  # PairwiseFusion returns a tuple of each layer's output
  m = PairwiseFusion(+, Dense(10 => 5), Dense(5 => 3))
  @test outputsize(m, (10,), (5,)) == size.(m(randn(Float32, 10), randn(Float32, 5))) == ((5,), (3,))
  @test outputsize(m, (10, 4), (5, 4)) == ((5, 4), (3, 4))
  @test outputsize(m, (10,), (5,); padbatch=true) == ((5, 1), (3, 1))

  # Recurrent cells return (output, state); LSTMCell nests the state as (h, c)
  @test outputsize(RNNCell(3 => 5), (3,)) == ((5,), (5,))
  @test outputsize(RNNCell(3 => 5), (3, 4)) == ((5, 4), (5, 4))
  @test outputsize(LSTMCell(3 => 5), (3,)) == ((5,), ((5,), (5,)))
  @test outputsize(LSTMCell(3 => 5), (3, 4)) == ((5, 4), ((5, 4), (5, 4)))
  @test outputsize(GRUCell(3 => 5), (3, 4)) == ((5, 4), (5, 4))

  m = LSTM(3 => 5; return_state = true)
  x = randn(Float32, 3, 7, 2)
  y = m(x)
  @test outputsize(m, (3, 7, 2)) == (size(y[1]), size.(y[2])) == ((5, 7, 2), ((5, 2), (5, 2)))
  @test outputsize(RNN(3 => 5; return_state = true), (3, 7))[1] == (5, 7)
end

@testset "activations" begin
  @testset for f in [celu, elu, gelu, hardsigmoid, hardtanh,
                     leakyrelu, lisht, logcosh, logσ, mish,
                     relu, relu6, rrelu, selu, σ, softplus,
                     softshrink, softsign, swish, tanhshrink, trelu]
    @test outputsize(Dense(10 => 5, f), (10, 1)) == (5, 1)
  end
end

@testset "conv" begin
  m = Conv((3, 3), 3 => 16)
  @test outputsize(m, (10, 10, 3, 1)) == (8, 8, 16, 1)
  m = Conv((3, 3), 3 => 16; stride = 2)
  @test outputsize(m, (5, 5, 3, 1)) == (2, 2, 16, 1)
  m = Conv((3, 3), 3 => 16; stride = 2, pad = 3)
  @test outputsize(m, (5, 5, 3, 1)) == (5, 5, 16, 1)
  m = Conv((3, 3), 3 => 16; stride = 2, pad = 3, dilation = 2)
  @test outputsize(m, (5, 5, 3, 1)) == (4, 4, 16, 1)
  @test_throws DimensionMismatch outputsize(m, (5, 5, 2))
  @test outputsize(m, (5, 5, 3, 100)) == (4, 4, 16, 100)

  m = ConvTranspose((3, 3), 3 => 16)
  @test outputsize(m, (8, 8, 3, 1)) == (10, 10, 16, 1)
  m = ConvTranspose((3, 3), 3 => 16; stride = 2)
  @test outputsize(m, (2, 2, 3, 1)) == (5, 5, 16, 1)
  m = ConvTranspose((3, 3), 3 => 16; stride = 2, pad = 3)
  @test outputsize(m, (5, 5, 3, 1)) == (5, 5, 16, 1)
  m = ConvTranspose((3, 3), 3 => 16; stride = 2, pad = 3, dilation = 2)
  @test outputsize(m, (4, 4, 3, 1)) == (5, 5, 16, 1)

  m = DepthwiseConv((3, 3), 3 => 6)
  @test outputsize(m, (10, 10, 3, 1)) == (8, 8, 6, 1)
  m = DepthwiseConv((3, 3), 3 => 6; stride = 2)
  @test outputsize(m, (5, 5, 3, 1)) == (2, 2, 6, 1)
  m = DepthwiseConv((3, 3), 3 => 6; stride = 2, pad = 3)
  @test outputsize(m, (5, 5, 3, 1)) == (5, 5, 6, 1)
  m = DepthwiseConv((3, 3), 3 => 6; stride = 2, pad = 3, dilation = 2)
  @test outputsize(m, (5, 5, 3, 1)) == (4, 4, 6, 1)

  m = CrossCor((3, 3), 3 => 16)
  @test outputsize(m, (10, 10, 3, 1)) == (8, 8, 16, 1)
  m = CrossCor((3, 3), 3 => 16; stride = 2)
  @test outputsize(m, (5, 5, 3, 1)) == (2, 2, 16, 1)
  m = CrossCor((3, 3), 3 => 16; stride = 2, pad = 3)
  @test outputsize(m, (5, 5, 3, 1)) == (5, 5, 16, 1)
  m = CrossCor((3, 3), 3 => 16; stride = 2, pad = 3, dilation = 2)
  @test outputsize(m, (5, 5, 3, 1)) == (4, 4, 16, 1)

  m = AdaptiveMaxPool((2, 2))
  @test outputsize(m, (10, 10, 3, 1)) == (2, 2, 3, 1)
  @test outputsize(m, (10, 10, 3); padbatch=true) == (2, 2, 3, 1)
  @test_throws DimensionMismatch outputsize(m, (10, 10, 3); padbatch=false)
  @test_throws DimensionMismatch outputsize(m, (10, 10, 10, 3, 1); padbatch=false)

  m = AdaptiveMeanPool((2, 2))
  @test outputsize(m, (10, 10, 3, 1)) == (2, 2, 3, 1)
  @test outputsize(m, (10, 10, 3); padbatch=true) == (2, 2, 3, 1)
  @test_throws DimensionMismatch outputsize(m, (10, 10, 3); padbatch=false)
  @test_throws DimensionMismatch outputsize(m, (10, 10, 10, 3, 1); padbatch=false)

  m = GlobalMaxPool()
  @test outputsize(m, (10, 10, 3, 1)) == (1, 1, 3, 1)

  m = GlobalMeanPool()
  @test outputsize(m, (10, 10, 3, 1)) == (1, 1, 3, 1)

  m = MaxPool((2, 2))
  @test outputsize(m, (10, 10, 3, 1)) == (5, 5, 3, 1)
  m = MaxPool((2, 2); stride = 1)
  @test outputsize(m, (5, 5, 4, 1)) == (4, 4, 4, 1)
  m = MaxPool((2, 2); stride = 2, pad = 3)
  @test outputsize(m, (5, 5, 2, 1)) == (5, 5, 2, 1)

  m = MeanPool((2, 2))
  @test outputsize(m, (10, 10, 3, 1)) == (5, 5, 3, 1)
  m = MeanPool((2, 2); stride = 1)
  @test outputsize(m, (5, 5, 4, 1)) == (4, 4, 4, 1)
  m = MeanPool((2, 2); stride = 2, pad = 3)
  @test outputsize(m, (5, 5, 2, 1)) == (5, 5, 2, 1)
end

@testset "upsample" begin
  # :bilinear and :trilinear use a kernel that can't index with Nil, see #2854
  for (m, sz) in [(Upsample(:bilinear, scale = 2), (3, 3, 2, 1)),
                  (Upsample(:bilinear, size = (5, 7)), (3, 3, 2, 1)),
                  (Upsample(:bilinear, scale = (1.5, 2)), (4, 3, 2, 1)),
                  (Upsample(:trilinear, scale = 2), (4, 4, 4, 2, 1)),
                  (Upsample(:trilinear, size = (5, 6, 7)), (4, 4, 4, 2, 1)),
                  (Upsample(:nearest, scale = 2), (3, 3, 2, 1))]
    @test outputsize(m, sz) == size(m(rand(Float32, sz...)))
  end
  @test outputsize(Upsample(:bilinear, scale = 2), (3, 3, 2); padbatch=true) == (6, 6, 2, 1)

  m = Chain(Conv((3, 3), 3 => 8, pad=1), Upsample(:bilinear, scale=2), Conv((3, 3), 8 => 4, pad=1))
  @test outputsize(m, (16, 16, 3, 1)) == (32, 32, 4, 1)
  m = @autosize (16, 16, 3, 1) Chain(Conv((3, 3), 3 => 8, pad=1), Upsample(:bilinear, scale=2), Conv((3, 3), _ => 4, pad=1))
  @test size(m[3].weight) == (3, 3, 8, 4)
end

@testset "activation functions" begin
  @testset "$f" for f in NNlib.ACTIVATIONS
    @test outputsize(Dense(3 => 4, getfield(NNlib, f)), (3, 1)) == (4, 1)
  end

  # functions from Base and SpecialFunctions, see #2588
  SF = Flux.NilNumber.SpecialFunctions
  @testset "$f" for f in [sin, cos, atan, sinh, cbrt, exp2, sinc,
                          SF.erf, SF.erfc, SF.erfcx, SF.loggamma, SF.digamma, SF.expint, SF.besselj0]
    @test outputsize(Dense(3 => 4, f), (3, 1)) == (4, 1)
  end

  m = @autosize (3, 1) Chain(Dense(_ => 4, gelu_erf), Dense(_ => 5, x -> x + sin(x)^2), Dense(_ => 2))
  @test size(m[3].weight) == (2, 5)

  # these went through `float(x)` and failed, some with a StackOverflowError
  @testset "$f" for f in [tanpi, sind, cosd, tand, secd, cscd, cotd, deg2rad, rad2deg, angle,
                          floor, ceil, trunc, round]
    @test outputsize(Dense(3 => 4, f), (3, 1)) == (4, 1)
  end
  @testset "$f" for f in [atan, hypot, fld, cld]
    @test f(Flux.nil, Flux.nil) === Flux.nil
    @test outputsize(Chain(Dense(3 => 4), x -> f.(x, x)), (3, 1)) == (4, 1)
  end
  @testset "$f with a number" for f in [atan, fld, cld, hypot]
    @test f(Flux.nil, 2.0f0) === f(1, Flux.nil) === Flux.nil
    @test outputsize(Chain(Dense(3 => 4), x -> f.(x, 2)), (3, 1)) == (4, 1)
  end
  @test fma(Flux.nil, 2.0f0, Flux.nil) === Flux.nil
  m = @autosize (3, 1) Chain(Dense(_ => 4), x -> atan.(x, 1), x -> round.(x), Dense(_ => 2))
  @test size(m[4].weight) == (2, 4)
end

@testset "normalisation" begin
  m = Dropout(0.1)
  @test outputsize(m, (10, 10)) == (10, 10)
  @test outputsize(m, (10,); padbatch=true) == (10, 1)

  m = AlphaDropout(0.1)
  @test outputsize(m, (10, 10)) == (10, 10)
  @test outputsize(m, (10,); padbatch=true) == (10, 1)

  # active layers run their noise path on the Nil array, see #2862
  @test Flux.Nil(Flux.nil) === Flux.nil
  m = AlphaDropout(0.5; active=true)
  @test outputsize(m, (3, 4)) == (3, 4)
  @test outputsize(AlphaDropout(1.0; active=true), (3, 4)) == (3, 4)
  @test outputsize(Flux.trainmode!(AlphaDropout(0.5)), (3, 4)) == (3, 4)
  @test outputsize(Dropout(0.5; active=true), (3, 4)) == (3, 4)
  m = Chain(Dense(3 => 4), AlphaDropout(0.2; active=true), Dense(4 => 2))
  @test outputsize(m, (3, 4)) == (2, 4)
  m = @autosize (3, 4) Chain(Dense(3 => 4), AlphaDropout(0.2; active=true), Dense(_ => 2))
  @test size(m[3].weight) == (2, 4)

  m = LayerNorm(32)
  @test outputsize(m, (32, 32, 3, 16)) == (32, 32, 3, 16)
  @test outputsize(m, (32, 32, 3); padbatch=true) == (32, 32, 3, 1)
  m2 = LayerNorm(3, 2)
  @test outputsize(m2, (3, 2)) == (3, 2) == size(m2(randn(3, 2)))

  m = BatchNorm(3)
  @test outputsize(m, (32, 32, 3, 16)) == (32, 32, 3, 16)
  @test outputsize(m, (32, 32, 3); padbatch=true) == (32, 32, 3, 1)
  @test_throws Exception m(randn(Float32, 32, 32, 5, 1))
  @test_throws DimensionMismatch outputsize(m, (32, 32, 5, 1))

  m = InstanceNorm(3)
  @test outputsize(m, (32, 32, 3, 16)) == (32, 32, 3, 16)
  @test outputsize(m, (32, 32, 3); padbatch=true) == (32, 32, 3, 1)
  @test_throws Exception m(randn(Float32, 32, 32, 5, 1))
  @test_throws DimensionMismatch outputsize(m, (32, 32, 5, 1))

  m = GroupNorm(16, 4)
  @test outputsize(m, (32, 32, 16, 16)) == (32, 32, 16, 16)
  @test outputsize(m, (32, 32, 16); padbatch=true) == (32, 32, 16, 1)
  @test_throws Exception m(randn(Float32, 32, 32, 15, 4))
  @test_throws DimensionMismatch outputsize(m, (32, 32, 15, 4))
end

@testset "autosize macro" begin
  m = @autosize (3,) Dense(_ => 4)
  @test randn(3) |> m |> size == (4,)

  m = @autosize (3, 1) Chain(Dense(_, 4), Dense(4 => 10), softmax)
  @test randn(3, 5) |> m |> size == (10, 5)
  
  m = @autosize (2, 3, 4, 5) Dense(_ => 10)  # goes by first dim, not 2nd-last
  @test randn(2, 3, 4, 5) |> m |> size == (10, 3, 4, 5)

  # Embedding's input is indices, so its vocabulary size can't be inferred:
  @test_throws ArgumentError("@autosize cannot infer the `_` in `Embedding(_ => out)`, as this is the vocabulary size, not a size of the input") @autosize (2, 3) Embedding(_ => 10)
  # but layers after it can be:
  m = @autosize (12, 4) Chain(Embedding(100 => 8), Dense(_ => 2))
  @test m[2].weight |> size == (2, 8)
  @test rand(1:100, 12, 4) |> m |> size == (2, 12, 4)
  # and the same for EmbeddingBag:
  @test_throws ArgumentError("@autosize cannot infer the `_` in `EmbeddingBag(_ => out)`, as this is the vocabulary size, not a size of the input") @autosize (5, 3) EmbeddingBag(_ => 10)
  m = @autosize (5, 3) Chain(EmbeddingBag(100 => 8), Dense(_ => 2))
  @test m[2].weight |> size == (2, 8)
  @test rand(1:100, 5, 3) |> m |> size == (2, 3)

  m = @autosize (9,) Dense(_ => div(_,2))
  @test randn(9) |> m |> size == (4,)

  m = @autosize (3,) Chain(one = Dense(_ => 4), two = softmax)  # needs kw
  @test randn(3) |> m |> size == (4,)
  
  m = @autosize (3,) Chain(; one = Dense(_ => 4), two = softmax)  # needs parameters
  @test randn(3) |> m |> size == (4,)

  m = @autosize (3, 45) Maxout(() -> Dense(_ => 6, tanh), 2)    # needs ->, block
  @test randn(3, 45) |> m |> size == (6, 45)

  # here Parallel gets two inputs, no problem:
  m = @autosize (3,) Chain(SkipConnection(Dense(_ => 4), Parallel(vcat, Dense(_ => 5), Dense(_ => 6))), Flux.Scale(_))
  @test randn(3) |> m |> size == (11,)
  
  # like Dense, LayerNorm goes by the first dimension:
  m = @autosize (3, 4, 5) LayerNorm(_)
  @test rand(3, 6, 7) |> m |> size == (3, 6, 7)

  # so does Scale, as its docstring says:
  m = @autosize (3, 4, 5) Flux.Scale(_)
  @test m.scale |> size == (3,)
  @test rand(3, 6, 7) |> m |> size == (3, 6, 7)

  # recurrent layers take (in, len, batch_size), so they go by the first dimension, not the length:
  for R in (RNN, LSTM, GRU, GRUv3)
    m = @autosize (3, 10, 4) R(_ => 5)
    @test m.cell.Wi |> size |> last == 3
    @test rand(Float32, 3, 10, 4) |> m |> size == (5, 10, 4)
    m = @autosize (3, 10) R(_ => 5)  # unbatched (in, len)
    @test m.cell.Wi |> size |> last == 3
  end
  m = @autosize (3, 10, 4) Chain(Dense(_ => 8), LSTM(_ => 16), Dense(_ => 2))
  @test m[2].cell.Wi |> size |> last == 8
  @test rand(Float32, 3, 10, 4) |> m |> size == (2, 10, 4)
  m = @autosize (3, 10, 4) Chain(RNN(_ => 6; return_state = true), first, GRU(_ => 2))
  @test m[3].cell.Wi |> size |> last == 6
  for C in (RNNCell, LSTMCell, GRUCell, GRUv3Cell)
    m = @autosize (3, 4) C(_ => 5)
    @test m.Wi |> size |> last == 3
  end

  m = @autosize (3, 3, 10) LayerNorm(_, _)  # does not check that sizes match
  @test rand(3, 3, 10) |> m |> size == (3, 3, 10)
  
  m = @autosize (3,) Flux.Bilinear(_ => 10)
  @test randn(3) |> m |> size == (10,)

  m = @autosize (3, 1) Flux.Bilinear(_ => 10)
  @test randn(3, 4) |> m |> size == (10, 4)
  
  m = @autosize (3,) SkipConnection(Dense(_ => _), Flux.Bilinear(_ => 10))  # Bilinear gets two inputs
  @test randn(3, 4) |> m |> size == (10, 4)
  
  @test_throws Exception @eval @autosize (3,) Flux.Bilinear((_,3) => 10)
  
  # first docstring example
  m = @autosize (3, 1) Chain(Dense(_ => 2, sigmoid), BatchNorm(_, affine=false))
  @test randn(3, 4) |> m |> size == (2, 4)
  
  # evil docstring example
  img = [28, 28];
  m = @autosize (img..., 1, 32) Chain(              # size is only needed at runtime
         Chain(c = Conv((3,3), _ => 5; stride=2, pad=SamePad()),
               p = MeanPool((3,3)),
               b = BatchNorm(_),
               f = Flux.flatten),
         Dense(_ => _÷4, relu, init=Flux.rand32),   # can calculate output size _÷4
         SkipConnection(Dense(_ => _, relu), +),
         Dense(_ => 10),
      )
  @test randn(Float32, img..., 1, 32) |> m |> size == (10, 32)
  
  # https://github.com/FluxML/Flux.jl/issues/2086
  m = @autosize (3, 1) Chain(; c = Dense(_ => 2, sigmoid), b = BatchNorm(_, affine=false))
  @test randn(Float32, 3, 32) |> m |> size == (2, 32)

  # DepthwiseConv (a function returning Conv) and function/callable layer constructors (#2939)
  m = @autosize (10, 10, 3, 2) DepthwiseConv((3, 3), _ => 6)
  @test m isa Conv
  @test m.groups == 3
  @test size(m.weight) == (3, 3, 1, 6)
  @test randn(Float32, 10, 10, 3, 2) |> m |> size == (8, 8, 6, 2)

  m = @autosize (10, 3, 2) DepthwiseConv((3,), _ => 2 * _)
  @test m.groups == 3
  @test size(m.weight) == (3, 1, 6)
  @test randn(Float32, 10, 3, 2) |> m |> size == (8, 6, 2)

  m = @autosize (10, 10, 3, 2) Chain(
    Conv((3, 3), _ => 4, relu; pad=1),
    DepthwiseConv((3, 3), _ => 8; pad=1),
    Flux.flatten,
    Dense(_ => 2),
  )
  @test m[2].groups == 4
  @test randn(Float32, 10, 10, 3, 2) |> m |> size == (2, 2)

  conv_bn((in, out)) = Chain(Conv((3, 3), in => out; pad=1), BatchNorm(out, relu))
  m = @autosize (10, 10, 3, 2) Chain(conv_bn(_ => 8), Flux.flatten, Dense(_ => 2))
  @test size(m[1][1].weight) == (3, 3, 3, 8)
  @test randn(Float32, 10, 10, 3, 2) |> m |> size == (2, 2)
end

@testset "LazyLayer" begin
  # This is what `@autosize` uses, ideally nobody should make these by hand!
  # Implicitly testeed by the macro, explicitly here too: 
  ld = Flux.LazyLayer("Dense(_ => 3, relu; init=??)", x -> Dense(Flux.autosizefor(Dense, x) => 3, relu, init=ones), nothing)

  lm = Chain(ld, Flux.Scale(3))
  @test string(ld) == "LazyLayer(Dense(_ => 3, relu; init=??))"
  @test_throws Exception Flux.striplazy(lm)

  @test lm([1,2]) == [3,3,3]

  @test string(ld) == "LazyLayer(Dense(2 => 3, relu))"
  @test Flux.striplazy(ld) isa Dense

  @test_throws Exception Flux.trainables(lm)
  @test_throws Exception gradient(x -> sum(abs2, lm(x)), [1,2])
  @test_throws Exception gradient(m -> sum(abs2, Flux.striplazy(m)([1,2])), ld)
  
  # Can't let |> gpu act before the arrays are materialized... so it's an error: 
  @test_throws ErrorException @eval @autosize (1,2,3) Dense(_=>2) |> f64
end

# A user-defined recurrent cell, for the `Recurrence` tests below.
struct AutosizeTestCell
  W::Matrix{Float32}
end
AutosizeTestCell((in, out)::Pair{<:Integer,<:Integer}) = AutosizeTestCell(randn(Float32, out, in))
Flux.initialstates(c::AutosizeTestCell) = zeros(Float32, size(c.W, 1))
function (c::AutosizeTestCell)(x::AbstractVecOrMat, h)
  h′ = tanh.(c.W * x .+ h)
  return h′, h′
end

@testset "autosize with Recurrence" begin
  # `Recurrence` asks its cell for the initial state before calling it, while inside `@autosize`
  # a cell with `_` is still a `LazyLayer`.
  x = randn(Float32, 3, 10, 4)  # (in, len, batch)
  m = @autosize (3, 10, 4) Recurrence(RNNCell(_ => 5))
  @test m isa Recurrence
  @test m.cell isa RNNCell
  @test size(m.cell.Wi) == (5, 3)
  @test size(m(x)) == (5, 10, 4)

  m = @autosize (3, 10, 4) Recurrence(GRUCell(_ => 5))
  @test m.cell isa GRUCell
  @test size(m.cell.Wi) == (15, 3)
  @test size(m(x)) == (5, 10, 4)

  m = @autosize (3, 10, 4) Recurrence(GRUv3Cell(_ => 5))
  @test m.cell isa GRUv3Cell
  @test size(m.cell.Wi, 2) == 3
  @test size(m(x)) == (5, 10, 4)

  m = @autosize (3, 10, 4) Recurrence(LSTMCell(_ => 5))  # the state is a tuple `(h, c)`
  @test m.cell isa LSTMCell
  @test size(m.cell.Wi, 2) == 3
  @test size(m(x)) == (5, 10, 4)

  m = @autosize (3, 10) Recurrence(RNNCell(_ => 5))  # unbatched
  @test size(m.cell.Wi, 2) == 3
  @test size(m(x[:, :, 1])) == (5, 10)

  m = @autosize (3, 10, 4) Chain(Dense(_ => 6), Recurrence(GRUCell(_ => 5)), x -> x[:, end, :], Dense(_ => 2))
  @test m[2].cell isa GRUCell
  @test size(m[2].cell.Wi, 2) == 6
  @test size(m(x)) == (2, 4)

  m = @autosize (3, 10, 4) SkipConnection(Recurrence(RNNCell(_ => 3)), +)
  @test m.layers.cell isa RNNCell
  @test size(m(x)) == (3, 10, 4)

  m = @autosize (3, 10, 4) Parallel(vcat, Recurrence(RNNCell(_ => 5)), Recurrence(LSTMCell(_ => 2)))
  @test size(m(x)) == (7, 10, 4)

  # a custom cell, constructed from `in => out`
  m = @autosize (3, 10, 4) Recurrence(AutosizeTestCell(_ => 5))
  @test m.cell isa AutosizeTestCell
  @test size(m(x)) == (5, 10, 4)

  # a lazy cell that is already built is used as it is
  l = Flux.LazyLayer("RNNCell(_ => 5)", x -> RNNCell(Flux.autosizefor(RNNCell, x) => 5), RNNCell(3 => 5))
  @test size(Recurrence(l)(x)) == (5, 10, 4)

  # gradients flow through a model built this way
  m = @autosize (3, 10, 4) Recurrence(LSTMCell(_ => 5))
  g = gradient(m -> sum(abs2, m(x)), m)[1]
  @test size(g.cell.Wi) == size(m.cell.Wi)
  @test !all(iszero, g.cell.Wi)
end

@testset "type matching" begin
  # Check that _match_eltype doesn't replace this with an array of Float32:
  @test Flux._match_eltype(Dense(2=>3), fill(Flux.Nil(),2,4)) isa Matrix{Flux.Nil}
  # For RNN etc there's a special path:
  @test RNN(2=>3)(fill(Flux.Nil(),2,4)) isa Matrix{Flux.Nil}
end

struct AutosizeConvBuilder
  k::Int
end
(b::AutosizeConvBuilder)((in, out)::Pair) = Conv((b.k, b.k), in => out; pad=1)

_autosize_mlp_block((in, out)::Pair) = Chain(Dense(in => out, relu), LayerNorm(out))
Flux.autosizefor(::typeof(_autosize_mlp_block), x::AbstractArray) = size(x, 1)

@testset "autosize with callable builders and custom autosizefor" begin
  builder = AutosizeConvBuilder(3)
  m = @autosize (8, 8, 3, 2) Chain(builder(_ => 6), Flux.flatten, Dense(_ => 2))
  @test size(m[1].weight) == (3, 3, 3, 6)
  @test randn(Float32, 8, 8, 3, 2) |> m |> size == (2, 2)

  # Factory function with custom autosizefor selecting the first dimension
  m = @autosize (4, 10, 2) Chain(_autosize_mlp_block(_ => 6), Dense(_ => 3))
  @test size(m[1][1].weight) == (6, 4)
  @test randn(Float32, 4, 10, 2) |> m |> size == (3, 10, 2)
end
