
@testset "Losses" begin

x = [1.,2.,3.]
cx = gpu(x)
@test crossentropy(x,x) ≈ crossentropy(cx,cx)
@test crossentropy(x,x, agg=identity) ≈ crossentropy(cx,cx, agg=identity) |> cpu
@test crossentropy(x,x, agg=x->mean([1.0;2.0;3.0].*x)) ≈ crossentropy(cx,cx, agg=x->mean(gpu([1.0;2.0;3.0]).*x))

x = [-1.1491, 0.8619, 0.3127]
y = [1, 1, 0.]
@test binarycrossentropy(σ.(x), y) ≈ binarycrossentropy(gpu(σ.(x)), gpu(y))
@test logitbinarycrossentropy(x, y) ≈ logitbinarycrossentropy(gpu(x), gpu(y))

x = [0.268941  0.5  0.268941
     0.731059  0.5  0.731059]
y = [0  1  0
     1  0  1]
@test binary_focal_loss(x, y) ≈ binary_focal_loss(gpu(x), gpu(y))

x = softmax(reshape(-7:7, 3, 5) .* 1f0)
y = [1  0  0  0  1
     0  1  0  1  0
     0  0  1  0  0]
@test focal_loss(x, y) ≈ focal_loss(gpu(x), gpu(y))

@testset "GPU: $loss" for loss in ALL_LOSSES
  # let's stay far from the boundaries to avoid problems with finite differences gradients
  x = 0.1f0 .+ 0.8f0 .* rand(Float32, 3, 4)
  y = 0.1f0 .+ 0.8f0 .* rand(Float32, 3, 4)
  @test loss(x, y) ≈ loss(gpu(x), gpu(y))

  test_gradients(loss, x, y, test_gpu=true, test_cpu=false, reference=AutoZygote(), compare=nothing)

  @testset "$lowprec" for lowprec in (f16, bf16)
    x16, y16 = lowprec(x), lowprec(y)
    l = loss(gpu(x16), gpu(y16))
    @test l isa Float32
    @test l ≈ loss(x16, y16)
    g = gradient(loss, gpu(x16), gpu(y16))[1]
    @test g isa CuArray{eltype(x16)}
    @test cpu(g) ≈ gradient(loss, x16, y16)[1]
  end
end

@testset "GPU: $loss with class labels" for loss in (crossentropy, logitcrossentropy)
  x = softmax(randn(Float32, 5, 6))
  y = rand(1:5, 6)
  @test loss(gpu(x), gpu(y)) ≈ loss(x, y)
  @test cpu(loss(gpu(x), gpu(y); agg = identity)) ≈ loss(x, y; agg = identity)
  @test loss(gpu(x), gpu(onehotbatch(y, 1:5))) ≈ loss(x, y)
  @test cpu(gradient(x -> loss(x, gpu(onehotbatch(y, 1:5))), gpu(x))[1]) ≈ gradient(x -> loss(x, y), x)[1]
  @test_throws ArgumentError loss(gpu(x), gpu([0; y[2:end]]))

  xt = gpu(permutedims(x))
  for wrapped in (xt', PermutedDimsArray(xt, (2, 1))), target in (gpu(y), gpu(onehotbatch(y, 1:5)))
    @test loss(wrapped, target) ≈ loss(x, y)
  end
  @test cpu(gradient(xt -> loss(xt', gpu(onehotbatch(y, 1:5))), xt)[1]) ≈ gradient(x -> loss(x, y), x)[1]'

  test_gradients(loss, x, y, test_gpu=true, test_cpu=false, reference=AutoZygote(), compare=nothing)

  @testset "$lowprec" for lowprec in (f16, bf16)
    x16 = lowprec(x)
    g = gradient(x -> loss(x, gpu(y)), gpu(x16))[1]
    @test g isa CuArray{eltype(x16)}
    @test cpu(g) ≈ gradient(x -> loss(x, y), x16)[1]
  end

  x3 = softmax(randn(Float32, 3, 5, 4); dims = 2)
  y3 = rand(1:5, 3, 4)
  @test loss(gpu(x3), gpu(y3); dims = 2) ≈ loss(x3, y3; dims = 2)
  test_gradients((x, y) -> loss(x, y; dims = 2), x3, y3, test_gpu=true, test_cpu=false, reference=AutoZygote(), compare=nothing)
end

@testset "GPU: fused integer-label logitcrossentropy" begin
  x = randn(Float32, 257, 3, 2)
  y = Int32[1 128; 129 257; 256 3]
  weights = Float32[1 -2; 0 3; 2 4]
  gx, gy, gw = gpu(x), gpu(y), gpu(weights)
  losses = logitcrossentropy(gx, gy; agg = identity)
  @test losses isa CuArray{Float32,2}
  @test cpu(losses) ≈ logitcrossentropy(x, y; agg = identity)
  weighted_loss(x, y, w) = logitcrossentropy(x, y; agg = losses -> sum(losses .* w))
  @test cpu(gradient(x -> weighted_loss(x, gy, gw), gx)[1]) ≈
        gradient(x -> weighted_loss(x, y, weights), x)[1]
  @test_throws DimensionMismatch logitcrossentropy(gx, gpu(y[1:2, :]); agg = identity)
  @test_throws ArgumentError logitcrossentropy(gx, gy .+ Int32(1); agg = identity)

  # A large common offset must not erase the loss of a confidently correct prediction.
  confident = gpu(reshape(Float32[1_000_000, 999_980, 999_980], 3, 1))
  target = gpu(Int32[1])
  s = exp(-20f0)
  @test logitcrossentropy(confident, target) ≈ log1p(2s)
  @test vec(cpu(gradient(x -> logitcrossentropy(x, target), confident)[1])) ≈
        Float32[-2s, s, s] ./ (1 + 2s)

  nonfinite = gpu(reshape(Float32[0, Inf], 2, 1))
  @test isequal(logitcrossentropy(nonfinite, target),
                logitcrossentropy(nonfinite, gpu(onehotbatch([1], 1:2))))
end

@testset "GPU: KL one-hot and dim reductions" begin
  p = Float32[0.8 0.2; 0.2 0.8]
  hot = onehotbatch([1, 2], 1:2)
  @test kldivergence(gpu(p), gpu(hot)) ≈ kldivergence(p, hot)
  @test cpu(gradient(x -> kldivergence(x, gpu(hot)), gpu(p))[1]) ≈
        gradient(x -> kldivergence(x, hot), p)[1]
  @test cpu(gradient(x -> kldivergence(x, onehot(1, 1:2)), gpu(p[:, 1:1]))[1]) ≈
        gradient(x -> kldivergence(x, onehot(1, 1:2)), p[:, 1:1])[1]

  q = Float32[0.6 0.4; 0.4 0.6]
  agg(v) = sum(abs2, v)
  @test kldivergence(gpu(p), gpu(q); dims=2, agg) ≈ kldivergence(p, q; dims=2, agg)
end

@testset "GPU: Dice and Tversky" begin
  pred = Float32[0.8 0.2; 0.3 0.7]
  targets = (Bool[1 0; 0 1], BitArray(Bool[1 0; 0 1]), onehotbatch([1, 2], 1:2))
  for target in targets
    target_gpu = gpu(target)
    @test dice_coeff_loss(gpu(pred), target_gpu) ≈ dice_coeff_loss(pred, target)
    @test cpu(gradient(x -> dice_coeff_loss(x, target_gpu), gpu(pred))[1]) ≈
          gradient(x -> dice_coeff_loss(x, target), pred)[1]
  end

  target = Bool[1 0; 0 1]
  for loss in OVERLAP_LOSSES
    @test cpu(loss(gpu(pred), gpu(target); dims = 1, agg = identity)) ≈ loss(pred, target; dims = 1, agg = identity)
  end
end

end #testset
