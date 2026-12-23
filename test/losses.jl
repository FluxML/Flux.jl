
@testset "xlogx & xlogy" begin
  @test iszero(xlogx(0))
  @test isnan(xlogx(NaN))
  @test xlogx(2) ≈ 2.0 * log(2.0)
  @inferred xlogx(2)
  @inferred xlogx(0)

  @test iszero(xlogy(0, 1))
  @test isnan(xlogy(NaN, 1))
  @test isnan(xlogy(1, NaN))
  @test isnan(xlogy(NaN, NaN))
  @test xlogy(2, 3) ≈ 2.0 * log(3.0)
  @inferred xlogy(2, 3)
  @inferred xlogy(0, 1)

  # https://github.com/FluxML/Flux.jl/issues/2762
  @test Zygote.gradient(xlogx, 2.0)[1] ≈ log(2.0) + 1
  x = [0.5, 2.0]
  @test Zygote.gradient(x -> sum(xlogx, x), x)[1] ≈ log.(x) .+ 1
  @test Zygote.gradient(x -> sum(map(xlogx, x)), x)[1] ≈ log.(x) .+ 1
  @test Zygote.gradient(x -> sum(xlogx.(x)), x)[1] ≈ log.(x) .+ 1
  @test Zygote.gradient(xlogy, 2.0, 3.0) == (log(3.0), 2.0 / 3.0)
end

# First, regression-style y's
y = [1, 1, 0, 0]
ŷ = [.9, .1, .1, .9]

@testset "mse" begin
  @test mse(ŷ, y) ≈ (.1^2 + .9^2)/2

  # Test that mse() loss works on complex values:
  @test mse(0 + 0im, 1 + 1im) == 2
end

@testset "mae" begin
  @test Flux.mae(ŷ, y) ≈ 1/2
end

@testset "huber_loss" begin
  @test Flux.huber_loss(ŷ, y) ≈ 0.20500000000000002
  @test Flux.huber_loss(Float32[1, 0], Float32[0, 0]; delta = 0.5f0) ≈ 0.1875f0
  @test Flux.huber_loss(Float32[0.5 1.5; 0.0 2.0], Float32[0.0 0.0; 0.0 0.0]; delta = 0.5f0, agg = sum) ≈ 1.625f0
  @test Flux.huber_loss([1, 2], [0, 0]; delta = 1) ≈ 1.0
  @test Flux.huber_loss(1.0, 0.0; delta = 0.5) ≈ 0.375
  @test isnan(Flux.huber_loss(Float32[], Float32[]; delta = 0.5f0))
  @test Flux.huber_loss(Float32[1], Float32[0]; delta = eps(Float32)) > 0
  @test Zygote.gradient(x -> Flux.huber_loss(x, y; delta = 0.5), ŷ)[1] ≈ [-0.1, -0.5, 0.1, 0.5] ./ 4
  @test ForwardDiff.gradient(x -> Flux.huber_loss(x, y; delta = 0.5), ŷ) ≈ [-0.1, -0.5, 0.1, 0.5] ./ 4
  @test_throws DomainError(-1, "delta must be positive") Flux.huber_loss(ŷ, y; delta = -1)
  @test_throws DomainError(-0.5f0, "delta must be positive") Flux.huber_loss(Float32[1], Float32[0]; delta = -0.5f0)
  @test_throws DomainError(0, "delta must be positive") Flux.huber_loss(ŷ, y; delta = 0)
  @test_throws DomainError(0.0, "delta must be positive") Flux.huber_loss(ŷ, y; delta = 0.0)
  @test_throws DomainError(-0.0, "delta must be positive") Flux.huber_loss(ŷ, y; delta = -0.0)
  @test_throws DomainError Flux.huber_loss(ŷ, y; delta = NaN)
  @test_throws DomainError Flux.huber_loss(ŷ, y; delta = -Inf)
  @test_throws DomainError(0.0f0, "delta must be positive") Flux.huber_loss(Float32[1], Float32[0]; delta = 1e-50)
  @test_throws DomainError Flux.huber_loss(Float32[], Float32[]; delta = -1)
  @test_throws DomainError Flux.huber_loss(1.0, 0.0; delta = 0)
  @test_throws DomainError Flux.huber_loss(ŷ, y; agg = sum, delta = -1)
  @test_throws DomainError Zygote.gradient(x -> Flux.huber_loss(x, y; delta = -1), ŷ)
  @test_throws DomainError Zygote.gradient(x -> Flux.huber_loss(x, y; delta = 0), ŷ)
  @test_throws DomainError ForwardDiff.gradient(x -> Flux.huber_loss(x, y; delta = -1), ŷ)
end

y = [123.0,456.0,789.0]
ŷ = [345.0,332.0,789.0]
@testset "msle" begin
  @test Flux.msle(ŷ, y) ≈ 0.38813985859136585
end

# Now onehot y's
y = onehotbatch([1, 1, 0, 0], 0:1)
y_smoothed = label_smoothing(y, 0.1)
ŷ = [.1 .9; .9 .1; .9 .1; .1 .9]'
v = log(.1 / .9)
logŷ = [v 0.0; 0.0 v; 0.0 v; v 0.0]'
lossvalue = 1.203972804325936
lossvalue_smoothed = 1.2039728043259348
yl = onehotbatch([1], 0:1)
sf = 0.1
yls = [sf (1-sf)]'  # Effective y after label smoothing
ylp = [0.9 0.1]'
logylp = [0.0 v]'

# Construct `sim`ilar and `dis`imilar versions of the dataset so we can test effect of smoothing
# smoothing should decrease loss on disimilar and increase the loss on similar, compared to
# the loss without smoothing
ya = onehotbatch([1, 1, 1, 0, 0], 0:1)
ya_smoothed = label_smoothing(ya, 2sf)
y_same = Float32.(ya)
y_sim = y_same .* (1-2*sf) .+ sf
y_dis = copy(y_sim)
y_dis[1,:], y_dis[2,:] = y_dis[2,:], y_dis[1,:]

@testset "crossentropy" begin
  @test crossentropy([0.1,0.0,0.9], [0.1,0.0,0.9]) ≈ crossentropy([0.1,0.9], [0.1,0.9])
  @test crossentropy(ŷ, y) ≈ lossvalue
  @test crossentropy(ŷ, y_smoothed) ≈ lossvalue_smoothed
  @test crossentropy(ylp, label_smoothing(yl, 2sf)) ≈ -sum(yls.*log.(ylp))
  @test crossentropy(ylp, yl) ≈ -sum(yl.*log.(ylp))
  @test iszero(crossentropy(y_same, ya, eps=0))
  @test iszero(crossentropy(ya, ya, eps=0))
  @test crossentropy(y_sim, ya) < crossentropy(y_sim, ya_smoothed)
  @test crossentropy(y_dis, ya) > crossentropy(y_dis, ya_smoothed)
end

@testset "logitcrossentropy" begin
  @test logitcrossentropy(logŷ, y) ≈ lossvalue
  @test logitcrossentropy(logylp, yl) ≈ -sum(yl.*logsoftmax(logylp))
  @test logitcrossentropy(logylp, label_smoothing(yl, 2sf)) ≈ -sum(yls.*logsoftmax(logylp))
end

# Dense one-hot encoding of the class labels `y` along `dims`, for comparison.
function onehot_along(y, C, dims)
  yhot = zeros(Bool, size(y)[1:dims-1]..., C, size(y)[dims:end]...)
  for I in CartesianIndices(y)
    t = Tuple(I)
    yhot[t[1:dims-1]..., y[I], t[dims:end]...] = true
  end
  return yhot
end

@testset "crossentropy with class labels" begin
  C = 4
  @testset "size $sz, dims = $dims" for (sz, dims) in (((C, 5), 1), ((C, 2, 3), 1), ((3, C, 5), 2), ((3, 5, C), 3))
    ŷ = randn(sz...)
    p = softmax(ŷ; dims)
    y = rand(1:C, sz[setdiff(1:length(sz), dims)])
    yhot = onehot_along(y, C, dims)
    for (loss, x) in ((logitcrossentropy, ŷ), (crossentropy, p))
      @test loss(x, y; dims) ≈ loss(x, yhot; dims)
      l = loss(x, y; dims, agg = identity)
      @test size(l) == size(y)
      @test l ≈ dropdims(loss(x, yhot; dims, agg = identity); dims)
      @test gradient(x -> loss(x, y; dims), x)[1] ≈ gradient(x -> loss(x, yhot; dims), x)[1]
      agg = l -> sum(abs2, l)
      @test gradient(x -> loss(x, y; dims, agg), x)[1] ≈ gradient(x -> loss(x, yhot; dims, agg), x)[1]
    end
  end

  @testset "label types" begin
    ŷ = randn(C, 5)
    y = rand(1:C, 5)
    yhot = onehot_along(y, C, 1)
    @test logitcrossentropy(ŷ, Int32.(y)) ≈ logitcrossentropy(ŷ, yhot)
    @test logitcrossentropy(ŷ, y; agg = sum) ≈ logitcrossentropy(ŷ, yhot; agg = sum)
    # an integer `y` of the size of `ŷ` is still a dense target, not labels
    @test logitcrossentropy(ŷ, Int.(yhot)) ≈ logitcrossentropy(ŷ, yhot)
  end

  @testset "single sample" begin
    ŷ = randn(C)
    @test logitcrossentropy(ŷ, fill(2)) ≈ logitcrossentropy(ŷ, onehot(2, 1:C))
    @test crossentropy(softmax(ŷ), fill(2)) ≈ crossentropy(softmax(ŷ), onehot(2, 1:C))
    for (loss, x) in ((logitcrossentropy, ŷ), (crossentropy, softmax(ŷ)))
      @test gradient(x -> loss(x, fill(2)), x)[1] ≈ gradient(x -> loss(x, onehot(2, 1:C)), x)[1]
      @test gradient(x -> loss(x, fill(2); agg = sum), x)[1] ≈ gradient(x -> loss(x, onehot(2, 1:C); agg = sum), x)[1]
    end
  end

  @testset "OneHotArray" begin
    for sz in ((C, 5), (C, 5, 2))
      ŷ = randn(sz...)
      p = softmax(ŷ)
      y = onehotbatch(rand(1:C, sz[2:end]), 1:C)
      for (loss, x) in ((logitcrossentropy, ŷ), (crossentropy, p))
        @test loss(x, y) ≈ loss(x, Array(y))
        # keeps the size of the dense loss, with a leading singleton dimension
        @test loss(x, y; agg = identity) ≈ loss(x, Array(y); agg = identity)
        @test size(loss(x, y; agg = identity)) == (1, sz[2:end]...)
        if length(sz) == 2
          @test gradient(x -> loss(x, y), x)[1] ≈ gradient(x -> loss(x, Array(y)), x)[1]
        end
      end
    end
    @test_throws DimensionMismatch logitcrossentropy(randn(C + 1, 5), onehotbatch(rand(1:C, 5), 1:C))
  end

  @testset "errors" begin
    ŷ = randn(C, 5)
    y = rand(1:C, 5)
    for loss in (logitcrossentropy, crossentropy)
      @test_throws ArgumentError loss(ŷ, [0; y[2:end]])
      @test_throws ArgumentError loss(ŷ, [y[1:end-1]; C + 1])
      @test_throws DimensionMismatch loss(ŷ, y[1:end-1])
      @test_throws DimensionMismatch loss(ŷ, y; dims = 2)
      @test_throws ArgumentError loss(ŷ, y; dims = 3)
      @test_throws DimensionMismatch loss(ŷ, reshape(y, 1, :))
    end
  end
end

logŷ, y = randn(3), rand(3)
yls = y.*(1-2sf).+sf

@testset "binarycrossentropy" begin
  @test binarycrossentropy.(σ.(logŷ), label_smoothing(y, 2sf; dims=0); eps=0) ≈ -yls.*log.(σ.(logŷ)) - (1 .- yls).*log.(1 .- σ.(logŷ))
  @test binarycrossentropy(σ.(logŷ), y; eps=0) ≈ mean(-y.*log.(σ.(logŷ)) - (1 .- y).*log.(1 .- σ.(logŷ)))
  @test binarycrossentropy(σ.(logŷ), y) ≈ mean(-y.*log.(σ.(logŷ) .+ eps.(σ.(logŷ))) - (1 .- y).*log.(1 .- σ.(logŷ) .+ eps.(σ.(logŷ))))
  @test binarycrossentropy([0.1,0.2,0.9], 1) ≈ -mean(log, [0.1,0.2,0.9])  # constant label
end

@testset "logitbinarycrossentropy" begin
  @test logitbinarycrossentropy.(logŷ, label_smoothing(y, 0.2)) ≈ binarycrossentropy.(σ.(logŷ), label_smoothing(y, 0.2); eps=0)
  @test logitbinarycrossentropy(logŷ, y) ≈ binarycrossentropy(σ.(logŷ), y; eps=0)
end

y = onehotbatch([1], 0:1)
yls = [0.1 0.9]'
@testset "label_smoothing" begin
  @test label_smoothing(y, 0.2) == yls
  @test label_smoothing(y, 0.2; dims=0) == label_smoothing.(y, 0.2; dims=0)
  @test_throws ArgumentError label_smoothing([0., 0., 1., 0.], 1.2)
  @test_throws ArgumentError label_smoothing([0., 0., 1., 0.], 0.)
end

y = [1 2 3]
ŷ = [4.0 5.0 6.0]

@testset "kldivergence" begin
  @test Flux.kldivergence([0.1,0.0,0.9], [0.1,0.0,0.9]) ≈ Flux.kldivergence([0.1,0.9], [0.1,0.9])
  @test Flux.kldivergence(ŷ, y) ≈ -1.7661057888493457
  @test isapprox(Flux.kldivergence(y, y), 0; atol=eps(Float64))

  # Apply nonlinear aggregation once to the per-class KL terms, not separately
  # to entropy and cross-entropy.
  p, q = [0.2 0.7; 0.8 0.3], [0.6 0.4; 0.4 0.6]
  agg(v) = sum(abs2, v)
  expected = agg(sum(xlogx.(q); dims=1) .- sum(xlogy.(q, p .+ eps(Float64)); dims=1))
  @test Flux.kldivergence(p, q; dims=1, agg) ≈ expected
  expected_dims2 = agg(sum(xlogx.(q); dims=2) .- sum(xlogy.(q, p .+ eps(Float64)); dims=2))
  @test Flux.kldivergence(p, q; dims=2, agg) ≈ expected_dims2

  p32, q32 = Float32.(p), Float32.(q)
  expected32 = agg(sum(xlogx.(q32); dims=2) .- sum(xlogy.(q32, p32 .+ eps(Float32)); dims=2))
  @test Flux.kldivergence(p32, q32; dims=2, agg) ≈ expected32
  @test gradient(p -> Flux.kldivergence(p, q32; dims=2, agg), p32)[1] ≈
        gradient(p -> agg(sum(xlogx.(q32); dims=2) .- sum(xlogy.(q32, p .+ eps(Float32)); dims=2)), p32)[1]

  hot = onehotbatch([1, 2], 1:2)
  p_hot = Float32[0.8 0.2; 0.2 0.8]
  @test Flux.kldivergence(p_hot, hot) ≈ Flux.crossentropy(p_hot, hot)

  # A Bool or integer target should not promote the loss to Float64, see #2859
  @test Flux.kldivergence(p_hot, hot) isa Float32
  @test Flux.kldivergence(p_hot, Bool.(hot)) isa Float32
  @test Flux.kldivergence(p_hot, Int.(hot)) isa Float32
  @test Flux.kldivergence(Float16.(p_hot), hot) isa Float32  # like crossentropy, via _upcast
  @test Flux.kldivergence(Float64.(p_hot), hot) isa Float64
  @test Flux.kldivergence(p_hot, Bool.(hot)) ≈ Flux.kldivergence(p_hot, Float32.(hot))
  @test Flux.kldivergence(p_hot, hot; agg = identity) isa Matrix{Float32}
  @test gradient(p -> Flux.kldivergence(p, hot), p_hot)[1] ≈
        gradient(p -> Flux.kldivergence(p, Float32.(hot)), p_hot)[1]

  @testset "OneHotArray target is the cross-entropy" begin
    # the entropy of a one-hot target is zero, so this takes the label path of crossentropy
    for T in (Float32, Float64), sz in ((4, 6), (4, 2, 3))
      ŷ = softmax(randn(T, sz...); dims = 1)
      hot = onehotbatch(rand(1:4, sz[2:end]...), 1:4)
      dense = T.(collect(hot))  # the same target as an array of floats, with the general method
      for agg in (mean, sum, identity, v -> sum(abs2, v))
        @test Flux.kldivergence(ŷ, hot; agg) ≈ Flux.kldivergence(ŷ, dense; agg)
        @test Flux.kldivergence(ŷ, hot; agg) ≈ Flux.crossentropy(ŷ, hot; agg)
      end
      @test Flux.kldivergence(ŷ, hot; agg = identity) isa Array{T}
      @test size(Flux.kldivergence(ŷ, hot; agg = identity)) == (1, sz[2:end]...)
      @test Flux.kldivergence(ŷ, hot; eps = 1e-3) ≈ Flux.kldivergence(ŷ, dense; eps = 1e-3)
      @test gradient(p -> Flux.kldivergence(p, hot), ŷ)[1] ≈
            gradient(p -> Flux.kldivergence(p, dense), ŷ)[1]
      @test gradient(p -> Flux.kldivergence(p, hot; agg = v -> sum(abs2, v)), ŷ)[1] ≈
            gradient(p -> Flux.crossentropy(p, hot; agg = v -> sum(abs2, v)), ŷ)[1]
    end
    # other dims still use the general method
    ŷ = softmax(randn(4, 5); dims = 2)
    hot = onehotbatch(rand(1:4, 5), 1:4)
    @test Flux.kldivergence(ŷ, hot; dims = 2) ≈ Flux.kldivergence(ŷ, Float64.(collect(hot)); dims = 2)
  end
end

y = [1 2 3 4]
ŷ = [5.0 6.0 7.0 8.0]

@testset "hinge_loss" begin
  @test Flux.hinge_loss(ŷ, y) ≈ 0
  @test Flux.hinge_loss(y, 0.5 .* y) ≈ 0.125
end

@testset "squared_hinge_loss" begin
  @test Flux.squared_hinge_loss(ŷ, y) ≈ 0
  @test Flux.squared_hinge_loss(y, 0.5 .* y) ≈ 0.0625
end

y = [0.1 0.2 0.3]
ŷ = [0.4 0.5 0.6]

@testset "poisson_loss" begin
  @test Flux.poisson_loss(ŷ, y) ≈ 0.6278353988097339
  @test Flux.poisson_loss(y, y) ≈ 0.5044459776946685
end

y = [1.0 0.5 0.3 2.4]
ŷ = [0 1.4 0.5 1.2]

@testset "dice_coeff_loss" begin
  @test Flux.dice_coeff_loss(ŷ, y) ≈ 0.2799999999999999
  @test Flux.dice_coeff_loss(y, y) ≈ 0.0
  @test Flux.dice_coeff_loss(reshape(ŷ, 2, 2), reshape(y, 2, 2)) ≈ 0.2799999999999999
  @test Flux.dice_coeff_loss(0.5, 1.0) ≈ 1 - (2 * 0.5 + 1) / (1 + 0.5^2 + 1)
  @test Flux.dice_coeff_loss(fill(0.5), fill(1.0)) ≈ Flux.dice_coeff_loss(0.5, 1.0)
  for labels in (Bool[1 0; 0 1], BitArray(Bool[1 0; 0 1]))
    pred = Float32[0.8 0.2; 0.3 0.7]
    old_loss(a) = 1 - (2sum(labels .* a) + 1) / (sum(labels .^ 2) + sum(a .^ 2) + 1)
    @test Flux.dice_coeff_loss(pred, labels) ≈ old_loss(pred)
    @test gradient(a -> Flux.dice_coeff_loss(a, labels), pred)[1] ≈ gradient(old_loss, pred)[1]
  end
  hot_labels = onehotbatch([1, 2], 1:2)
  hot_pred = Float32[0.8 0.2; 0.3 0.7]
  @test Flux.dice_coeff_loss(hot_pred, hot_labels) ≈
        1 - (2sum(hot_labels .* hot_pred) + 1) / (sum(hot_labels .^ 2) + sum(hot_pred .^ 2) + 1)
  @test gradient(a -> Flux.dice_coeff_loss(a, hot_labels), hot_pred)[1] ≈
        gradient(a -> 1 - (2sum(hot_labels .* a) + 1) / (sum(hot_labels .^ 2) + sum(a .^ 2) + 1), hot_pred)[1]
  @test Flux.dice_coeff_loss(reshape([0.5], 1, 1), 1.0) ≈ Flux.dice_coeff_loss(reshape([0.5], 1, 1), ones(1, 1))
  @test Flux.dice_coeff_loss(0.5, ones(2, 2)) ≈ Flux.dice_coeff_loss(fill(0.5, 2, 2), ones(2, 2))
end

@testset "tversky_loss" begin
  @test Flux.tversky_loss(ŷ, y) ≈ -0.06772009029345383
  @test Flux.tversky_loss(ŷ, y, beta=0.8) ≈ -0.09490740740740744
  @test Flux.tversky_loss(y, y) ≈ -0.5576923076923075
  @test Flux.tversky_loss(0.5, 1.0) ≈ 1 - (0.5 + 1) / (0.5 + 0.3 * 0.5 + 1)
  @test Flux.tversky_loss(fill(0.5), fill(1.0)) ≈ Flux.tversky_loss(0.5, 1.0)
  reference(a, b; beta=0.7) = 1 - (sum(b .* a) + 1) /
      (sum(b .* a + beta * (1 .- b) .* a + (1 - beta) * b .* (1 .- a)) + 1)
  @test gradient(a -> Flux.tversky_loss(a, y), ŷ)[1] ≈ gradient(a -> reference(a, y), ŷ)[1]
  @test Flux.tversky_loss(reshape([0.5], 1, 1), 1.0) ≈ Flux.tversky_loss(reshape([0.5], 1, 1), ones(1, 1))
  @test Flux.tversky_loss(0.5, ones(2, 2)) ≈ Flux.tversky_loss(fill(0.5, 2, 2), ones(2, 2))
  # the old Greek keyword `β` is not accepted, rather than silently ignored
  @test_throws MethodError Flux.tversky_loss(ŷ, y; β=0.8)
end

@testset "no spurious promotions" begin
  for T in (Float32, Float64)
    y = rand(T, 2)
    ŷ = rand(T, 2)
    for f in ALL_LOSSES
      fwd, back = Flux.pullback(f, ŷ, y)
      @test fwd isa T
      @test eltype(back(one(T))[1]) == T
    end
  end
end

@testset "Float16 and BFloat16 inputs are computed in Float32" begin
  ŷ32 = 0.1f0 .+ 0.8f0 .* rand(Float32, 3, 4)
  y32 = 0.1f0 .+ 0.8f0 .* rand(Float32, 3, 4)
  @testset "$T, $f" for (T, lowprec) in ((Float16, f16), (BFloat16, bf16)), f in ALL_LOSSES
    ŷ, y = lowprec(ŷ32), lowprec(y32)
    l, (dŷ, dy) = withgradient(f, ŷ, y)
    l32, (dŷ32, dy32) = withgradient(f, Float32.(ŷ), Float32.(y))
    @test l isa Float32
    @test l ≈ l32
    @test eltype(dŷ) == eltype(dy) == T
    @test dŷ ≈ lowprec(dŷ32)
    @test dy ≈ lowprec(dy32)
  end

  @testset "sums don't stall" begin
    x = randn(Float32, 100, 4096)
    labels = rand(1:100, 4096)
    for lowprec in (f16, bf16)
      x16 = lowprec(x)
      @test logitcrossentropy(x16, labels) ≈ logitcrossentropy(Float32.(x16), labels)
      @test logitcrossentropy(x16, onehotbatch(labels, 1:100)) ≈ logitcrossentropy(Float32.(x16), labels)
      @test crossentropy(softmax(x16), labels) ≈ crossentropy(Float32.(softmax(x16)), labels)
      g = gradient(x -> logitcrossentropy(x, labels), x16)[1]
      @test g isa Matrix{eltype(x16)}
      @test g ≈ lowprec(gradient(x -> logitcrossentropy(x, labels), Float32.(x16))[1])
    end
    @test mse(fill(Float16(300), 10), zeros(Float16, 10)) == 90000
  end

  @testset "$T model keeps $T gradients" for (T, lowprec) in ((Float16, f16), (BFloat16, bf16))
    m = lowprec(Dense(3 => 4))
    x = lowprec(rand(Float32, 3, 5))
    g = gradient(m -> logitcrossentropy(m(x), rand(1:4, 5)), m)[1]
    @test eltype(g.weight) == eltype(g.bias) == T
  end
end

@testset "binary_focal_loss" begin
    y = [0  1  0
         1  0  1]
    ŷ = [0.268941  0.5  0.268941
         0.731059  0.5  0.731059]

    y1 = [1 0
          0 1]
    ŷ1 = [0.6 0.3
          0.4 0.7]
    @test Flux.binary_focal_loss(ŷ, y) ≈ 0.0728675615927385
    @test Flux.binary_focal_loss(ŷ1, y1) ≈ 0.05691642237852222
    @test Flux.binary_focal_loss(ŷ, y; gamma=0.0) ≈ Flux.binarycrossentropy(ŷ, y)

    # predictions of exactly 0 or 1, e.g. from a saturated sigmoid (#2818)
    ŷ2 = sigmoid.(Float32[20, -20, -3])
    y2 = [0, 1, 1]
    @test ŷ2[1] == 1 && ŷ2[2] < eps(Float32)
    @test isfinite(Flux.binary_focal_loss(ŷ2, y2))
    @test Flux.binary_focal_loss(ŷ2, y2; gamma=0) ≈ Flux.binarycrossentropy(ŷ2, y2)
    @test Flux.binary_focal_loss([1.0, 0.0], [0, 1]; gamma=0) ≈ Flux.binarycrossentropy([1.0, 0.0], [0, 1])
    @test all(isfinite, gradient(ŷ -> Flux.binary_focal_loss(ŷ, y2), ŷ2)[1])
    # A non-integer gamma is well-defined for a saturated, correct prediction when gamma > 1.
    ŷsat = Float32[1, 0]
    ysat = Float32[1, 0]
    loss_sat = Flux.binary_focal_loss(ŷsat, ysat; gamma=1.5)
    grad_sat = gradient(ŷ -> Flux.binary_focal_loss(ŷ, ysat; gamma=1.5), ŷsat)[1]
    @test isfinite(loss_sat) && isapprox(loss_sat, 0; atol=eps(Float32))
    @test all(isfinite, grad_sat) && all(iszero, grad_sat)

end

@testset "focal_loss" begin
    y = [1  0  0  0  1
         0  1  0  1  0
         0  0  1  0  0]
    ŷ = softmax(reshape(-7:7, 3, 5) .* 1f0)
    y1 = [1 0
          0 0
          0 1]
    ŷ1 = [0.4 0.2
          0.5 0.5
          0.1 0.3]
    @test Flux.focal_loss(ŷ, y) ≈ 1.1277571935622628
    @test Flux.focal_loss(ŷ1, y1) ≈ 0.45990566879720157
    @test Flux.focal_loss(ŷ, y; gamma=0) ≈ Flux.crossentropy(ŷ, y)
    # predictions equal to 1 should not produce DomainError, negative loss, or NaN
    ŷ_sat = Float32[1 0; 0 1]
    y_sat = [1 0; 0 1]
    @test iszero(Flux.focal_loss(ŷ_sat, y_sat))
    @test Flux.focal_loss(ŷ_sat, y_sat; gamma=1.5) isa Float32
    @test iszero(Flux.focal_loss(ŷ_sat, y_sat; gamma=1.5))
    @test iszero(Flux.focal_loss(ŷ_sat, y_sat; gamma=0.5))
    @test iszero(Flux.focal_loss(softmax(Float32[100, -100]), [1, 0]; gamma=1.5))
    @test iszero(Flux.focal_loss(ŷ_sat, y_sat; eps=0))
    @test iszero(Flux.focal_loss([1f0, 0f0], [1, 0]; eps=0))
    @test Flux.focal_loss(f16(ŷ_sat), f16(y_sat); gamma=1.5) isa Float32
    @test iszero(Flux.focal_loss(f16(ŷ_sat), f16(y_sat); gamma=1.5))
    @test Flux.focal_loss(bf16(ŷ_sat), bf16(y_sat); gamma=1.5) isa Float32
    @test iszero(Flux.focal_loss(bf16(ŷ_sat), bf16(y_sat); gamma=1.5))
    for t in (Bool[1 0; 0 1], BitArray(Bool[1 0; 0 1]), onehotbatch([1, 2], 1:2))
        @test iszero(Flux.focal_loss(ŷ_sat, t; gamma=1.5))
        @test iszero(Flux.gradient(p -> Flux.focal_loss(p, t; gamma=1.5), ŷ_sat)[1])
    end
    ŷ_mix = Float32[1 0.2; 0 0.8]
    y_mix = [0 0; 1 1]
    @test Flux.focal_loss(ŷ_mix, y_mix; gamma=1.5) ≈
          (-log(eps(Float32)) - 0.2f0^1.5f0 * log(0.8f0 + eps(Float32))) / 2
    @test Flux.focal_loss(ŷ_mix, y_mix; gamma=1.5, agg=sum) ≈
          2 * Flux.focal_loss(ŷ_mix, y_mix; gamma=1.5)
    @test Flux.focal_loss(permutedims(ŷ_mix), permutedims(y_mix); dims=2, gamma=1.5) ≈
          Flux.focal_loss(ŷ_mix, y_mix; dims=1, gamma=1.5)
    @test Flux.focal_loss(ŷ_sat, y_sat; gamma=0) ==
          Flux.crossentropy(ŷ_sat, y_sat)
    @test Flux.focal_loss(ŷ_sat, y_sat; gamma=0.0) ==
          Flux.crossentropy(ŷ_sat, y_sat)
    for backend in (AutoZygote(), AutoMooncake())
        @test iszero(
            Flux.gradient(p -> Flux.focal_loss(p, y_sat; gamma=1.5), backend, ŷ_sat)[1],
        )
        g_mix = Flux.gradient(p -> Flux.focal_loss(p, y_mix; gamma=1.5), backend, ŷ_mix)[1]
        @test all(isfinite, g_mix)
        @test g_mix ≈ ForwardDiff.gradient(p -> Flux.focal_loss(p, y_mix; gamma=1.5), ŷ_mix)
        @test Flux.gradient(p -> Flux.focal_loss(p, y_sat; gamma=0.0), backend, ŷ_sat)[1] ≈
              Flux.gradient(p -> Flux.crossentropy(p, y_sat), ŷ_sat)[1]
    end
    for (T, conv) in ((Float16, f16), (BFloat16, bf16))
        g_lp = Flux.gradient(p -> Flux.focal_loss(p, conv(y_sat); gamma=1.5), conv(ŷ_sat))[1]
        @test eltype(g_lp) == T
        @test iszero(g_lp)
    end
    # the old Greek keywords `γ`, `ϵ` are not accepted, rather than silently ignored
    @test_throws MethodError Flux.focal_loss(ŷ, y; γ=0)
    @test_throws MethodError Flux.focal_loss(ŷ, y; ϵ=0.1)
end
  
@testset "siamese_contrastive_loss" begin
  y = [1 0
       0 0
       0 1]
  ŷ = [0.4 0.2
       0.5 0.5
       0.1 0.3]
  y1 = [1 0 0 0 1
        0 1 0 1 0
        0 0 1 0 0]
  ŷ1 = softmax(reshape(-7:7, 3, 5) .* 1.0f0)
  y2 = [1
        0
        0
        1
        1]
  ŷ2 = [0.6
        0.4
        0.1
        0.2
        0.7]
  @test Flux.siamese_contrastive_loss(ŷ, y) ≈ 0.2333333333333333
  @test Flux.siamese_contrastive_loss(ŷ, y, margin = 0.5f0) ≈ 0.10000000000000002
  @test Flux.siamese_contrastive_loss(ŷ, y, margin = 1.5f0) ≈ 0.5333333333333333
  @test Flux.siamese_contrastive_loss(ŷ1, y1) ≈ 0.32554644f0
  @test Flux.siamese_contrastive_loss(ŷ1, y1, margin = 0.5f0) ≈ 0.16271012f0
  @test Flux.siamese_contrastive_loss(ŷ1, y1, margin = 1.5f0) ≈ 0.6532292f0
  @test Flux.siamese_contrastive_loss(ŷ, y, margin = 1) ≈ Flux.siamese_contrastive_loss(ŷ, y)
  @test Flux.siamese_contrastive_loss(y, y) ≈ 0.0
  @test Flux.siamese_contrastive_loss(y1, y1) ≈ 0.0
  @test Flux.siamese_contrastive_loss(ŷ, y, margin = 0) ≈ 0.09166666666666667
  @test Flux.siamese_contrastive_loss(ŷ1, y1, margin = 0) ≈ 0.13161165f0
  @test Flux.siamese_contrastive_loss(ŷ2, y2) ≈ 0.21200000000000005
  @test Flux.siamese_contrastive_loss(ŷ2, ŷ2) ≈ 0.18800000000000003
  @test_throws DomainError(-0.5, "Margin must be non-negative") Flux.siamese_contrastive_loss(ŷ1, y1, margin = -0.5)
  @test_throws DomainError(-1, "Margin must be non-negative") Flux.siamese_contrastive_loss(ŷ, y, margin = -1)
end
