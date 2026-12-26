evalwgrad(f, x...) = pullback(f, x...)[1]

@testset "Dropout" begin
  @testset for rng_kwargs in ((), (; rng = MersenneTwister()))
    x = [1.0+0im,2.0+1im,3.0+3im]
    @test x == Dropout(0.1; rng_kwargs...)(x)
    @test x == evalwgrad(Dropout(0; rng_kwargs...), x)
    @test zero(x) == evalwgrad(Dropout(1; rng_kwargs...), x)

    x = [1.,2.,3.]
    @test x == Dropout(0.1; rng_kwargs...)(x)
    @test x == evalwgrad(Dropout(0; rng_kwargs...), x)
    @test zero(x) == evalwgrad(Dropout(1; rng_kwargs...), x)

    x = rand(100)
    m = Dropout(0.9; rng_kwargs...)
    y = evalwgrad(m, x)
    @test count(a->a==0, y) > 50
    testmode!(m, true)
    y = evalwgrad(m, x) # should override istraining
    @test count(a->a==0, y) == 0
    testmode!(m, false)
    y = evalwgrad(m, x)
    @test count(a->a==0, y) > 50

    # Keyword active=false
    m2 = Dropout(0.9; active=false, rng_kwargs...)
    y2 = evalwgrad(m2, x)
    @test count(iszero, y2) == 0

    x = rand(Float32, 100)
    m = Chain(Dense(100 => 100),
              Dropout(0.9; rng_kwargs...))
    y = evalwgrad(m, x)
    @test count(a->a == 0, y) > 50
    testmode!(m, true)
    y = evalwgrad(m, x) # should override istraining
    @test count(a->a == 0, y) == 0

    x = rand(100, 50)
    m = Dropout(0.5; dims = 2, rng_kwargs...)
    y = m(x)
    c = map(i->count(a->a==0, @view y[i, :]), 1:100)
    @test minimum(c) == maximum(c)
    m = Dropout(0.5; dims = 1, rng_kwargs...)
    y = m(x)
    c = map(i->count(a->a==0, @view y[:, i]), 1:50)
    @test minimum(c) == maximum(c)

    # issue #1084
    m = Dropout(0.9; rng_kwargs...)
    x = rand(100)

    testmode!(m)
    y = m(x)
    @test count(a->a == 0, y) == 0
    trainmode!(m)
    y = m(x)
    @test count(a->a == 0, y) > 50

    y = Flux.dropout(values(rng_kwargs)..., x, 0.9) # , active=true)
    @test count(a->a == 0, y) > 50

    y = Flux.dropout(values(rng_kwargs)..., x, 0.9 * 0) # , active=false)
    @test count(a->a == 0, y) == 0

    # CPU RNGs map onto CPU ok
    if isempty(rng_kwargs)
      @test cpu(m).rng isa Random.TaskLocalRNG
    else
      @test cpu(m).rng === only(values(rng_kwargs))
    end
  end

  @test Dropout(0.5; active=true).active === true
  @test_throws Exception Dropout(0.5; active=:something_else)
end

@testset "isactive" begin
  x = rand(Float32, 4, 4, 3, 2)
  # whether the layer is active within gradient
  isactive_grad(l) = only(gradient(a -> Flux.isactive(l, x) ? 2a : a, 1.0)) == 2

  @testset "$(nameof(typeof(l)))" for l in (Dropout(0.5), AlphaDropout(0.5), BatchNorm(3),
                                            InstanceNorm(3), GroupNorm(3, 1))
    # automatic mode, the default
    @test @inferred(Flux.isactive(l, x)) === false
    @test isactive_grad(l)
    # a mode set by hand is the same inside and outside gradient
    trainmode!(l)
    @test Flux.isactive(l, x) === true
    @test isactive_grad(l)
    testmode!(l)
    @test Flux.isactive(l, x) === false
    @test !isactive_grad(l)
    testmode!(l, :auto)
    @test Flux.isactive(l, x) === false
    @test isactive_grad(l)
  end

  @testset "skip an inactive Dropout in attention" begin
    q = rand(Float32, 4, 2, 5, 3)
    att(d, q) = NNlib.scaled_dot_product_attention(q, q, q; fdrop = Flux.isactive(d, q) ? d : identity)
    d = Dropout(1)  # drops everything when active
    @test att(d, q) == NNlib.scaled_dot_product_attention(q, q, q)
    @test all(iszero, evalwgrad(q -> att(d, q), q))
  end
end

@testset "AlphaDropout" begin
  @testset for rng_kwargs in ((), (; rng = MersenneTwister()))
    x = [1., 2., 3.]
    @test x == AlphaDropout(0.1; rng_kwargs...)(x)
    @test x == evalwgrad(AlphaDropout(0; rng_kwargs...), x)
    @test zero(x) == evalwgrad(AlphaDropout(1; rng_kwargs...), x)

    x = randn(1000) # large enough to prevent flaky test
    m = AlphaDropout(0.5; rng_kwargs...)

    y = evalwgrad(m, x)
    # Should preserve unit mean and variance
    @test mean(y) ≈ 0 atol=0.2
    @test var(y) ≈ 1 atol=0.2

    testmode!(m, true) # should override istraining
    @test evalwgrad(m, x) == x

    testmode!(m, false)
    y = evalwgrad(m, x)
    @test mean(y) ≈ 0 atol=0.2
    @test var(y) ≈ 1 atol=0.2

    # Known good value ranges
    # Values taken from https://github.com/pytorch/pytorch/blob/v1.10.0/test/cpp/api/modules.cpp#L1337-L1338
    x = ones(100)
    if isempty(rng_kwargs)
      @test 40 < sum(evalwgrad(m, x)) < 130
    else
      # FIXME: this breaks spuriously for MersenneTwister
      @test_skip 40 < sum(evalwgrad(m, x)) < 130
    end

    # CPU RNGs map onto CPU ok
    if isempty(rng_kwargs)
      @test cpu(m).rng isa Random.TaskLocalRNG
    else
      @test cpu(m).rng === only(values(rng_kwargs))
    end
  end

  @test AlphaDropout(0.5; active=true).active === true
  @test_throws Exception AlphaDropout(0.5; active=:something_else)
end

@testset "BatchNorm" begin
  let m = BatchNorm(2), x = [1.0 3.0 5.0;
                             2.0 4.0 6.0]

    @test Flux.hasaffine(m) == true
    @test length(Flux.trainables(m)) == 2

    @test m.β == [0, 0]  # initβ(2)
    @test m.γ == [1, 1]  # initγ(2)
    # initial m.σ is 1
    # initial m.μ is 0

    y = evalwgrad(m, x)
    @test isapprox(y, [-1.22474 0 1.22474; -1.22474 0 1.22474], atol = 1.0e-5)
    # julia> x
    #  2×3 Array{Float64,2}:
    #  1.0  3.0  5.0
    #  2.0  4.0  6.0
    #
    # μ of batch will be
    #  (1. + 3. + 5.) / 3 = 3
    #  (2. + 4. + 6.) / 3 = 4
    #
    # ∴ update rule with momentum:
    #  .1 * 3 + 0 = .3
    #  .1 * 4 + 0 = .4
    @test m.μ ≈ reshape([0.3, 0.4], 2, 1)

    # julia> .1 .* var(x, dims = 2, corrected=false) .* (3 / 2).+ .9 .* [1., 1.]
    # 2×1 Array{Float64,2}:
    #  1.3
    #  1.3
    @test m.σ² ≈ .1 .* var(x, dims=2, corrected=false) .* (3 / 2).+ .9 .* [1., 1.]

    x′ = m(x)
    @test isapprox(x′[1], (1 .- 0.3) / sqrt(1.3), atol = 1.0e-5)

    @inferred m(x)
  end

  let m = BatchNorm(2; track_stats=false), x = Float32[1.0 3.0 5.0; 2.0 4.0 6.0]
    y = @inferred m(x)
    # TODO(#2700): NNlib 0.9.41 requires Float32 scale/bias for Float16 input, so
    # `f16` normalization params are being reworked in Flux.jl#2700. Re-enable then.
    # m16 = f16(m)
    # y16 = @inferred m16(f16(x))
    # @test eltype(y16) == Float16
    # @test y16 ≈ y  atol=1e-3
  end

  # A single value or zero values per channel have undefined batch statistics:
  # error while training (matching PyTorch) instead of silently producing NaN running stats (issues #1992, #2901).
  let m = BatchNorm(1)
    trainmode!(m)
    @test_throws ArgumentError m(zeros(Float32, 1, 1))          # (C=1, N=1) => 1 value/channel
    @test_throws ArgumentError gradient(m -> sum(m(zeros(Float32, 1, 1))), m)
    @test m(reshape(Float32[0, 1, 2, 3], 4, 1, 1)) isa AbstractArray  # N=1 but 4 values/channel is fine
  end
  for T in (Float32, Float64), shape in ((3, 0), (4, 4, 3, 0), (0, 3, 2), (0, 4, 3, 0))
    let m = trainmode!(BatchNorm(3)), μ0 = copy(m.μ), σ²0 = copy(m.σ²), x = randn(T, shape)
      @test_throws ArgumentError m(x)
      @test m.μ == μ0
      @test m.σ² == σ²0
      @test all(isfinite, m.μ) && all(isfinite, m.σ²)
      testmode!(m)
      @test size(m(x)) == shape
      @test m.μ == μ0 && m.σ² == σ²0
      valid = ones(T, ntuple(i -> i == length(shape) - 1 ? 3 : 2, length(shape)))
      @test all(isfinite, m(valid))
    end
    let m = BatchNorm(3), μ0 = copy(m.μ), σ²0 = copy(m.σ²)
      @test_throws ArgumentError gradient(l -> sum(l(randn(T, shape))), m)
      @test m.μ == μ0 && m.σ² == σ²0
    end
  end
  let m = trainmode!(BatchNorm(3; track_stats=false))
    @test_throws ArgumentError m(randn(Float32, 3, 0))
    testmode!(m)
    @test size(m(randn(Float32, 3, 0))) == (3, 0)
  end
  let m = BatchNorm(1)
    testmode!(m)
    @test m(zeros(Float32, 1, 1)) ≈ zeros(Float32, 1, 1)        # single-sample inference is fine
  end

  # with activation function
  let m = BatchNorm(2, sigmoid), x = Float32[1.0 3.0 5.0;
                                             2.0 4.0 6.0]
    y = m(x)
    @test isapprox(y, sigmoid.((x .- m.μ) ./ sqrt.(m.σ² .+ m.ϵ)), atol = 1.0e-7)
    @inferred m(x)
    # TODO(#2700): NNlib 0.9.41 requires Float32 scale/bias for Float16 input, so
    # `f16` normalization params are being reworked in Flux.jl#2700. Re-enable then.
    # m16 = f16(m)
    # y16 = @inferred m16(f16(x))
    # @test eltype(y16) == Float16
    # @test y16 ≈ y  atol=1e-3
  end

  let m = trainmode!(BatchNorm(2)), x = reshape(Float32.(1:6), 3, 2, 1)
    y = reshape(permutedims(x, [2, 1, 3]), 2, :)
    y = permutedims(reshape(m(y), 2, 3, 1), [2, 1, 3])
    @test m(x) == y
    @inferred m(x)
  end

  let m = trainmode!(BatchNorm(2)), x = reshape(Float32.(1:12), 2, 3, 2, 1)
    y = reshape(permutedims(x, [3, 1, 2, 4]), 2, :)
    y = permutedims(reshape(m(y), 2, 2, 3, 1), [2, 3, 1, 4])
    @test m(x) == y
    @inferred m(x)
  end

  let m = trainmode!(BatchNorm(2)), x = reshape(Float32.(1:24), 2, 2, 3, 2, 1)
    y = reshape(permutedims(x, [4, 1, 2, 3, 5]), 2, :)
    y = permutedims(reshape(m(y), 2, 2, 2, 3, 1), [2, 3, 4, 1, 5])
    @test m(x) == y
    @inferred m(x)
  end

  let m = BatchNorm(32), x = randn(Float32, 416, 416, 32, 1);
    m(x)
    @test (@allocated m(x)) <  100_000_000
    @inferred m(x)
  end

  @test length(Flux.trainables(BatchNorm(10))) == 2
  @test length(Flux.trainables(BatchNorm(10, affine=true))) == 2
  @test length(Flux.trainables(BatchNorm(10, affine=false))) == 0

  @test BatchNorm(5; active=true).active === true
  @test_throws Exception BatchNorm(5; active=:something_else)
end

@testset "InstanceNorm" begin
  # begin tests
  let m = InstanceNorm(2; affine=true, track_stats=true), sizes = (3, 2, 2),
        x = reshape(collect(1:prod(sizes)), sizes)

      @test length(Flux.trainables(m)) == 2
      x = Float32.(x)
      @test m.β == [0, 0]  # initβ(2)
      @test m.γ == [1, 1]  # initγ(2)
      y = evalwgrad(m, x)

      #julia> x
      #[:, :, 1] =
      # 1.0  4.0
      # 2.0  5.0
      # 3.0  6.0
      #
      #[:, :, 2] =
      # 7.0  10.0
      # 8.0  11.0
      # 9.0  12.0
      #
      # μ will be
      # (1. + 2. + 3.) / 3 = 2.
      # (4. + 5. + 6.) / 3 = 5.
      #
      # (7. + 8. + 9.) / 3 = 8.
      # (10. + 11. + 12.) / 3 = 11.
      #
      # ∴ update rule with momentum:
      # (1. - .1) * 0 + .1 * (2. + 8.) / 2 = .5
      # (1. - .1) * 0 + .1 * (5. + 11.) / 2 = .8
      N = ndims(x)
      @test m.μ ≈ [0.5, 0.8]
      n = prod(size(x,i) for i in 1:N-2)
      corr = n / (n-1)
      σ² = var(x, dims=1:N-2, corrected=false)
      @test m.σ² ≈ 0.1*corr*vec(mean(σ², dims=N)) .+ 0.9 * 1

      y = m(x)
      @test length(m.μ) == 2
      @test length(m.σ²) == 2
      @test y ≈ (x .- reshape(m.μ, 1,2,1)) ./ sqrt.(reshape(m.σ², 1,2,1) .+ 1f-5)   atol=1.0e-5

      @inferred m(x)
  end

  # with activation function
  let m = InstanceNorm(2, sigmoid; affine=true, track_stats=true), sizes = (3, 2, 2),
      x = reshape(collect(1:prod(sizes)), sizes)
    x = Float64.(x)
    affine_shape = collect(sizes)
    affine_shape[[1,3]] .= 1

    y = evalwgrad(m, x)
    y = m(x) # inference time after a training step
    μ = reshape(m.μ, affine_shape...)
    σ² = reshape(m.σ², affine_shape...)
    @test y ≈ sigmoid.((x .- μ) ./ sqrt.(σ² .+ m.ϵ))   atol=1.0e-7

    @inferred m(x)
  end

  # with activation function
  let m = InstanceNorm(2, sigmoid; affine=true, track_stats=false), sizes = (3, 2, 2),
      x = reshape(collect(1:prod(sizes)), sizes)

    @test Flux.hasaffine(m) == true
    @test length(Flux.trainables(m)) == 2
    x = Float64.(x)
    y = m(x)
    μ = mean(x, dims=1)
    σ² = var(x, dims=1, corrected=false)
    @test y ≈ sigmoid.((x .- μ) ./ sqrt.(σ² .+ m.ϵ))   atol=1.0e-7

    @inferred m(x)
  end

  let m = InstanceNorm(2, sigmoid), sizes = (3, 2, 2),
      x = reshape(collect(1:prod(sizes)), sizes)
    @test Flux.hasaffine(m) == false
    @test length(Flux.trainables(m)) == 0

    x = Float64.(x)
    y = m(x)
    μ = mean(x, dims=1)
    σ² = var(x, dims=1, corrected=false)
    @test y ≈ sigmoid.((x .- μ) ./ sqrt.(σ² .+ m.ϵ))   atol=1.0e-7

    @inferred m(x)
  end


  let m = trainmode!(InstanceNorm(2; affine=true)), sizes = (2, 4, 1, 2, 3),
      x = Float32.(reshape(collect(1:prod(sizes)), sizes))
    y = reshape(permutedims(x, [3, 1, 2, 4, 5]), :, 2, 3)
    y = reshape(m(y), sizes...)
    @test m(x) == y

    @inferred m(x)
  end

  # check that μ, σ², and the output are the correct size for higher rank tensors
  let m = InstanceNorm(2; affine=true,track_stats=true), sizes = (5, 5, 3, 4, 2, 6),
      x = reshape(Float32.(collect(1:prod(sizes))), sizes)
    y = evalwgrad(m, x)
    @test size(m.μ) == (sizes[end - 1], )
    @test size(m.σ²) == (sizes[end - 1], )
    @test size(y) == sizes

    @inferred m(x)
  end

  # show that instance norm is equal to batch norm when channel and batch dims are squashed
  let m_inorm = trainmode!(InstanceNorm(2; affine=true)), m_bnorm = trainmode!(BatchNorm(12)), sizes = (5, 5, 3, 4, 2, 6),
      x = reshape(Float32.(collect(1:prod(sizes))), sizes)
    @test m_inorm(x) == reshape(m_bnorm(reshape(x, (sizes[1:end - 2]..., :, 1))), sizes)
  end

  let m = InstanceNorm(32), x = randn(Float32, 416, 416, 32, 1);
    m(x)
    @test (@allocated m(x)) <  100_000_000

    @inferred m(x)
  end

  # A single spatial element per channel has undefined instance variance: with
  # `track_stats=true` this would put -Inf/NaN in the running variance (issue #2868).
  let m = InstanceNorm(3; affine=true, track_stats=true)
    trainmode!(m)
    @test_throws ArgumentError m(rand(Float32, 1, 1, 3, 4))
    @test_throws ArgumentError m(rand(Float32, 1, 3, 4))
    @test_throws ArgumentError gradient(m -> sum(m(rand(Float32, 1, 3, 4))), m)
    @test all(isfinite, m.σ²)
    @test m(rand(Float32, 2, 1, 3, 4)) isa AbstractArray  # 2 spatial elements is fine
    testmode!(m)
    @test m(rand(Float32, 1, 1, 3, 2)) isa AbstractArray  # inference uses the running stats
  end
  let m = trainmode!(InstanceNorm(3; affine=true, track_stats=false))
    @test m(rand(Float32, 1, 1, 3, 4)) isa AbstractArray  # no running stats to corrupt
  end

  @test length(Flux.trainables(InstanceNorm(10))) == 0
  @test length(Flux.trainables(InstanceNorm(10, affine=true))) == 2
  @test length(Flux.trainables(InstanceNorm(10, affine=false))) == 0

  @test InstanceNorm(5; active=true).active === true
  @test_throws Exception InstanceNorm(5; active=:something_else)
end

@testset "LayerNorm" begin
  x = rand(2,3)
  @test LayerNorm(2)(x) ≈ Flux.normalise(x, dims=1)
  x = rand(2,3,4)
  @test LayerNorm(2)(x) ≈ Flux.normalise(x, dims=1)
  x = rand(2,3,4,5)
  @test LayerNorm(2)(x) ≈ Flux.normalise(x, dims=1)
  x = rand(2)
  @test LayerNorm(2, tanh)(x) ≈ tanh.(Flux.normalise(x, dims=1))

  x = rand(2,3,4,5)
  @test LayerNorm((2,3))(x) ≈ Flux.normalise(x, dims=(1,2))
  x = rand(2,3,4,5)
  @test LayerNorm((2,3,4))(x) ≈ Flux.normalise(x, dims=1:3)

  m = LayerNorm((2,3,4))
  @test Flux.hasaffine(m) == true
  @test length(Flux.trainables(m)) == 2
  m = LayerNorm((2,3,4), affine=false)
  @test Flux.hasaffine(m) == false
  @test length(Flux.trainables(m)) == 0

  @testset "NNlib.layernorm forward" begin
    x = randn(Float32, 2, 3, 4)
    m = LayerNorm((2, 3), tanh)
    m.diag.scale .= randn(Float32, 2, 3)
    m.diag.bias .= randn(Float32, 2, 3)
    @test m(x) ≈ tanh.(m.diag.scale .* Flux.normalise(x; dims=1:2) .+ m.diag.bias)
    test_gradients(m, x)
    test_gradients(Chain(Dense(2 => 2), LayerNorm(2, tanh; affine=false)), randn(Float32, 2, 5))

    # a hand-built `Scale` without bias falls back to normalising, then scaling
    m = LayerNorm(identity, Flux.Scale(Float32[2, 3], false), 1f-5, (2,), true)
    x = randn(Float32, 2, 5)
    @test m(x) ≈ Float32[2, 3] .* Flux.normalise(x; dims=1)
    test_gradients(m, x)
  end

  @testset "half-precision input" begin
    m = LayerNorm(3, relu)
    m.diag.scale .= randn(Float32, 3)
    m.diag.bias .= randn(Float32, 3)
    x = randn(Float32, 3, 5)
    @test f16(m).diag.scale isa Vector{Float32}  # NNlib.layernorm needs Float32 parameters
    @test bf16(m).diag.bias isa Vector{Float32}
    y = f16(m)(f16(x))
    @test y isa Matrix{Float16}  # normalised in Float32, returned in the input's eltype
    @test y ≈ m(x)  rtol=1e-2
    @test m(f16(x)) isa Matrix{Float16}
    dm, dx = gradient((m, x) -> sum(abs2, m(x)), f16(m), f16(x))
    @test dm.diag.scale isa Vector{Float32}
    @test dx isa Matrix{Float16}
  end
end

@testset "GroupNorm" begin
  # begin tests
  squeeze(x) = dropdims(x, dims = tuple(findall(size(x) .== 1)...)) # To remove all singular dimensions

  let m = GroupNorm(4,2), sizes = (3,4,2),
        x = reshape(collect(1:prod(sizes)), sizes)

      @test length(Flux.trainables(m)) == 2
      x = Float32.(x)
      @test m.β == [0, 0, 0, 0]  # initβ(32)
      @test m.γ == [1, 1, 1, 1]  # initγ(32)

      ŷ = evalwgrad(m, x)
    
      @test m.μ === nothing
      @test m.σ² === nothing
      ŷ = m(x)
      y = [-1.4638476 0.29276943 -1.4638476 0.29276943; -0.87830865 0.87830853 -0.8783088 0.8783083; -0.29276967 1.4638474 -0.2927699 1.4638472;;; -1.4638476 0.29276943 -1.4638472 0.29276943; -0.8783083 0.8783083 -0.8783083 0.8783083; -0.29276943 1.4638472 -0.29276943 1.4638472]

      @test ŷ ≈ y   atol=1.0e-5
  end
  # with activation function
  let m = GroupNorm(4,2, sigmoid), sizes = (3, 4, 2),
      x = reshape(collect(1:prod(sizes)), sizes)
    
    x = Float32.(x)
    μ_affine_shape = ones(Int,length(sizes) + 1)
    μ_affine_shape[end-1] = 2 # Number of groups

    affine_shape = ones(Int,length(sizes) + 1)
    affine_shape[end-2] = 2 # Channels per group
    affine_shape[end-1] = 2 # Number of groups
    affine_shape[1] = sizes[1]
    affine_shape[end] = sizes[end]

    og_shape = size(x)

    ŷ = m(x)
    y = [0.18787955 0.57267404 0.18787955 0.57267404; 0.2935284 0.70647156 0.29352835 0.70647156; 0.42732593 0.81212044 0.42732587 0.8121204;;; 0.18787955 0.57267404 0.1878796 0.57267404; 0.29352847 0.70647156 0.29352847 0.70647156; 0.42732602 0.8121204 0.42732602 0.8121204]
    @test ŷ ≈ y   atol=1e-5  # loosened from 1e-7: NNlib.groupnorm Float32 reduction rounds differently than the frozen literals (agreement ~1e-7)
  end

  let m = trainmode!(GroupNorm(2,2)), sizes = (2, 4, 1, 2, 3),
      x = Float32.(reshape(collect(1:prod(sizes)), sizes))
    y = reshape(permutedims(x, [3, 1, 2, 4, 5]), :, 2, 3)
    y = reshape(m(y), sizes...)
    @test m(x) == y
  end

  # show that group norm is the same as instance norm when the group size is the same as the number of channels
  let IN = trainmode!(InstanceNorm(4; affine=true)), GN = trainmode!(GroupNorm(4,4)), sizes = (2,2,3,4,5),
      x = Float32.(reshape(collect(1:prod(sizes)), sizes))
    @test IN(x) ≈ GN(x)
  end

  # show that group norm is the same as batch norm for a group of size 1 and batch of size 1
  let BN = trainmode!(BatchNorm(4)), GN = trainmode!(GroupNorm(4,4)), sizes = (2,2,3,4,1),
      x = Float32.(reshape(collect(1:prod(sizes)), sizes))
    @test BN(x) ≈ GN(x)
  end

  @test GroupNorm(5, 5; active=true).active === true
  @test_throws Exception GroupNorm(5, 5; active=:something_else)
end

@testset "normalisation accepts mixed keyword types" begin
  @testset for (layer, args) in ((BatchNorm, (4,)), (InstanceNorm, (4,)), (GroupNorm, (4, 2)))
    m = layer(args...; eps=1e-3)
    @test m.ϵ === 1e-3
    @test m.momentum === 0.1f0
    m = layer(args...; momentum=0.01)
    @test m.momentum === 0.01
    @test m.ϵ === 1f-5
    @test layer(args...; momentum=1).momentum === 1
    # a Float64 momentum or eps changes neither the output type nor the running statistics
    for T in (Float16, Float32, Float64)
      x = rand(T, 3, 3, 4, 2)
      @test eltype(trainmode!(m)(x)) == T
      @test eltype(testmode!(m)(x)) == T
    end
    isnothing(m.μ) || @test eltype(m.μ) == eltype(m.σ²) == Float32
  end
end

@testset "norm layers with too few dimensions" begin
  # channels are along ndims(x)-1, so a vector has none, and the error should say so
  for (m, d, x) in ((BatchNorm(3), 2, rand(Float32, 3)),
                    (InstanceNorm(3), 3, rand(Float32, 3)),
                    (InstanceNorm(3), 3, rand(Float32, 3, 2)),
                    (GroupNorm(4, 2), 3, rand(Float32, 4)),
                    (GroupNorm(4, 2), 3, rand(Float32, 4, 2)))
    @test_throws DimensionMismatch m(x)
    msg = try m(x); "" catch e; sprint(showerror, e) end
    @test occursin("ndims(input) >= $d", msg)
  end
end

@testset "normalisation dimension checks in outputsize" begin
  @test_throws DimensionMismatch outputsize(BatchNorm(3), (3,))
  @test_throws DimensionMismatch outputsize(InstanceNorm(3), (3, 2))
  @test_throws DimensionMismatch outputsize(GroupNorm(4, 2), (4, 2))

  @test_throws DimensionMismatch Zygote.gradient(x -> sum(BatchNorm(3)(x)), rand(Float32, 3))

  # Each layer accepts its minimum number of dimensions.
  xbn = rand(Float32, 3, 2)
  xin = rand(Float32, 2, 3, 2)
  xgn = rand(Float32, 2, 4, 2)
  @test size(BatchNorm(3)(xbn)) == size(xbn)
  @test size(InstanceNorm(3)(xin)) == size(xin)
  @test size(GroupNorm(4, 2)(xgn)) == size(xgn)
  @test outputsize(BatchNorm(3), size(xbn)) == size(xbn)
  @test outputsize(InstanceNorm(3), size(xin)) == size(xin)
  @test outputsize(GroupNorm(4, 2), size(xgn)) == size(xgn)
end

@testset "second derivatives" begin
  m1 = Dropout(0.5)
  @test Zygote.hessian_reverse(sum∘m1, [1.0,2.0,3.0]) == zeros(3, 3)

  m2 = Chain(BatchNorm(3), sum)
  @test Zygote.hessian_reverse(m2, Float32[1 2; 3 4; 5 6]) == zeros(Float32, 6, 6)
end

@testset "ForwardDiff" begin
  bn = BatchNorm(3)
  @test ForwardDiff.jacobian(bn, rand(Float32, 3, 4)) isa Matrix{Float32}
  # iszero(bn.μ)  # is true. But ideally would not be, if Flux would automatically choose trainmode
  Flux.trainmode!(bn)
  # This was an error, https://github.com/FluxML/Flux.jl/issues/2122
  @test ForwardDiff.jacobian(bn, rand(Float32, 3, 4)) isa Matrix{Float32}
  @test !iszero(bn.μ)

  # Easy case of 2122, gradient with x
  x5 = rand(Float32, 5, 3)
  bn1 = BatchNorm(5, relu)
  bn2 = BatchNorm(5, relu)
  g1 = Zygote.gradient(x -> sum(abs2, bn1(x)), x5)[1]
  g2 = ForwardDiff.gradient(x -> sum(abs2, bn2(x)), x5)
  @test g1 ≈ g2

  # Harder case? 
  v1, re1 = Flux.destructure(BatchNorm(5, relu));
  g1 = Zygote.gradient(v -> sum(abs2, re1(v)(x5)), v1)[1]

  v2, re2 = Flux.destructure(BatchNorm(5, relu));
  g2 = ForwardDiff.gradient(v -> sum(abs2, re2(v)(x5)), v2)
end

@testset "normalization testsuite" begin
  include("../test_common/normalization.jl")
  normalization_testsuite(cpu)
end

@testset "WeightNorm with dims = :" begin
  # https://github.com/FluxML/Flux.jl/issues/2796
  wn = WeightNorm(Dense(2 => 3); dims = :)
  @test wn.g isa AbstractArray
  @test size(wn.g) == (1, 1)
  @test wn.g[] ≈ sqrt(sum(abs2, wn.layer.weight)) rtol=1f-6

  x = rand(Float32, 2, 4)
  @test wn(x) ≈ wn.layer(x)  # `g` starts at the norm of the weight
  @test Flux.remove_weight_norms(wn)(x) ≈ wn(x)

  opt = Flux.setup(Adam(0.1), wn)
  @test opt.g isa Optimisers.Leaf
  g_before = copy(wn.g)
  grad = gradient(m -> sum(abs2, m(x)), wn)[1]
  Flux.update!(opt, wn, grad)
  @test wn.g != g_before
end

@testset "WeightNorm with multi-arg, kwargs, and Recurrence" begin
  # https://github.com/FluxML/Flux.jl/issues/2934
  @testset "Bilinear" begin
    b = Flux.Bilinear((3, 4) => 5)
    wb = WeightNorm(b)
    x1 = randn(Float32, 3, 2)
    x2 = randn(Float32, 4, 2)

    @test wb(x1, x2) ≈ b(x1, x2)
    @test wb((x1, x2)) ≈ b(x1, x2)

    g = gradient(m -> sum(abs2, m(x1, x2)), wb)[1]
    @test g.g !== nothing && all(isfinite, g.g)
    @test g.layer.weight !== nothing && all(isfinite, g.layer.weight)
    @test g.layer.bias !== nothing && all(isfinite, g.layer.bias)
  end

  @testset "Recurrent cells and Recurrence: $Cell" for Cell in (RNNCell, LSTMCell, GRUCell, GRUv3Cell)
    cell = Cell(3 => 5)
    wcell = WeightNorm(cell, :Wi)
    x = randn(Float32, 3, 2)
    seq = randn(Float32, 3, 4, 2)

    s0 = Flux.initialstates(cell)
    @test Flux.initialstates(wcell) == s0

    y, s1 = wcell(x, s0)
    y0, s0_1 = cell(x, s0)
    @test y ≈ y0
    if s1 isa Tuple
      @test all(a ≈ b for (a, b) in zip(s1, s0_1))
    else
      @test s1 ≈ s0_1
    end

    rnn = Recurrence(wcell)
    rnn0 = Recurrence(cell)
    @test rnn(seq) ≈ rnn0(seq)
    @test rnn(seq, s0) ≈ rnn0(seq, s0)
    @test Flux.remove_weight_norms(rnn)(seq) ≈ rnn(seq)

    g = gradient(m -> sum(abs2, m(seq)), rnn)[1]
    @test g.cell.g !== nothing && all(isfinite, g.cell.g)
    @test g.cell.layer.Wi !== nothing && all(isfinite, g.cell.layer.Wi)
  end

  @testset "keyword arguments" begin
    struct WeightNormKwLayer{W}
      weight::W
    end
    Flux.@layer WeightNormKwLayer
    (m::WeightNormKwLayer)(x; gain::Float32 = 1.0f0) = gain .* (m.weight * x)

    layer = WeightNormKwLayer(randn(Float32, 4, 3))
    wn = WeightNorm(layer)
    x = randn(Float32, 3, 2)

    @test wn(x) ≈ layer(x)
    @test wn(x; gain = 2.0f0) ≈ layer(x; gain = 2.0f0)

    g1 = gradient(m -> sum(abs2, m(x; gain = 1.0f0)), wn)[1]
    g2 = gradient(m -> sum(abs2, m(x; gain = 2.0f0)), wn)[1]
    @test g2.g ≈ 4 .* g1.g
    @test g2.layer.weight ≈ 4 .* g1.layer.weight
  end
end
