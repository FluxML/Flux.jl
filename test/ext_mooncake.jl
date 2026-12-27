@testset "mooncake gradient" begin
    for (model, x, name) in TEST_MODELS
        @testset "grad check $name" begin
            @test test_gradients(model, x; reference=AutoZygote(), compare=AutoMooncake())
        end
    end
end

@testset "mooncake withgradient auxiliary output" begin
    # scalar output (no aux)
    g0 = Flux.withgradient(x -> sum(2 .* x), AutoMooncake(), [1.0, 2.0, 3.0])
    @test g0.val ≈ 12.0
    @test g0.grad[1] ≈ [2.0, 2.0, 2.0]

    # Tuple aux output: the first element is the loss, the rest are auxiliary.
    g1 = Flux.withgradient(AutoMooncake(), [1.0, 2.0, 4.0]) do x
        z = 1 ./ x
        sum(z), z  # here z is an auxillary output
    end
    @test g1.grad[1] ≈ [-1.0, -0.25, -0.0625]
    @test g1.val[1] ≈ 1.75
    @test g1.val[2] ≈ [1.0, 0.5, 0.25]

    # NamedTuple aux output, including a non-differentiable auxiliary.
    g2 = Flux.withgradient(AutoMooncake(), [1.0, 2.0, 4.0]) do x
        z = 1 ./ x
        (loss=sum(z), aux=string(z))
    end
    @test g2.grad[1] ≈ [-1.0, -0.25, -0.0625]
    @test g2.val.loss ≈ 1.75
    @test g2.val.aux == "[1.0, 0.5, 0.25]"
end

@testset "mooncake mse rule" begin
    @testset "$P" for P in (Float32, Float64)
        rng = Random.Xoshiro(123)
        Mooncake.TestUtils.test_rule(
            rng, Flux.Losses.mse, randn(rng, P, 3), randn(rng, P, 3);
            is_primitive=true, perf_flag=:none, mode=Mooncake.ReverseMode,
        )
    end
    @testset "Float16" begin
        x, y = randn(Float16, 3), randn(Float16, 3)
        g = Flux.gradient(Flux.mse, AutoMooncake(), x, y)
        gz = Flux.gradient(Flux.mse, AutoZygote(), x, y)
        @test eltype(g[1]) == eltype(g[2]) == Float16
        @test g[1] ≈ gz[1]
        @test g[2] ≈ gz[2]
    end
end

@testset "mooncake gradient through f64" begin
    W = randn(Float32, 4, 4)
    m = Chain(Dense(W, true, tanh), LayerNorm(4), Dense(W))  # tied weight
    x = randn(Float32, 4, 3)
    loss(m) = sum(abs2, m(x))
    g = Flux.gradient(loss, AutoMooncake(), m)[1]
    g64 = Flux.gradient(m -> loss(f64(m)), AutoMooncake(), m)[1]
    @test eltype(g64.layers[1].weight) == Float32
    @test g64.layers[1].weight ≈ g.layers[1].weight
    @test g64.layers[2].diag.scale ≈ g.layers[2].diag.scale
end

@testset "mooncake _to_bf16 rule" begin
    # `_to_bf16` is a straight-through estimator over a piecewise-constant rounding function,
    # so finite-difference checks in `TestUtils.test_rule` do not apply; verify forward/reverse
    # primitive dispatch and end-to-end layer gradients against Zygote.
    rng = Random.Xoshiro(123)
    @testset "scalar $T" for T in (Float32, Float64, Float16, Flux.BFloat16)
        x = T(-1.375)
        d_fwd = Mooncake.value_and_derivative!!(
            Mooncake.build_frule(Flux._to_bf16, x),
            Mooncake.Dual(Flux._to_bf16, Mooncake.NoTangent()),
            Mooncake.Dual(x, T(2.0)),
        )
        @test Mooncake.primal(d_fwd) === Flux._to_bf16(x)
        @test Mooncake.tangent(d_fwd) === Flux._to_bf16(T(2.0))

        y_rev, (df_rev, dx_rev) = Mooncake.value_and_pullback!!(
            Mooncake.build_rrule(Flux._to_bf16, x),
            Flux.BFloat16(2.5),
            Flux._to_bf16,
            x,
        )
        @test y_rev === Flux._to_bf16(x)
        @test df_rev isa Mooncake.NoTangent
        @test dx_rev === T(2.5)
    end

    # `bf16(m)` inside `AutoMooncake()` (untied weights; tied-weight Mooncake accumulation is separate).
    m = Chain(Dense(randn(rng, Float32, 4, 4), randn(rng, Float32, 4), tanh),
              LayerNorm(4),
              Dense(randn(rng, Float32, 4, 4), randn(rng, Float32, 4)))
    x32 = randn(rng, Float32, 4, 3)
    xbf = Flux.BFloat16.(x32)
    gz = Flux.gradient(l -> sum(abs2, bf16(l)(xbf)), AutoZygote(), m)[1]
    gm = Flux.gradient(l -> sum(abs2, bf16(l)(xbf)), AutoMooncake(), m)[1]
    @test eltype(gm.layers[1].weight) == Float32
    @test eltype(gm.layers[3].weight) == Float32
    @test gm.layers[1].weight ≈ gz.layers[1].weight rtol=1e-1
    @test gm.layers[2].diag.scale ≈ gz.layers[2].diag.scale rtol=1e-1
    @test gm.layers[3].weight ≈ gz.layers[3].weight rtol=1e-1

    m_bf = bf16(Dense(randn(rng, Float32, 3, 2), randn(rng, Float32, 3)))
    for x in (randn(rng, Float32, 2, 4),
              randn(rng, Float64, 2, 4),
              randn(rng, Float16, 2, 4),
              rand(rng, -3:3, 2, 4),
              adjoint(randn(rng, Float32, 4, 2)),
              transpose(randn(rng, Float32, 4, 2)))
        gz_in = Flux.gradient((l, inp) -> sum(l(inp)), AutoZygote(), m_bf, x)
        gm_in = Flux.gradient((l, inp) -> sum(l(inp)), AutoMooncake(), m_bf, x)
        @test eltype(gm_in[1].weight) == Flux.BFloat16
        @test gm_in[1].weight ≈ gz_in[1].weight rtol=5e-2
        @test gm_in[1].bias ≈ gz_in[1].bias rtol=5e-2
        if eltype(x) <: Integer
            @test all(==(Mooncake.NoTangent()), gm_in[2])
        else
            @test eltype(gm_in[2]) == eltype(x)
            @test gm_in[2] ≈ gz_in[2] rtol=5e-2
        end
    end

    c_bf = bf16(Conv(randn(rng, Float32, 3, 3, 2, 4), randn(rng, Float32, 4)))
    xc = randn(rng, Float32, 5, 5, 2, 1)
    gz_c = Flux.gradient((l, inp) -> sum(l(inp)), AutoZygote(), c_bf, xc)
    gm_c = Flux.gradient((l, inp) -> sum(l(inp)), AutoMooncake(), c_bf, xc)
    @test eltype(gm_c[1].weight) == Flux.BFloat16
    @test eltype(gm_c[2]) == Float32
    @test gm_c[1].weight ≈ gz_c[1].weight rtol=5e-2
    @test gm_c[2] ≈ gz_c[2] rtol=5e-2

    zc = randn(rng, ComplexF32, 2, 3)
    gz_z = Flux.gradient(z -> sum(abs2, Flux._to_bf16(z)), AutoZygote(), zc)[1]
    gm_z = Flux.gradient(z -> sum(abs2, Flux._to_bf16(z)), AutoMooncake(), zc)[1]
    @test eltype(gm_z) == ComplexF32
    @test gm_z ≈ gz_z rtol=5e-2
end
