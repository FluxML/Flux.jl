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

@testset "mooncake precision mismatch (_match_eltype)" begin
    # Float32 layers with Float64 inputs (triggers @warn + conversion)
    for (layer, x, name) in [
        (Dense(2 => 3), randn(Float64, 2, 4), "Dense"),
        (Conv((3, 3), 2 => 4), randn(Float64, 5, 5, 2, 2), "Conv"),
        (CrossCor((3, 3), 2 => 4), randn(Float64, 5, 5, 2, 2), "CrossCor"),
        (ConvTranspose((3, 3), 2 => 4), randn(Float64, 5, 5, 2, 2), "ConvTranspose"),
        (DepthwiseConv((3, 3), 2 => 4), randn(Float64, 5, 5, 2, 2), "DepthwiseConv"),
    ]
        @testset "$name Float32 layer + Float64 input" begin
            gm = Flux.gradient((l, inp) -> sum(l(inp)), AutoMooncake(), layer, x)
            gz = Flux.gradient((l, inp) -> sum(l(inp)), AutoZygote(), layer, x)
            @test eltype(gm[2]) == Float64
            @test all(isfinite, gm[2])
            @test gm[2] ≈ gz[2]
            @test gm[1].weight ≈ gz[1].weight
            @test gm[1].bias ≈ gz[1].bias
        end
    end

    @testset "Float16 layer + Float32 input" begin
        m16 = f16(Dense(2 => 3))
        x32 = randn(Float32, 2, 4)
        gm = Flux.gradient((l, inp) -> sum(l(inp)), AutoMooncake(), m16, x32)
        gz = Flux.gradient((l, inp) -> sum(l(inp)), AutoZygote(), m16, x32)
        @test eltype(gm[2]) == Float32
        @test all(isfinite, gm[2])
        @test gm[2] ≈ gz[2] rtol=1e-2
        @test gm[1].weight ≈ gz[1].weight rtol=1e-2
        @test gm[1].bias ≈ gz[1].bias rtol=1e-2
    end

    @testset "edge cases (view input and silent Float64<-Float32 conversion)" begin
        m32 = Dense(2 => 3)
        buf = randn(Float64, 4, 4)
        xv = @view buf[1:2, 1:3]
        gm_v = Flux.gradient((l, inp) -> sum(l(inp)), AutoMooncake(), m32, xv)
        gz_v = Flux.gradient((l, inp) -> sum(l(inp)), AutoZygote(), m32, xv)
        @test view(gm_v[2].fields.parent, 1:2, 1:3) ≈ gz_v[2]
        @test gm_v[1].weight ≈ gz_v[1].weight

        m64 = f64(Dense(2 => 3))
        x32 = randn(Float32, 2, 4)
        gm_s = Flux.gradient((l, inp) -> sum(l(inp)), AutoMooncake(), m64, x32)
        gz_s = Flux.gradient((l, inp) -> sum(l(inp)), AutoZygote(), m64, x32)
        @test eltype(gm_s[2]) == Float32
        @test gm_s[2] ≈ gz_s[2]
        @test gm_s[1].weight ≈ gz_s[1].weight
    end
end
