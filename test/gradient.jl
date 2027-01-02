@testset "AutoADTypes gradient" begin
    m = Dense(2 => 2)
    x = rand(Float32, 2)
    g_zygote = Flux.gradient(m -> sum(m(x)), AutoZygote(), m)[1]
    g_mooncake = Flux.gradient(m -> sum(m(x)), AutoMooncake(), m)[1]
    @test g_zygote.weight ≈ g_mooncake.weight
end

@testset "AutoFiniteDifferences gradient and withgradient" begin
    ad = AutoFiniteDifferences(; fdm = _default_fdm())

    # Single-argument Dense (non-iterable)
    m = f64(Dense(2 => 2))
    x = Float64[1.0, 2.0]
    g_z = Flux.gradient(m -> sum(m(x)), AutoZygote(), m)[1]
    g_fd = Flux.gradient(m -> sum(m(x)), ad, m)[1]
    @test g_fd.weight ≈ g_z.weight rtol=1e-6
    @test g_fd.bias ≈ g_z.bias rtol=1e-6

    # Single-argument Chain (iterable — must not splat layers)
    c = f64(Chain(Dense(2 => 3, tanh), Dense(3 => 1)))
    gc_z = Flux.gradient(m -> sum(m(x)), AutoZygote(), c)[1]
    gc_fd = Flux.gradient(m -> sum(m(x)), ad, c)[1]
    @test gc_fd.layers[1].weight ≈ gc_z.layers[1].weight rtol=1e-6
    @test gc_fd.layers[2].weight ≈ gc_z.layers[2].weight rtol=1e-6

    # Single-argument Vector (iterable — must not splat elements)
    v = Float64[1.0, -2.0, 3.0]
    gv_z = Flux.gradient(v -> sum(abs2, v), AutoZygote(), v)[1]
    gv_fd = Flux.gradient(v -> sum(abs2, v), ad, v)[1]
    @test gv_fd ≈ gv_z rtol=1e-6

    # Single-argument Tuple (must not splat tuple elements)
    t = (Float64[1.0, 2.0], Float64[3.0, 4.0])
    gt_z = Flux.gradient(ab -> sum(ab[1] .* ab[2]), AutoZygote(), t)[1]
    gt_fd = Flux.gradient(ab -> sum(ab[1] .* ab[2]), ad, t)[1]
    @test gt_fd[1] ≈ gt_z[1] rtol=1e-6
    @test gt_fd[2] ≈ gt_z[2] rtol=1e-6

    # withgradient returns a NamedTuple (val, grad) for both single-arg and multi-arg
    wg1_z = Flux.withgradient(m -> sum(m(x)), AutoZygote(), m)
    wg1_fd = Flux.withgradient(m -> sum(m(x)), ad, m)
    @test wg1_fd isa NamedTuple{(:val, :grad)}
    @test wg1_fd.val ≈ wg1_z.val rtol=1e-6
    @test wg1_fd.grad[1].weight ≈ wg1_z.grad[1].weight rtol=1e-6
    @test wg1_fd.grad[1].bias ≈ wg1_z.grad[1].bias rtol=1e-6

    wg2_z = Flux.withgradient((m, x) -> sum(m(x)), AutoZygote(), m, x)
    wg2_fd = Flux.withgradient((m, x) -> sum(m(x)), ad, m, x)
    @test wg2_fd isa NamedTuple{(:val, :grad)}
    @test wg2_fd.val ≈ wg2_z.val rtol=1e-6
    @test wg2_fd.grad[1].weight ≈ wg2_z.grad[1].weight rtol=1e-6
    @test wg2_fd.grad[2] ≈ wg2_z.grad[2] rtol=1e-6

    # withgradient auxiliary outputs (Tuple and NamedTuple, including numeric aux)
    aux_tup_z = Flux.withgradient((m, x) -> (sum(m(x)), m(x)), AutoZygote(), m, x)
    aux_tup_fd = Flux.withgradient((m, x) -> (sum(m(x)), m(x)), ad, m, x)
    @test aux_tup_fd isa NamedTuple{(:val, :grad)}
    @test aux_tup_fd.val[1] ≈ aux_tup_z.val[1] rtol=1e-6
    @test aux_tup_fd.val[2] ≈ aux_tup_z.val[2] rtol=1e-6
    @test aux_tup_fd.grad[1].weight ≈ aux_tup_z.grad[1].weight rtol=1e-6
    @test aux_tup_fd.grad[2] ≈ aux_tup_z.grad[2] rtol=1e-6

    aux_nt_z = Flux.withgradient(m -> (loss = sum(m(x)), ŷ = m(x)), AutoZygote(), m)
    aux_nt_fd = Flux.withgradient(m -> (loss = sum(m(x)), ŷ = m(x)), ad, m)
    @test aux_nt_fd isa NamedTuple{(:val, :grad)}
    @test aux_nt_fd.val isa NamedTuple{(:loss, :ŷ)}
    @test aux_nt_fd.val.loss ≈ aux_nt_z.val.loss rtol=1e-6
    @test aux_nt_fd.val.ŷ ≈ aux_nt_z.val.ŷ rtol=1e-6
    @test aux_nt_fd.grad[1].weight ≈ aux_nt_z.grad[1].weight rtol=1e-6

    # trainstep! with AutoFiniteDifferences (scalar and auxiliary outputs)
    m_z = deepcopy(m)
    m_fd = deepcopy(m)
    opt_z = Flux.setup(Descent(0.05), m_z)
    opt_fd = Flux.setup(Descent(0.05), m_fd)
    l_z = Flux.trainstep!((m, x) -> sum(abs2, m(x)), AutoZygote(), m_z, x, opt_z)
    l_fd = Flux.trainstep!((m, x) -> sum(abs2, m(x)), ad, m_fd, x, opt_fd)
    @test l_fd ≈ l_z rtol=1e-6
    @test m_fd.weight ≈ m_z.weight rtol=1e-6
    @test m_fd.bias ≈ m_z.bias rtol=1e-6

    l_aux_z, y_aux_z = Flux.trainstep!((m, x) -> (sum(abs2, m(x)), m(x)), AutoZygote(), m_z, x, opt_z)
    l_aux_fd, y_aux_fd = Flux.trainstep!((m, x) -> (sum(abs2, m(x)), m(x)), ad, m_fd, x, opt_fd)
    @test l_aux_fd ≈ l_aux_z rtol=1e-6
    @test y_aux_fd ≈ y_aux_z rtol=1e-6
    @test m_fd.weight ≈ m_z.weight rtol=1e-6
    @test m_fd.bias ≈ m_z.bias rtol=1e-6
end

@testset "AutoFiniteDifferences scalar arguments" begin
    ad = AutoFiniteDifferences(; fdm = _default_fdm())

    for T in (Float32, Float64)
        x = T(2)
        g = Flux.gradient(a -> a^3, ad, x)[1]
        @test g isa T
        @test g ≈ T(12) rtol=1e-3
    end

    g = Flux.gradient(*, ad, 2.0, 3.0, 5.0)
    @test length(g) == 3
    for (actual, expected) in zip(g, (15.0, 10.0, 6.0))
        @test actual ≈ expected rtol=1e-6
    end

    # Integer and rational arguments are differentiable as in `withgradient(/, 1, 2)`.
    for (a, b) in ((1, 2), (1 // 1, 2 // 1))
        v, gs = Flux.withgradient(/, ad, a, b)
        @test v === a / b
        @test gs[1] ≈ 0.5 rtol=1e-6
        @test gs[2] ≈ -0.25 rtol=1e-6
    end

    z = 1.0 + 2.0im
    fz = c -> real(c)^2 + 3 * imag(c)^2
    @test Flux.gradient(fz, ad, z)[1] ≈ Flux.gradient(fz, AutoZygote(), z)[1] rtol=1e-6

    # Mixed with array arguments and models.
    f = (a, v) -> a^2 + a * sum(v)
    v0 = [1.0, 2.0]
    gf = Flux.gradient(f, ad, 3.0, v0)
    gz = Flux.gradient(f, AutoZygote(), 3.0, v0)
    @test gf[1] ≈ gz[1] rtol=1e-6
    @test gf[2] ≈ gz[2] rtol=1e-6

    m = Dense(Float64[1 2; 3 4])
    gm = Flux.gradient((m, a) -> a * sum(m([1.0, 2.0])), ad, m, 2.0)
    @test gm[1].weight ≈ [2.0 4.0; 2.0 4.0] rtol=1e-6
    @test gm[2] ≈ 16.0 rtol=1e-6

    v, gs = Flux.withgradient(a -> (sin(a), [a]), ad, 1.0)
    @test v[1] == sin(1.0)
    @test gs[1] ≈ cos(1.0) rtol=1e-6

    # Numeric fields nested inside an argument remain constants, as in `destructure`.
    nested = (scale = 3.0, w = [1.0, 2.0])
    gn = Flux.gradient((n, a) -> a * n.scale * sum(n.w), ad, nested, 2.0)
    @test gn[1].scale == 3.0
    @test gn[1].w ≈ [6.0, 6.0] rtol=1e-6
    @test gn[2] ≈ 9.0 rtol=1e-6

    # Boolean arguments are not differentiated, matching Zygote.
    gb = Flux.gradient((a, flag) -> flag ? a^2 : 0.0, ad, 2.0, true)
    @test gb[1] ≈ 4.0 rtol=1e-6
    @test gb[2] === true
end
