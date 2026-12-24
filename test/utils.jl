@testset "Throttle" begin
  @testset "default behaviour" begin
    a = []
    f = Flux.throttle(()->push!(a, time()), 1, leading=true, trailing=false)
    f()
    f()
    f()
    sleep(1.01)
    @test length(a) == 1
  end

  @testset "leading behaviour" begin
    a = []
    f = Flux.throttle(()->push!(a, time()), 1, leading=true, trailing=false)
    f()
    @test length(a) == 1
    f()
    @test length(a) == 1
    sleep(1.01)
    f()
    @test length(a) == 2
  end

  @testset "trailing behaviour" begin
    a = []
    f = Flux.throttle(()->push!(a, time()), 1, leading=false, trailing=true)
    f()
    @test length(a) == 0
    f()
    @test length(a) == 0
    sleep(1.01)
    @test length(a) == 1
  end

  @testset "arguments" begin
    a = []
    f = Flux.throttle((x)->push!(a, x), 1, leading=true, trailing=true)
    f(1)
    @test a == [1]
    f(2)
    @test a == [1]
    f(3)
    @test a == [1]
    sleep(1.01)
    @test a == [1, 3]
  end
end

@testset "Initialization" begin
  # Set random seed so that these tests don't fail randomly
  Random.seed!(0)

  @testset "Fan in/out" begin
    @test Flux.nfan() == (1, 1) #For a constant
    @test Flux.nfan(100) == (1, 100) #For vector
    @test Flux.nfan(100, 200) == (200, 100) == Flux.nfan((100, 200)) #For Dense layer
    @test Flux.nfan(2, 30, 40) == (2 * 30, 2 * 40) #For 1D Conv layer
    @test Flux.nfan(2, 3, 40, 50) == (2 * 3 * 40, 2 * 3 * 50) #For 2D Conv layer
    @test Flux.nfan(2, 3, 4, 50, 60) == (2 * 3 * 4 * 50, 2 * 3 * 4 * 60) #For 3D Conv layer
  end

  @testset "Basics: $init" for init in [
      Flux.glorot_uniform, Flux.glorot_normal, 
      Flux.kaiming_uniform,Flux.kaiming_normal, 
      Flux.orthogonal, 
      Flux.sparse_init,
      Flux.truncated_normal, Flux.lecun_normal,
      Flux.identity_init,
      Flux.rand32,
      Flux.randn32,
    ]
    if init == Flux.sparse_init
      init = (args...) -> Flux.sparse_init(args...; sparsity=0.5)
    else
      # sparse_init is the only one which accepts only matrices:
      @test size(init(3)) == (3,)
      @test size(init(3, 4, 5)) == (3, 4, 5)
    end
    @test size(init(3, 4)) == (3, 4)
    # only init(size...) is accepted:
    @test_throws MethodError size(init((3, 4, 5))) == (3, 4, 5)

    # rng, and currying:
    @test size(init(MersenneTwister(1), 3, 4)) == (3, 4)
    closure = init(MersenneTwister(1))
    @test size(closure(3, 4)) == (3, 4)

    # eltype, default Float32
    @test eltype(init(3, 4)) == Float32

    # @non_differentiable
    @test gradient(x -> sum(x .* init(3, 4)), 5.0)[1] isa Number
  end

  @testset "glorot: $init" for init ∈ [Flux.glorot_uniform, Flux.glorot_normal]
    # glorot_uniform and glorot_normal should both yield a kernel with
    # variance ≈ 2/(fan_in + fan_out)
    for dims ∈ [(1000,), (100, 100), (100, 400), (2, 3, 32, 64), (2, 3, 4, 32, 64)]
        v = init(dims...)
        fan_in, fan_out = Flux.nfan(dims...)
        σ2 = 2 / (fan_in + fan_out)
        @test 0.9σ2 < var(v) < 1.1σ2
    end
    @test eltype(init(3, 4; gain=1.5)) == Float32
  end

  @testset "kaiming" begin
    # kaiming_uniform should yield a kernel in range [-sqrt(6/n_out), sqrt(6/n_out)]
    # and kaiming_normal should yield a kernel with stddev ~= sqrt(2/n_out)
    for (n_in, n_out) in [(100, 100), (100, 400)]
      v = Flux.kaiming_uniform(n_in, n_out)
      σ2 = sqrt(6/n_out)
      @test -1σ2  < minimum(v) < -0.9σ2
      @test 0.9σ2  < maximum(v) < 1σ2

      v = Flux.kaiming_normal(n_in, n_out)
      σ2 = sqrt(2/n_out)
      @test 0.9σ2 < std(v) < 1.1σ2
    end
    @test eltype(Flux.kaiming_uniform(3, 4; gain=1.5)) == Float32
    @test eltype(Flux.kaiming_normal(3, 4; gain=1.5)) == Float32
  end

  @testset "orthogonal" begin
    # A matrix of dim = (m,n) with m > n should produce a QR decomposition. In the other case, the transpose should be taken to compute the QR decomposition.
    for (rows,cols) in [(5,3),(3,5)]
      v = Flux.orthogonal(rows, cols)
      rows < cols ? (@test v * v' ≈ I(rows)) : (@test v' * v ≈ I(cols))
    end
    for mat in [(3,4,5),(2,2,5)]
      v = Flux.orthogonal(mat...)
      cols = mat[end]
      rows = div(prod(mat),cols)
      v = reshape(v, (rows,cols))
      rows < cols ? (@test v * v' ≈ I(rows)) : (@test v' * v ≈ I(cols))
    end
    @test eltype(Flux.orthogonal(3, 4; gain=1.5)) == Float32
  end

  @testset "sparse_init" begin
    # sparse_init should yield an error for non 2-d dimensions
    # sparse_init should yield no zero elements if sparsity < 0
    # sparse_init should yield all zero elements if sparsity > 1
    # sparse_init should yield exactly ceil(n_in * sparsity) elements in each column for other sparsity values
    # sparse_init should yield a kernel in its non-zero elements consistent with the std parameter

    @test_throws ArgumentError Flux.sparse_init(100, 100, 100, sparsity=0.1)
    v = Flux.sparse_init(100, 100, sparsity=-0.1)
    @test sum(v .== 0) == 0
    v = Flux.sparse_init(100, 100, sparsity=1.1)
    @test sum(v .== 0) == length(v)

    for (n_in, n_out, sparsity, σ) in [(100, 100, 0.25, 0.1), (100, 400, 0.75, 0.01)]
      expected_zeros = ceil(Integer, n_in * sparsity)
      v = Flux.sparse_init(n_in, n_out, sparsity=sparsity, std=σ)
      @test all([sum(v[:,col] .== 0) == expected_zeros for col in 1:n_out])
      @test 0.9 * σ < std(v[v .!= 0]) < 1.1 * σ
    end

    @test eltype(Flux.sparse_init(3, 4; std=1.5, sparsity=0.5)) == Float32

    # the positions of the zeros come from the given rng too
    v = Flux.sparse_init(MersenneTwister(1), 20, 30; sparsity=0.5)
    @test v == Flux.sparse_init(MersenneTwister(1), 20, 30; sparsity=0.5)
    @test v == Flux.sparse_init(MersenneTwister(1); sparsity=0.5)(20, 30)
  end

  @testset "truncated_normal" begin
    m = Flux.truncated_normal(100, 100)
    @test minimum(m) ≈ -2 atol = 0.05  # default arguments
    @test maximum(m) ≈ 2 atol = 0.05
    @test mean(m) ≈ 0 atol = 0.1

    size100 = (100, 100, 100)
    for (μ, σ, lo, hi) in [(0.0, 1, -2, 3), (1, 2, -4.0, 5.0)]
      v = Flux.truncated_normal(size100...; mean = μ, std = σ, lo, hi)
      @test isapprox(mean(v), μ; atol = 1f-1)
      @test isapprox(minimum(v), lo; atol = 1f-2)
      @test isapprox(maximum(v), hi; atol = 1f-2)
      @test eltype(v) == Float32  # despite some Float64 arguments
    end
    for (μ, σ, lo, hi) in [(6, 2, -100.0, 100), (-7.0, 10, -100, 100)]
      v = Flux.truncated_normal(size100...; mean = μ, std = σ, lo, hi)
      @test isapprox(mean(v), μ; atol = 1f-1)
      @test isapprox(std(v), σ; atol = 1f-1)
    end
  end

  @testset "lecun_normal" begin
    @test std(Flux.lecun_normal(10, 1000)) ≈ 0.032f0 rtol=0.1
    @test std(Flux.lecun_normal(1000, 10)) ≈ 0.317f0 rtol=0.1
  end

  @testset "Partial application" begin
    partial_ku = Flux.kaiming_uniform(gain=1e9)
    @test maximum(partial_ku(8, 8)) > 1e9 / 2
    @test maximum(partial_ku(8, 8, gain=1)) < 1e9 / 2

    partial_kn = Flux.kaiming_normal(gain=1e9)
    @test maximum(partial_kn(8, 8)) > 1e9 / 2
    @test maximum(partial_kn(8, 8, gain=1)) < 1e9 / 2

    partial_si = Flux.sparse_init(sparsity=1)
    @test maximum(partial_si(8, 8)) == 0
    @test maximum(partial_si(8, 8, sparsity=0)) > 0
  end

  @testset "identity_init" begin
    @testset "Basic" begin
      partial = Flux.identity_init(gain=3)
      @test partial(3, 3) == Flux.identity_init(3, 3; gain=3) == [3 0 0; 0 3 0; 0 0 3]
      @test eltype(Flux.identity_init(3, 4; gain=1.5)) == Float32  # despite Float64 keyword
    end
    @testset "Non-identity sizes" begin
        @test Flux.identity_init(2, 3)[:, end] == zeros(Float32, 2)
        @test Flux.identity_init(3, 2; shift=1)[1, :] == zeros(Float32, 2)
        @test Flux.identity_init(1, 1, 3, 4)[:, :, :, end] == zeros(Float32, 1, 1, 3)
        @test Flux.identity_init(2, 1, 3, 3)[end, :, :, :] == zeros(Float32, 1, 3, 3)
        @test Flux.identity_init(1, 2, 3, 3)[:, end, :, :] == zeros(Float32, 1, 3, 3)
    end
    @testset "Dense ID mapping" begin
        l = Dense(3 => 3, init = Flux.identity_init)

        indata = reshape(collect(Float32, 1:9), 3, 3)
        @test l(indata) == indata
    end
    @testset "$layer ID mapping with kernelsize $kernelsize" for layer in (Conv, ConvTranspose, CrossCor), kernelsize in (
        (1,),
        (3,),
        (1, 3),
        (3, 5),
        (3, 5, 7))
        nch = 3
        l = layer(kernelsize, nch=>nch, init=Flux.identity_init, pad=SamePad())

        indata = randn(Float32, kernelsize..., nch, nch)
        @test l(indata) == indata
    end
    @testset "Inception identity" begin
      insize = 7
      path1 = Conv((1, 3), insize=>2; init=Flux.identity_init, pad=SamePad())
      path2 = Conv((3, 5), insize=>3; init=Flux.identity_init(shift=(0, 0, 2, 0)), pad=SamePad())
      path3 = Conv((5, 7), insize=>2; init=Flux.identity_init(shift=(0, 0, 5, 0)), pad=SamePad())
      block = Parallel((xs...) -> cat(xs...;dims=3), path1, path2, path3)

      indata = randn(Float32, 9, 9, 7, 2)
      @test block(indata) == indata
    end
  end
end

@testset "Trainables" begin
  m = Dense(10 => 5)
  @test size.(Flux.trainables(m)) == [(5, 10), (5,)]
  m = RNN(10 => 5)
  @test size.(Flux.trainables(m)) == [(5, 10), (5, 5), (5,)]

  # Layer duplicated in same chain, params just once pls.
  c = Chain(m, m)
  @test size.(Flux.trainables(c)) == [(5, 10), (5, 5), (5,)]

  # Self-referential array. Just want params, no stack overflow pls.
  r = Any[nothing,m]
  r[1] = r
  @test_broken size.(Flux.trainables(r)) == [(5, 10), (5, 5), (5,)]

  # Ensure functor explores inside Transpose but not SubArray
  m = (x = view([1,2,3]pi, 1:2), y = transpose([4 5]pi))
  @test size.(Flux.trainables(m)) == [(2,), (1, 2)]
end

@testset "trainables gradient" begin
  m = (x=[1,2.0], y=[3.0]);

  gnew = gradient(m -> (sum(norm, Flux.trainables(m))), m)[1]
  @test gnew.x ≈ [0.4472135954999579, 0.8944271909999159]
  @test gnew.y ≈ [1.0]
end

@testset "precision_mismatch preference" begin
  d = Dense(3 => 2)
  x64 = rand(Float64, 3)
  @test Flux.PRECISION_MISMATCH in ("warn", "error")
  @test Flux._check_precision_mismatch("error") == "error"
  @test_throws ArgumentError Flux._check_precision_mismatch("errror")
  @test_throws ArgumentError Flux._check_precision_mismatch(true)
  @test (@test_logs (:warn, r"Float32 parameters got Float64") Flux._precision_mismatch("warn", d, Float32, x64)) === nothing
  @test_logs (:warn, r"Float16 parameters got Float32") Flux._precision_mismatch("warn", f16(d), Float16, rand(Float32, 3))
  err = try Flux._precision_mismatch("error", d, Float32, x64) catch e; e end
  @test err isa ArgumentError
  @test occursin("Float32 parameters got Float64 input", sprint(showerror, err))
  @test occursin("precision_mismatch", sprint(showerror, err))
  Flux.PRECISION_MISMATCH == "warn" && @test d(x64) isa Vector{Float32}  # the input is converted

  # The preference set in LocalPreferences.toml, in a new process. This compiles Flux once more.
  mktempdir() do dir
    write(joinpath(dir, "Project.toml"), "[extras]\nFlux = \"587475ba-b771-5e3f-ad9e-33799f191a9c\"\n")
    write(joinpath(dir, "LocalPreferences.toml"), "[Flux]\nprecision_mismatch = \"error\"\n")
    code = "using Flux; print(Flux.PRECISION_MISMATCH, ' ', try Dense(3 => 2)(rand(3)); 0 catch e; e isa ArgumentError end)"
    loadpath = join([Base.LOAD_PATH; dir], Sys.iswindows() ? ';' : ':')
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`
    @test readchomp(addenv(cmd, "JULIA_LOAD_PATH" => loadpath)) == "error true"
  end
end

@testset "Precision" begin
  m = Chain(Dense(10 => 5, relu; bias=false), Dense(5 => 2))
  x64 = rand(Float64, 10)
  x32 = rand(Float32, 10)
  i64 = rand(Int64, 10)
  i32 = rand(Int32, 10)

  # Models
  @test eltype(m[1].weight) == Float32
  @test eltype(m(x32)) == Float32
  @test eltype(m(x64)) == Float32  # fixed by _match_eltype
  @test eltype(f64(m)(x32)) == Float64  # _match_eltype promotes, Julia would too
  @test eltype(f64(m)(x64)) == Float64
  @test eltype(f64(m)[1].weight) == Float64
  @test eltype(f32(f64(m))[1].weight) == Float32

  # Float Arrays
  @test f32(x64) isa Vector{Float32}
  @test f16(x64') isa Adjoint{Float16}  # adapt goes inside the Adjoint
  @test f32(x32) === x32  # doesn't copy when eltype is OK
  @test f32(x32') === x32'
  @test gradient(x -> sum(f16(x)), x32)[1] isa Vector{Float32}
  @test gradient(x -> sum(f64(x)), x32')[1] isa Adjoint{Float32}

  # Int Arrays
  @test f32(i64) === i64
  @test f32(i32) === i32

  # BFloat16
  @test eltype(bf16(m)[1].weight) == BFloat16
  @test eltype(bf16(m)(x32)) == BFloat16  # _match_eltype converts the input
  xb = bf16(x32)
  @test Flux._match_eltype(bf16(m)[1], xb) === xb  # doesn't copy when eltype is OK
  @test bf16(m[2])(onehotbatch([1, 3], 1:5)) ≈ bf16(m[2])(bf16(Float32.(onehotbatch([1, 3], 1:5))))
  @test eltype(f32(bf16(m))[1].weight) == Float32
  @test bf16(x64) isa Vector{BFloat16}
  @test bf16(x32) isa Vector{BFloat16}
  @test bf16(x64') isa Adjoint{BFloat16}  # adapt goes inside the Adjoint
  @test bf16(i64) === i64  # integers are not converted
  @test bf16(Float32[1, 1.5, -2.25, 96]) == BFloat16[1, 1.5, -2.25, 96]  # exact round-to-nearest-even
  @test gradient(x -> sum(bf16(x)), x32)[1] isa Vector{Float32}

  @testset "mixed-precision normalization ($cast)" for cast in (f16, bf16)
    Thalf = cast === f16 ? Float16 : BFloat16
    # Normalization layers keep statistics and affine parameters in Float32 under half
    # precision, while other layers are converted fully.
    for layer in (BatchNorm(3),
                  InstanceNorm(3; affine=true, track_stats=true),
                  GroupNorm(4, 2),
                  LayerNorm(3))
      hl = cast(layer)
      params = filter(x -> x isa AbstractArray, collect(Functors.fleaves(hl)))
      @test !isempty(params)
      @test all(p -> eltype(p) == Float32, params)
    end
    hc = cast(Chain(Dense(3 => 3), LayerNorm(3)))
    @test eltype(hc[1].weight) == Thalf
    @test eltype(hc[2].diag.scale) == Float32

    # Forward is only exercised for Float16: the generic bf16 CPU normalization path can
    # hang LLVM codegen (JuliaMath/BFloat16s.jl#107), so bf16 norms are tested on the GPU.
    if cast === f16
      xh = f16(randn(Float32, 4, 4, 3, 2))
      @test eltype(f16(BatchNorm(3))(xh)) == Float16          # mixed: Float32 params, f16 data
      @test eltype(f16(InstanceNorm(3; affine=true))(xh)) == Float16
      @test eltype(f16(GroupNorm(4, 2))(f16(randn(Float32, 4, 4, 4, 2)))) == Float16
      @test eltype(f16(LayerNorm(4))(xh)) == Float16
    end
  end

  @testset "complex numbers" begin
    c32 = rand(ComplexF32, 2,2)
    c64 = rand(ComplexF64, 2,2)
    @test f32(c32) === c32
    @test f32(c64) isa Matrix{ComplexF32}
    nt = (a = c64, b = c32)
    @test f64(nt) isa NamedTuple{(:a, :b), Tuple{Matrix{ComplexF64}, Matrix{ComplexF64}}}
    @test f16(nt) isa NamedTuple{(:a, :b), Tuple{Matrix{ComplexF16}, Matrix{ComplexF16}}}

    # integers are not converted
    ci32 = ones(Complex{Int32}, 2,2)
    ci64 = zeros(Complex{Int64}, 2,2)
    @test f32(ci32) === ci32
    @test f32(ci64) === ci64    
    nt = (a = ci64, b = ci32)
    @test f16(nt) === nt
  end
end

# Layers with their own precision conversion, through the 2-argument methods of f16 etc.
struct PrecisionNorm{V}
  scale::V
end
Flux.@layer PrecisionNorm
(n::PrecisionNorm)(x) = n.scale .* x
Flux.f16(n::PrecisionNorm, cx) = f32(n, cx)
Flux.bf16(n::PrecisionNorm, cx) = f32(n, cx)

struct PrecisionRotary{D, V}
  proj::D
  freqs::V
end
Flux.@layer PrecisionRotary
(r::PrecisionRotary)(x) = r.proj(x) .* cos.(r.freqs)
Flux.bf16(r::PrecisionRotary, cx) = PrecisionRotary(bf16(r.proj, cx), f32(r.freqs, cx))
Flux.f64(r::PrecisionRotary, cx) = PrecisionRotary(f64(r.proj, cx), f32(r.freqs, cx))

@testset "Custom precision methods" begin
  W = randn(Float32, 4, 4)
  m = Chain(Dense(W), SkipConnection(Chain(PrecisionNorm(ones(Float32, 4))), +),
            PrecisionRotary(Dense(W), rand(Float32, 4)), Dense(4 => 2))
  for (cast, T) in ((f16, Float16), (bf16, BFloat16))
    h = cast(m)
    @test eltype(h[1].weight) == T
    @test eltype(h[2].layers[1].scale) == Float32  # the method applies deep in a model
    @test h[1].weight === h[3].proj.weight  # tied arrays stay tied, also across methods
  end
  b = bf16(m)
  @test eltype(b[3].proj.weight) == BFloat16
  @test eltype(b[3].freqs) == Float32
  @test eltype(f16(m)[3].freqs) == Float16  # no `f16` method for PrecisionRotary
  @test eltype(f16(PrecisionNorm(ones(4))).scale) == Float32  # the layer itself as argument
  @test eltype(f64(f16(m))[2].layers[1].scale) == Float64

  bn = BatchNorm(3)
  h = f16(Chain(bn, Dense(3 => 3), bn))
  @test h[1] === h[3]  # a mutable layer used twice stays one layer

  @testset "gradient" begin
    x = randn(Float32, 4, 3)
    m = Chain(Dense(W, true, tanh), LayerNorm(4), PrecisionRotary(Dense(4 => 4), rand(Float32, 4)), Dense(W))
    loss(m) = sum(abs2, m(x))
    g = gradient(loss, m)[1]
    g64 = gradient(m -> loss(f64(m)), m)[1]
    # each use of the tied `W` gets its own gradient, as without conversion
    @test g64.layers[1].weight ≈ g.layers[1].weight
    @test g64.layers[4].weight ≈ g.layers[4].weight
    @test g64.layers[2].diag.scale ≈ g.layers[2].diag.scale
    @test g64.layers[3].proj.weight ≈ g.layers[3].proj.weight
    @test g64.layers[3].freqs ≈ g.layers[3].freqs
    @test eltype(g64.layers[1].weight) == Float32
    @test eltype(g64.layers[3].freqs) == Float32

    gb = gradient(m -> loss(bf16(m)), m)[1]
    @test eltype(gb.layers[1].weight) == Float32
    @test eltype(gb.layers[3].freqs) == Float32
  end
end

@testset "zero bias" begin
  m = Dense(3 => 2; bias=false)
  @test f64(m).bias === m.bias === false
  @test f32(m).bias === m.bias === false

  @testset "Gradients for broadcasted $op with sizes $s" for op in (+,-,*), s in ((1,), (2,3))
    o = ones(s)
    z = zeros(s)

    gfun(args...) = gradient((x, y) -> sum(op.(x,y)), args...)
    g = gfun(o, z)
    @test gfun(o, false) == (g[1], nothing)

    g = gfun(z, o)
    @test gfun(false, o) == (nothing, g[2])
  end
end

@testset "unsqueeze" begin
  x = randn(2, 3, 2)
  @test @inferred(unsqueeze(x, dims=1)) == reshape(x, 1, 2, 3, 2)
  @test @inferred(unsqueeze(x, dims=2)) == reshape(x, 2, 1, 3, 2)
  @test @inferred(unsqueeze(x, dims=3)) == reshape(x, 2, 3, 1, 2)
  @test @inferred(unsqueeze(x, dims=4)) == reshape(x, 2, 3, 2, 1)
end

@testset "Stacking" begin
  x = randn(3,3)
  stacked = MLUtils.stack([x, x], dims=2)
  @test size(stacked) == (3,2,3)

  stacked_array=[ 8 9 3 5; 9 6 6 9; 9 1 7 2; 7 4 10 6 ]
  unstacked_array=[[8, 9, 9, 7], [9, 6, 1, 4], [3, 6, 7, 10], [5, 9, 2, 6]]
  @test unstack(stacked_array, dims=2) == unstacked_array
  @test MLUtils.stack(unstacked_array, dims=2) == stacked_array
  @test MLUtils.stack(unstack(stacked_array, dims=1), dims=1) == stacked_array
end

@testset "Batching" begin
  stacked_array=[ 8 9 3 5
                  9 6 6 9
                  9 1 7 2
                  7 4 10 6 ]
  unstacked_array=[[8, 9, 9, 7], [9, 6, 1, 4], [3, 6, 7, 10], [5, 9, 2, 6]]
  @test unbatch(stacked_array) == unstacked_array
  @test batch(unstacked_array) == stacked_array

  # no-op for vector of non-arrays
  @test batch([1,2,3]) == [1,2,3]
  @test unbatch([1,2,3]) == [1,2,3]

  # generic iterable
  @test batch(ones(2) for i=1:3) == ones(2, 3)
  @test unbatch(ones(2, 3)) == [ones(2) for i=1:3]
end

@testset "Param remapping" begin
  ls(dims...) = reshape(collect(Float32, 1:prod(dims)), dims...) # accepts dims in reverse order to Dense
  dl(nin, nout, bias) = Dense(ls(nout, nin), bias(nout))
  dm(bias) = Chain(
    dl(3, 5, bias),
    dl(5, 4, bias),
    dl(4, 3, bias)
  )

  nobias(n) = false
  testdense(m, bt) = @testset "Check layer $i" for (i, (l1, l2)) in enumerate(zip(m, dm(bt)))
    @test l1.weight == l2.weight
    @test l1.bias == l2.bias
    @test_skip typeof(l1.bias) === typeof(l2.bias)
  end

  @testset "destructure" begin
    @testset "Bias type $bt" for bt in (zeros, nobias)
      m = dm(bt)
      p, re = Flux.destructure(m)
      testdense(re(p), bt)
    end

    @testset "restructure in gradient" begin
      x = rand(Float32, 3, 1)
      m = dm(zeros)
      ∇m = gradient(m -> sum(m(x)), m)[1]
      p, re = Flux.destructure(m)
      ∇p = gradient(θ -> sum(re(θ)(x)), p)[1]
      @test ∇p ≈ Flux.destructure(∇m)[1]
    end
  end
end

@testset "Train and test mode" begin
  mutable struct DummyLayer
    testing::Bool
  end
  Flux.testmode!(m::DummyLayer, testing=true) = (m.testing = testing; m)

  c = Chain(DummyLayer(true))
  testmode!(c)
  @test c[1].testing
  trainmode!(c)
  @test !c[1].testing
end

@testset "modules" begin
  m1 = Conv((2,3), 4=>5; pad=6, stride=7)
  m2 = LayerNorm(8)
  m3 = m2.diag
  m4 = SkipConnection(m1, +)
  m5 =  Chain(m4, m2)
  modules = Flux.modules(m5)
  # Depth-first descent
  @test length(modules) == 6
  @test modules[1] === m5
  @test modules[3] === m4
  @test modules[4] === m1
  @test modules[5] === m2
  @test modules[6] === m3

  mod_par = Flux.modules(Parallel(Flux.Bilinear((2,2) => 2,cbrt), Dense(2=>2,abs), Dense(2=>2,abs2)))
  @test length(mod_par) == 5

  mod_rnn = Flux.modules(Chain(Dense(2=>3), BatchNorm(3), LSTM(3=>4)))
  @test length(mod_rnn) == 6
  @test mod_rnn[end] isa Flux.LSTMCell

  mod_skip = Flux.modules(Chain(SkipConnection(
                                  Conv((2,3), 4=>5; pad=6, stride=7),
                                  +),
                                LayerNorm(8)))
  @test length(mod_skip) == 6
  @test mod_skip[end] isa Flux.Scale
end

@testset "Patience triggers" begin
  @testset "patience" begin
    trigger = Flux.patience(() -> true, 3)

    @test trigger() == false
    @test trigger() == false
    @test trigger() == true

    v = [false, true, false, true, true, true]
    trigger = let v = v
      Flux.patience(i -> v[i], 3)
    end

    n_iter = 0
    for i in 1:length(v)
      trigger(i) && break
      n_iter += 1
    end

    @test n_iter == 5
  end

  @testset "early stopping" begin
    @testset "decreasing score" begin
      es = Flux.early_stopping(identity, 10)

      n_iter = 0
      while n_iter < 99
        es(-n_iter) && break
        n_iter += 1
      end

      @test n_iter == 99  # every iter improves
    end

    @testset "increasing score" begin
      es = Flux.early_stopping(identity, 10; distance=(best_score, score) -> score - best_score, init_score=-Inf)

      n_iter = 0
      while n_iter < 99
        es(n_iter) && break
        n_iter += 1
      end

      @test n_iter == 99  # every iter improves
    end

    @testset "args & kwargs" begin
      es = Flux.early_stopping((x; y) -> x + y, 10)

      n_iter = 0
      while n_iter < 99
        es(-n_iter; y=-n_iter) && break
        n_iter += 1
      end

      @test n_iter == 99  # every iter improves
    end

    @testset "minimum distance" begin
      es = Flux.early_stopping(identity, 10; min_dist = 3)

      n_iter = 0
      while n_iter < 99
        es(-n_iter) && break
        n_iter += 4
      end

      @test n_iter == 100  # every iter improves by more than 3

      n_iter = 0
      while n_iter < 99
        es(-n_iter) && break
        n_iter += 1
      end
      
      @test n_iter == 9  # first iteration improves by at least 3; next ones don't
    end

    @testset "constant score" begin
      # a score that stops changing is not an improvement
      es = Flux.early_stopping(identity, 3)
      @test findfirst(_ -> es(1.0), 1:100) == 4

      es = Flux.early_stopping(identity, 3)
      @test findfirst(es, [5.0, 4.0, 4.0, 4.0, 4.0, 4.0]) == 5

      es = Flux.early_stopping(identity, 3; min_dist = 3)
      @test findfirst(es, [0, -3, -6, -9, -12]) == 4  # improving by exactly min_dist counts
    end
  end

  @testset "plateau" begin
    f = let v = 10
      () -> v = v / abs(v) - v
    end

    trigger = Flux.plateau(f, 3, init_score=10, min_dist=18)

    n_iter = 0
    while n_iter < 99
      trigger() && break
      n_iter += 1
    end

    @test n_iter == 3

    # a constant score is a plateau, also with min_dist = 0
    trigger = Flux.plateau(identity, 3; min_dist = 0)
    @test findfirst(_ -> trigger(1.0), 1:100) == 4
  end
end

@testset "Shared parameters" begin
  mat = [1 2; 3 4.0]
  simple = ((nothing, mat, (3, mat, 4)))
  @test length(Flux.trainables(simple)) == 1
  
  oneadj = (nt = (m = mat, a = mat'))
  @test length(Flux.trainables(oneadj)) == 1  # needs Functors@0.3
  
  @test Flux.destructure(simple)[1] == Flux.destructure(oneadj)[1] == [1, 3, 2, 4]
end

@testset "Various destructure bugs" begin

  @testset "issue 1601" begin
    struct TwoDenses
        dense::Dense
        dense2::Dense
    end
    Flux.@layer TwoDenses

    function (m::TwoDenses)(x)
        out = m.dense(x)
    end

    model = TwoDenses(
        Dense(3 => 1),
        Dense(3 => 2)
    )
    p, re = Flux.destructure(model)

    x = [1., 2., 3.]
    y, back = Flux.Zygote.pullback((x, p) -> re(p)(x), x, p)

    dy = [4.]
    dx, dp = back(dy)
    @test length(p) == length(dp)
  end

  @testset "issue 1727" begin
    p, re = Flux.destructure(BatchNorm(3))  # 6 parameters, plus 6 non-trainable
    @test length(p) == 6

    x = rand(Float32, 3, 4)
    y, back = Flux.pullback(x, p) do x, p
      vec(re(p)(x))
    end
    @test_nowarn back(y)
    b = back(y)

    @test size(b[1]) == size(x)
    @test size(b[2]) == size(p)
  end

  @testset "issue 1767" begin
    struct Model{A}
        a::A
        b::A
    end
    Flux.@layer Model
    (m::Model)(x) = m.a(x) .+ m.b(x)

    d = Dense(1 => 1)
    x = rand(Float32, 1, 1)

    # Sharing the parameters
    model = Model(d, d)

    # Works
    g1 = Flux.gradient(m -> sum(m(x)), model)[1]

    p, re = Flux.destructure(model)
    # Fails
    g2 = Flux.gradient(p -> sum(re(p)(x)), p)[1]

    @test g2 ≈ vcat(g1.a.weight + g1.b.weight, g1.a.bias + g1.b.bias)
  end

  @testset "issue 1826" begin
    struct Split{T}  # taken from: https://fluxml.ai/Flux.jl/stable/models/advanced/#Multiple-outputs:-a-custom-Split-layer
        paths::T
    end
    Split(paths...) = Split(paths)
    (m::Split)(x::AbstractArray) = map(f -> f(x), m.paths)

    n_input, n_batch, n_shared = 5, 13, 11
    n_outputs = [3, 7]

    data = rand(Float32, n_input, n_batch)
    model = Chain(
        Dense(n_input => n_shared),
        Split(Dense(n_shared => n_outputs[1]), Dense(n_shared => n_outputs[2]))
    )

    pvec, re = Flux.destructure(model)
    loss(x, idx, pv) = sum(abs2, re(pv)(x)[idx])  # loss wrt `idx`th output term

    g = ForwardDiff.gradient(pv -> loss(data, 1, pv), pvec)
    @test g ≈ gradient(pv -> loss(data, 1, pv), pvec)[1]
  end
end

# make sure rng_from_array is non_differentiable
@testset "rng_from_array" begin
  m(x) = (rand(Flux.rng_from_array(x)) * x)[1]
  gradient(m, ones(2))
end
