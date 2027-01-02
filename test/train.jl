
function train_enzyme!(fn, model, args...; kwargs...)
  Flux.train!(fn, Enzyme.Duplicated(model, Enzyme.make_zero(model)), args...; kwargs...)
end

for (trainfn!, name) in ((Flux.train!, "Zygote"), (train_enzyme!, "Enzyme"))

  if name == "Enzyme" && !FLUX_TEST_ENZYME
    continue
  end

  @testset "Flux.train! with $name" begin
    Random.seed!(84)
    w = randn(10, 10)
    w2 = randn(10, 10)  # NB outside the inner @testset, else it will be exactly == w, as the RNG seed is reset.
    @testset for rule in [AdamW(), AdaGrad(0.1), AdaMax(), AdaDelta(0.9), AMSGrad(),
                          NAdam(), RAdam(), Descent(0.1), Adam(), OAdam(), AdaBelief(),
                          Nesterov(), RMSProp(), Momentum()]

      loss(m, x) = Flux.Losses.mse(w*x, m.weight*x .+ m.bias)
      model = (weight=copy(w2), bias=zeros(10), ignore=nothing)
      @test loss(model, rand(10, 10)) > 1

      opt = Flux.setup(rule, model)
      trainfn!(loss, model, ((rand(10),) for _ in 1: 10^5), opt)
      @test loss(model, rand(10, 10)) < 0.01
    end
  end
end

for (trainfn!, name) in ((Flux.train!, "Zygote"), (train_enzyme!, "Enzyme"))
  if name == "Enzyme" && !FLUX_TEST_ENZYME
    continue
  end

  @testset "Flux.train! features with $name" begin
    @testset "Stop on NaN" begin
      m1 = Dense(1 => 1)
      m1.weight .= 0
      CNT = Ref(0)
      @test_throws DomainError trainfn!(m1, tuple.(1:100), Descent(0.1)) do m, i
        CNT[] += 1
        (i == 51 ? NaN32 : 1f0) * sum(m([1f0]))
      end
      @test CNT[] == 51  # stopped early
      @test m1.weight[1] ≈ -5  # did not corrupt weights
    end

    @testset "non-tuple data" begin
      w = randn(10, 10)
      w2 = randn(10, 10)
      loss(m, x) = Flux.Losses.mse(w*x, m.weight*x .+ m.bias)
      model = (weight=copy(w2), bias=zeros(10))
      opt = Flux.setup(AdamW(), model)
      trainfn!(loss, model, (rand(10) for _ in 1: 10^5), opt)
      @test loss(model, rand(10, 10)) < 0.01
    end

    @testset "callbacks give helpful error" begin
      m1 = Dense(1 => 1)
      cb = () -> println("this should not be printed")
      @test_throws ErrorException trainfn!((args...,) -> 1, m1, [(1,2)], Descent(0.1); cb)
    end
  end
end

for name in ("Zygote", "Enzyme")
  if name == "Enzyme" && !FLUX_TEST_ENZYME
    continue
  end

  # For Enzyme the model is passed to `trainstep!` wrapped in a `Duplicated` (whose `.val` is the
  # same object as `model`, so `model` is still what gets mutated in place); for Zygote it's passed
  # as-is.
  wrap = name == "Enzyme" ? (m -> Enzyme.Duplicated(m, Enzyme.make_zero(m))) : identity

  @testset "Flux.trainstep! with $name" begin
    @testset "trainstep! returns the loss and updates in place" begin
      model = Dense(3 => 2, tanh)
      x, y = randn(Float32, 3, 5), randn(Float32, 2, 5)
      loss(m, x, y) = Flux.mse(m(x), y)

      wm = wrap(model)
      opt = Flux.setup(Momentum(0.1), wm)
      l0 = loss(model, x, y)
      w0 = copy(model.weight)
      vel0 = copy(opt.weight.state)   # Momentum velocity, initially zero

      l = Flux.trainstep!(loss, wm, (x, y), opt)

      @test l isa Real && isfinite(l)
      @test l ≈ l0                          # loss is measured *before* the update
      @test !(model.weight ≈ w0)            # model mutated in place
      @test !(opt.weight.state ≈ vel0)      # optimiser state mutated in place
    end

    @testset "trainstep_withgradient! also returns the gradient" begin
      model = Dense(3 => 2, tanh)
      x, y = randn(Float32, 3, 5), randn(Float32, 2, 5)
      loss(m, x, y) = Flux.mse(m(x), y)

      wm = wrap(model)
      opt = Flux.setup(Momentum(0.1), wm)
      l0 = loss(model, x, y)
      w0 = copy(model.weight)

      l, g = Flux.trainstep_withgradient!(loss, wm, (x, y), opt)

      @test l isa Real && isfinite(l)
      @test l ≈ l0                          # loss is measured *before* the update
      @test g.weight isa AbstractArray && size(g.weight) == size(model.weight)
      @test !(model.weight ≈ w0)            # model still mutated in place
    end

    @testset "repeated steps converge" begin
      Random.seed!(84)
      w = randn(10, 10)
      loss(m, x) = Flux.Losses.mse(w*x, m.weight*x .+ m.bias)
      model = (weight=randn(10, 10), bias=zeros(10), ignore=nothing)
      @test loss(model, rand(10, 10)) > 1

      wm = wrap(model)
      opt = Flux.setup(Adam(0.05), wm)
      for _ in 1:2000
        Flux.trainstep!(loss, wm, (rand(10, 32),), opt)
      end
      @test loss(model, rand(10, 10)) < 0.01
    end

    @testset "non-finite loss skips the update" begin
      model = Dense(1 => 1)
      model.weight .= 0
      model.bias .= 0
      wm = wrap(model)
      opt = Flux.setup(Descent(0.1), wm)

      l = Flux.trainstep!((m, i) -> NaN32 * sum(m([1f0])), wm, (1,), opt)
      @test !isfinite(l)
      @test model.weight ≈ [0f0;;]   # update skipped, model left uncorrupted
      @test model.bias ≈ [0f0]
    end

    @testset "auxiliary loss outputs" begin
      x, y = randn(Float32, 3, 5), randn(Float32, 2, 5)
      mse(m, x, y) = Flux.mse(m(x), y)
      tuploss(m, x, y) = (Flux.mse(m(x), y), m(x))               # aux: a Tuple with an array
      ntloss(m, x, y)  = (loss=Flux.mse(m(x), y), pred=m(x))     # aux: a NamedTuple

      # Aux is returned verbatim, and differentiating `first∘loss` leaves the update identical to the
      # plain scalar-loss run (aux does not perturb the gradient).
      base = Dense(3 => 2, tanh)
      l0, pred0 = Flux.mse(base(x), y), base(x)                  # pre-update loss and prediction
      for auxfn in (tuploss, ntloss)
        model = deepcopy(base); ref = deepcopy(base)
        wm, wref = wrap(model), wrap(ref)
        opt  = Flux.setup(Momentum(0.1), wm)
        optr = Flux.setup(Momentum(0.1), wref)

        v = Flux.trainstep!(auxfn, wm, (x, y), opt)
        Flux.trainstep!(mse, wref, (x, y), optr)                # same step, scalar loss

        @test v isa Union{Tuple, NamedTuple}                    # full value returned
        @test first(v) ≈ l0                                     # scalar loss, measured pre-update
        @test v[2] ≈ pred0                                      # aux is the pre-update prediction
        @test model.weight ≈ ref.weight                        # identical update to the scalar run
      end

      # trainstep_withgradient! returns ((loss, aux...), grad)
      model = deepcopy(base); wm = wrap(model)
      opt = Flux.setup(Momentum(0.1), wm)
      v, g = Flux.trainstep_withgradient!(ntloss, wm, (x, y), opt)
      @test v.loss ≈ l0
      @test v.pred ≈ pred0
      @test g.weight isa AbstractArray && size(g.weight) == size(model.weight)
    end
  end
end

@testset "Flux.train! is a loop over Flux.trainstep!" begin
  Random.seed!(123)
  data = [(randn(Float32, 3, 5), randn(Float32, 2, 5)) for _ in 1:20]
  loss(m, x, y) = Flux.mse(m(x), y)

  m1 = Dense(3 => 2, tanh)
  m2 = deepcopy(m1)
  o1 = Flux.setup(Adam(0.05), m1)
  o2 = Flux.setup(Adam(0.05), m2)

  Flux.train!(loss, m1, data, o1)
  for (x, y) in data
    Flux.trainstep!(loss, m2, (x, y), o2)
  end

  @test m1.weight ≈ m2.weight
  @test m1.bias ≈ m2.bias
end

const FAKE_USED_MEMORY = Ref(0)
Flux.Train._used_memory(::Type{Val{:fake}}) = FAKE_USED_MEMORY[]

@testset "Flux.train! keeps the mode of frozen sub-layers" begin
  struct FrozenEncoder{E,H}
    encoder::E
    head::H
  end
  (m::FrozenEncoder)(x) = m.head(m.encoder(x))
  Flux.@layer FrozenEncoder trainable=(head,)

  m = FrozenEncoder(Chain(Dense(4 => 4), BatchNorm(4), Dropout(0.5)), Chain(BatchNorm(4), Dropout(0.5), Dense(4 => 1)))
  testmode!(m)
  data = [(randn(Float32, 4, 8), randn(Float32, 1, 8)) for _ in 1:3]
  Flux.train!((m, x, y) -> Flux.mse(m(x), y), m, data, Flux.setup(Adam(), m))

  @test m.encoder[2].active === m.encoder[3].active === false
  @test iszero(m.encoder[2].μ)
  @test m.head[1].active === m.head[2].active === true
  @test !iszero(m.head[1].μ)
end

@testset "paced GC" begin
  T = Flux.Train
  gpu = Flux.CUDADevice   # the pacer only looks at the device type, so no GPU is needed
  newtypes() = (gensym(),)   # as if a step had new argument types, and compiled
  seen = newtypes()
  T._new_step_types!(seen)

  @testset "full GC after a step with new types" begin
    # (`Base.gc_num().full_sweep` sometimes misses a `GC.gc(true)`, so it can't tell which GC ran.)
    fixed = T.FixedGCPacer(3)
    types = newtypes()
    n = T.GC_COUNT[]
    T.maybe_gc!(fixed, 0.0, types)   # collects on its first step only because the types are new
    @test T.GC_COUNT[] == n + 1
    T.maybe_gc!(fixed, 0.0, types)   # no longer new
    @test T.GC_COUNT[] == n + 1

    # The full GC isn't timed: `t_gc` is the cost of an incremental one. Nor is the step, which
    # mostly compiled.
    auto = T.AutoGCPacer()
    T.maybe_gc!(auto, 10.0, newtypes())
    @test auto.t_gc == 0
    @test auto.t_step == 0
    T.maybe_gc!(auto, 1e-3, seen)
    @test auto.t_gc > 0
    @test auto.t_step == 1e-3

    # `train!` records the types of its steps.
    m = Dense(2 => 1)
    opt = Flux.setup(Descent(0.1), m)
    loss(m, x) = sum(m(x))
    x = rand(Float32, 2, 3)
    Flux.train!(loss, m, [(x,)], opt)
    @test T._step_types(loss, AutoZygote(), m, (x,), opt) in T.STEP_TYPES
  end

  @testset "`:auto` collects when the garbage takes too much device memory" begin
    auto = T.AutoGCPacer(Val{:fake})
    auto.t_step, auto.t_gc, auto.interval = 1e-4, 1.0, 1000   # by time alone, no GC for long
    function collects(used)
      FAKE_USED_MEMORY[] = used
      n = T.GC_COUNT[]
      T.maybe_gc!(auto, 1e-4, seen)
      return T.GC_COUNT[] > n
    end
    G = T.GC_GARBAGE
    @test !collects(5G)   # the first step sets the reference
    @test !collects(6G - 1)
    @test collects(6G)
    @test !collects(6G)   # a new reference
    @test collects(7G)
    @test T._used_memory(Flux.CPUDevice) === nothing   # only the time counts there
  end

  @testset "a collection by any pacer restarts the count" begin
    a, b = T.FixedGCPacer(2), T.FixedGCPacer(2)
    T.maybe_gc!(b, 0.0, seen)
    T.maybe_gc!(a, 0.0, seen)
    T.maybe_gc!(a, 0.0, seen)   # collects
    n = T.GC_COUNT[]
    T.maybe_gc!(b, 0.0, seen)   # b's first step since then
    @test T.GC_COUNT[] == n
    T.maybe_gc!(b, 0.0, seen)
    @test T.GC_COUNT[] == n + 1
  end

  @testset "a pacer per model" begin
    w1, w2 = rand(2), rand(2)   # stand for the first parameters of two models
    pacer1 = T._step_pacer(w1, gpu, :auto)
    @test pacer1 isa T.AutoGCPacer
    @test pacer1.devtype === gpu
    @test T._step_pacer(w1, gpu, :auto) === pacer1
    @test T._step_pacer(w2, gpu, :auto) !== pacer1
    @test T._step_pacer(w1, gpu, 3) isa T.FixedGCPacer
    @test T._step_pacer(w1, gpu, 0) isa T.NoGCPacer
    @test_throws ArgumentError T._step_pacer(w1, gpu, :never)

    @test T._step_pacer(w1, Flux.CPUDevice, :auto) isa T.AutoGCPacer
    @test T._step_pacer(w1, Flux.ReactantDevice, :auto) isa T.NoGCPacer
    @test T._step_pacer(w1, Nothing, :auto) isa T.NoGCPacer   # a model with no arrays
    @test T._step_pacer(1:2, gpu, :auto) isa T.NoGCPacer      # can't identify its model
    cache = Flux.Train.GPUArrays.AllocCache()
    @test Flux.Train.GPUArrays.@cached(cache, T._step_pacer(w1, gpu, :auto)) isa T.NoGCPacer

    # The entries of freed models are pruned.
    empty!(T.STEP_PACERS)
    T._step_pacer(w1, gpu, :auto)
    foreach(_ -> T._step_pacer(rand(2), gpu, :auto), 1:3)
    GC.gc(true)
    T._prune_step_pacers!()
    # `<= 2` because a reference to the last array may linger on the stack.
    @test length(T.STEP_PACERS) <= 2
    @test any(e -> e[1].value === w1, values(T.STEP_PACERS))
  end

  @testset "trainstep! and train! share the model's pacer" begin
    m = Dense(2 => 1)
    opt = Flux.setup(Descent(0.1), m)
    loss(m, x) = sum(m(x))
    x = rand(Float32, 2, 3)
    Flux.trainstep!(loss, m, (x,), opt)
    pacer = T.STEP_PACERS[objectid(m.weight)][2]
    @test pacer isa T.AutoGCPacer
    Flux.train!(loss, m, [(x,)], opt)
    @test T.STEP_PACERS[objectid(m.weight)][2] === pacer
    Flux.trainstep_withgradient!(loss, m, x, opt; gc_interval = 2)
    @test T.STEP_PACERS[objectid(m.weight)][2] isa T.FixedGCPacer
    @test_throws ArgumentError Flux.trainstep!(loss, m, (x,), opt; gc_interval = :never)
    @test_throws ArgumentError Flux.trainstep_withgradient!(loss, m, (x,), opt; gc_interval = :never)
  end
end

@testset "Flux.update! features" begin
  m = Chain(Dense(2=>3, tanh), Dense(3=>1), only)
  x = rand(Float32, 2)
  y1 = m(x)  # before

  # Explicit gradient
  gs = Zygote.gradient(marg -> marg(x), m)
  @test gs isa Tuple
  @test_throws ErrorException Flux.update!(Flux.Adam(), m, gs)  # friendly
  @test_throws ErrorException Flux.update!(Flux.Adam(), m, gs[1])  # friendly
  s = Flux.setup(Adam(), m)
  @info "ignore this warning, just testing an upgrade path:"
  Flux.update!(s, m, gs)  # Chain + Tuple can be unambiguously sorted out
  y2 = m(x)
  @test y2 < y1
  Flux.update!(s, m, gs[1])  # finally, this is the correct thing
  y3 = m(x)
  @test y3 < y2

  # Also check that if you import the new Adam, then Flux.setup does still work!
  s2 = Flux.setup(Optimisers.Adam(), m)
  Flux.update!(s2, m, gs[1])
  y4 = m(x)
  @test y4 < y3
end

for (trainfn!, name) in ((Flux.train!, "Zygote"), (train_enzyme!, "Enzyme"))

  if name == "Enzyme" && !FLUX_TEST_ENZYME
    continue
  end
  
  @testset "L2 regularisation with $name" begin
    # New docs claim an exact equivalent. It's a bit long to put the example in there,
    # but perhaps the tests should contain it.

    model = Dense(3 => 2, tanh);
    init_weight = copy(model.weight);
    data = [(randn(Float32, 3,5), randn(Float32, 2,5)) for _ in 1:10];

    # Take 1: explicitly add a penalty in the loss function
    opt = Flux.setup(Adam(0.1), model)
    trainfn!(model, data, opt) do m, x, y
      err = Flux.mse(m(x), y)
      l2 = sum(abs2, m.weight)/2 + sum(abs2, m.bias)/2
      err + 0.33 * l2
    end
    diff1 = model.weight .- init_weight

    # Take 2: the same, but with Optimisers.trainables. 
    model.weight .= init_weight
    model.bias .= 0
    pen2(x::AbstractArray) = sum(abs2, x)/2
    opt = Flux.setup(Adam(0.1), model)

    trainfn!(model, data, opt) do m, x, y
      err = Flux.mse(m(x), y)
      l2 = sum(pen2, Flux.trainables(m))
      err + 0.33 * l2
    end
    

    diff2 = model.weight .- init_weight
    @test diff1 ≈ diff2

    # Take 3: using WeightDecay instead. Need the /2 above, to match exactly.
    model.weight .= init_weight
    model.bias .= 0
    decay_opt = Flux.setup(OptimiserChain(WeightDecay(0.33), Adam(0.1)), model);
    trainfn!(model, data, decay_opt) do m, x, y
      Flux.mse(m(x), y)
    end
    diff3 = model.weight .- init_weight
    @test diff1 ≈ diff3
  end
end

@testset "Flux.setup bugs" begin
  # https://github.com/FluxML/Flux.jl/issues/2144
  @test Flux.setup(Flux.Adam(), Embedding(3 => 1)).weight isa Optimisers.Leaf
  
  @test Flux.setup(Flux.ClipGrad(1), Dense(2 => 3)).weight.rule isa Optimisers.ClipGrad
  @test Flux.setup(Flux.ClipNorm(1), Dense(2 => 3)).weight.rule isa Optimisers.ClipNorm
end

@testset "Flux.setup(f, model)" begin
  model = Chain(Dense(2 => 3, tanh), Dense(3 => 1))
  seen = Dict()
  opt = Flux.setup(model) do kp, x
    seen[kp] = size(x)
    kp[end] == :weight ? Momentum(0.1) : Descent(0.2)
  end
  @test seen == Dict(Flux.KeyPath(:layers, i, s) => size(getfield(model.layers[i], s))
                     for i in 1:2, s in (:weight, :bias))
  @test opt.layers[1].weight.rule isa Momentum
  @test opt.layers[2].bias.rule isa Descent

  m = Dense(2 => 1; init = ones)
  opt = Flux.setup(m) do kp, x
    ndims(x) == 1 ? Descent(0.2) : Descent(0.1)
  end
  Flux.update!(opt, m, (weight = ones(1, 2), bias = ones(1), σ = nothing))
  @test m.weight ≈ [0.9 0.9]
  @test m.bias ≈ [-0.2]

  @test Flux.setup((kp, x) -> Adam(), Flux.EnzymeCore.Duplicated(m, deepcopy(m))).weight.rule isa Adam
  @test_throws "must be fully mutable" Flux.setup((kp, x) -> Adam(), (w = 1.0:3.0,))
end

@testset "Flux.setup warns on 16-bit parameters without MixedPrecision" begin
  for lowprec in (f16, bf16)
    m = lowprec(Dense(2 => 1))
    @test_logs (:warn, r"KeyPath\(:weight,\).*Matrix\{.*\}.*`Adam`.*MixedPrecision") Flux.setup(Adam(), m)
    @test_logs (:warn, r"KeyPath\(:bias,\).*Vector\{.*\}.*`Descent`") Flux.setup(m) do kp, x
      kp == Flux.KeyPath(:weight) ? MixedPrecision(Adam()) : Descent()
    end
    @test_logs Flux.setup(MixedPrecision(Adam()), m)
    @test_logs Flux.setup((kp, x) -> MixedPrecision(Adam()), m)
    @test_logs Flux.setup(Adam(), f32(m))
  end
end
