include("../test_common/gpu_train.jl")
gpu_trainstep_gc_testsuite(gpu_device(force=true))

@testset "trainstep! frees each step's arrays" begin
  model = Chain(Dense(256 => 1024, relu), Dense(1024 => 10)) |> gpu
  opt = Flux.setup(Adam(), model)
  x, y = CUDA.randn(Float32, 256, 512), CUDA.randn(Float32, 10, 512)
  loss(m, x, y) = Flux.mse(m(x), y)
  Flux.trainstep!(loss, model, (x, y), opt)

  GC.gc(true)
  step = CUDA.@allocated Flux.trainstep!(loss, model, (x, y), opt; gc_interval = 0)
  GC.gc(true)
  used = CUDA.used_memory()
  for _ in 1:20
    Flux.trainstep!(loss, model, (x, y), opt; gc_interval = 1)
  end
  @test CUDA.used_memory() - used < 3 * step

  # `:auto` collects when the garbage takes too much memory, even if the steps are too fast for a GC.
  T = Flux.Train
  Flux.trainstep!(loss, model, (x, y), opt)
  pacer = T.STEP_PACERS[objectid(model[1].weight)][2]
  pacer.t_step, pacer.t_gc, pacer.interval = 1e-4, 1.0, 1000
  n = T.GC_COUNT[]
  for _ in 1:cld(4 * T.GC_GARBAGE, step)
    pacer.t_step = 1e-4
    Flux.trainstep!(loss, model, (x, y), opt)
  end
  @test T.GC_COUNT[] > n
end

@testset "train! and trainstep! mark NVTX ranges" begin
  model = Dense(4 => 2) |> gpu
  opt = Flux.setup(Adam(), model)
  data = [(CUDA.randn(Float32, 4, 8), CUDA.randn(Float32, 2, 8))]
  loss(m, x, y) = Flux.mse(m(x), y)
  steps() = (Flux.train!(loss, model, data, opt; gc_interval = 1);
             Flux.trainstep_withgradient!(loss, model, data[1], opt; gc_interval = 0))
  steps()
  res = CUDA.@profile steps()
  names = Set(skipmissing(res.nvtx.name[isequal.(res.nvtx.domain, "Flux")]))
  @test names == Set(["data", "trainstep!", "trainstep_withgradient!", "forward", "backward",
                      "update", "incremental GC"])
end
