module MacroTest
  using Flux: @layer

  struct Duo{T,S}; x::T; y::S; end
  @layer Duo

  struct Trio; a; b; c end
  # @layer Trio trainable=(a,b) test=(c) # should be (c,) but it lets you forget
  @layer Trio trainable=(a,b)  # defining a method for test is made an error, for now

  struct TwoThirds; a; b; c; end
end

@testset "@layer macro" begin
  @test !isdefined(MacroTest, :Flux)  # That's why the module, to check scope

  m2 = MacroTest.Duo(Dense(2=>2), Chain(Flux.Scale(2), Dropout(0.2)))

  @test Functors.children(m2) isa NamedTuple{(:x, :y)}
  @test length(Optimisers.destructure(m2)[1]) == 10

  m3 = MacroTest.Trio([1.0], [2.0], [3.0])

  @test Functors.children(m3) isa NamedTuple{(:a, :b, :c)}
  @test fmap(zero, m3) isa MacroTest.Trio

  @test Optimisers.trainable(m3) isa NamedTuple{(:a, :b)}
  @test Optimisers.destructure(m3)[1] == [1, 2]

  # @test MacroTest.test(m3) == (c = [3.0],)  # removed, for now
  
  m23 = MacroTest.TwoThirds([1 2], [3 4], [5 6])
  # Check that we can use the macro with a qualified type name, outside the defining module:
  Flux.@layer MacroTest.TwoThirds trainable=(:a)  # documented as (a,c) but allow quotes

  m23re = Functors.functor(m23)[2]((a = [10 20], b = [3 4], c = [50 60]))
  @test m23re isa MacroTest.TwoThirds

  function namedtuple(x::T) where T
    F = fieldnames(T)
    NamedTuple{F}(map(sy -> getfield(x, sy), F))
  end

  @test namedtuple(m23re) == (a = [10 20], b = [3 4], c = [50 60])

  @test Optimisers.trainable(m23) == (a = [1 2],)

  @test_throws LoadError @eval Flux.@layer :zzz MacroTest.TwoThirds
  @test_throws LoadError @eval Flux.@layer MacroTest.TwoThirds chidren=(a, b)

  @testset "empty struct" begin
    struct EmptyStruct end
    Flux.@layer EmptyStruct
    em = EmptyStruct()
    # @layer overrides isleaf to false, so fmap decomposes instead of recursing
    @test Functors.isleaf(em) == false
    @test Flux.f16(em) === em
    @test Flux.f32(em) === em
    @test Flux.f64(em) === em
    @test Flux.cpu(em) === em
    @test Flux.gpu(em) === em
  end

  @testset "Duplicated forwarding of keyword arguments (#2930)" begin
    attn = Attention(8; nheads = 2)
    x = randn(Float32, 8, 4, 2)
    dup = Flux.EnzymeCore.Duplicated(attn, deepcopy(attn))
    @test dup(x) == attn(x)
    @test dup(x; is_causal = true) == attn(x; is_causal = true)
    mask = trues(4, 4, 2, 2)
    mask[4, :, :, :] .= false
    @test dup(x; mask) == attn(x; mask)
    @test_throws ErrorException Zygote.gradient(m -> sum(m(x; is_causal = true)), dup)

    struct KwLayer2930{D}
      d::D
    end
    Flux.@layer KwLayer2930
    (m::KwLayer2930)(x; scale = 1.0f0, offset = 0.0f0) = m.d(x) .* scale .+ offset

    kwm = KwLayer2930(Dense(4 => 3))
    xk = randn(Float32, 4, 2)
    dupk = Flux.EnzymeCore.Duplicated(kwm, deepcopy(kwm))
    @test dupk(xk) == kwm(xk)
    @test dupk(xk; scale = 2.0f0, offset = -1.0f0) == kwm(xk; scale = 2.0f0, offset = -1.0f0)
    @test_throws ErrorException Zygote.gradient(m -> sum(m(xk; scale = 2.0f0)), dupk)
  end
end

