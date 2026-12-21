
@testset "layer printing" begin # 2-arg show, defined with layes

  @test repr(Dense(2,3)) == "Dense(2 => 3)"
  @test repr(Chain(Dense(2,3))) == "Chain(Dense(2 => 3))"
  @test repr(Chain(lay=Dense(2,3))) == "Chain(lay = Dense(2 => 3))"

end
@testset "nested model printing" begin # 3-arg show, defined in show.jl

  # Dense -- has parameter count, but not when inside a matrix:

  toplevel_dense = repr("text/plain", Dense(2,3))
  @test occursin("Dense(2 => 3)", toplevel_dense)
  @test occursin("# 9 parameters", toplevel_dense)

  @test Meta.isexpr(Meta.parse(toplevel_dense), :call)  # comment is ignored

  vector_dense = repr("text/plain", [Dense(2,3), Dense(2,3)])
  @test occursin("Dense(2 => 3)", vector_dense)
  @test occursin("# 9 parameters", vector_dense)

  matrix_dense = repr("text/plain", fill(Dense(2,3), 3, 3))
  @test occursin("Dense(2 => 3)", matrix_dense)
  @test !occursin("# 9 parameters", matrix_dense)

  tuple_dense = repr("text/plain", tuple(Dense(2,3)))
  @test occursin("Dense(2 => 3)", tuple_dense)
  @test !occursin("# 9 parameters", tuple_dense)

  # Chain -- gets split over lines at top level only

  toplevel_chain = repr("text/plain", Chain(Dense(2,3)))
  @test occursin("Chain(\n  Dense(2 => 3)", toplevel_chain)
  @test occursin("# 9 parameters", toplevel_chain)
  @test !occursin("# Total:", toplevel_chain)

  vector_chain = repr("text/plain", [Chain(Dense(2,3)), Chain(Dense(2,3))])
  @test occursin("Chain(Dense(2 => 3))", vector_chain)
  @test occursin("# 9 parameters", vector_chain)
  @test !occursin("# Total:", vector_chain)

  matrix_chain = repr("text/plain", fill(Chain(Dense(2,3)), 3,3))
  @test occursin("Chain(Dense(2 => 3))", matrix_chain)
  @test !occursin("# 9 parameters", matrix_chain)
  @test !occursin("# Total:", matrix_chain)

  # ... and only long enough chains get a total at the end:

  longchain = Chain(Dense(2 => 3), Dense(3 => 4), Dense(4 => 5), softmax)

  toplevel_longchain = repr("text/plain", longchain)
  @test occursin("Chain(\n  Dense(2 => 3)", toplevel_longchain)
  @test occursin("# 9 parameters", toplevel_longchain)
  @test occursin("# Total: 6 arrays, 50 parameters", toplevel_longchain)

  vector_longchain = repr("text/plain", [longchain, longchain]) # pretty ugly in reality
  @test occursin("Chain(Dense(2 => 3)", vector_longchain)
  @test occursin("# 50 parameters", vector_longchain)
  @test !occursin("# 9 parameters", vector_longchain)
  @test !occursin("# Total:", vector_longchain)

  matrix_longchain = repr("text/plain", fill(longchain, 3,3))
  @test occursin("Chain(Dense(2 => 3)", matrix_longchain)
  @test !occursin("# 9 parameters", matrix_longchain)
  @test !occursin("# Total:", matrix_longchain)

  @test Meta.isexpr(Meta.parse(toplevel_longchain), :call)  # comments are ignored
  @test Meta.parse(toplevel_longchain).args[1] == :Chain

  # Functors@0.3 marks transposed matrices non-leaf, shouldn't affect printing:
  adjoint_chain = repr("text/plain", Chain([Dense([1 2; 3 4]')]))
  @test occursin("Dense(2 => 2)", adjoint_chain)
  @test occursin("Chain(", adjoint_chain)
  @test occursin("[", adjoint_chain)

  # New printing of arrays, and Fix1
  fix_chain = repr("text/plain", Chain(Base.Fix1(*, rand32(22,33)), softmax))
  @test occursin("Fix1(", fix_chain)
  @test occursin("22×33 Matrix{Float32}", fix_chain)
end

@testset "shared parameters in model summaries" begin
  d = Dense(10 => 10)
  model = Chain(Embedding(10 => 10), d, d)
  @test occursin("# Total: 3 arrays, 210 parameters", repr("text/plain", model))
  @test !occursin("plus", repr("text/plain", [model]))

  # Distinct layers with tied weights but separate biases.
  w = rand32(3, 4)
  tied = Chain(Dense(w), Dense(w'))
  @test occursin("# Total: 3 arrays, 19 parameters", repr("text/plain", tied))
  untied = Chain(Dense(w), Dense(copy(w)'))
  @test occursin("# Total: 4 arrays, 31 parameters", repr("text/plain", untied))

  # Count the running mean and variance once, even when the layer is reused.
  bn = BatchNorm(3)
  stateful = repr("text/plain", Chain(Dense(3 => 3), bn, bn))
  @test occursin("# Total: 4 trainable arrays, 18 parameters", stateful)
  @test occursin("# plus 2 non-trainable, 6 parameters", stateful)
end

# Bug when no children, https://github.com/FluxML/Flux.jl/issues/2208
struct NoFields end
Flux.@layer NoFields

@testset "show with no fields" begin
  str = repr("text/plain", Chain(Dense(1=>1), Dense(1=>1), NoFields()))
  @test occursin("4 arrays, 4 parameters", str)
end

# @layer :named shows fieldnames in expanded output
struct NamedContainer; inner; extra; end
Flux.@layer :named NamedContainer

@testset "named layer printing" begin
  # Custom type with :named
  nc = NamedContainer(Dense(2, 3), Dense(3, 4))
  str = repr("text/plain", nc)
  @test occursin("inner = Dense(2 => 3)", str)
  @test occursin("extra = Dense(3 => 4)", str)


end
