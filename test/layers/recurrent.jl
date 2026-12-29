function cell_loss1(r, x, state)
    for x_t in x
        _, state = r(x_t, state)
    end
    return mean(state[1])
end

function cell_loss2(r, x, state)
    y = [r(x_t, state)[1] for x_t in x]
    return sum(mean, y)
end

function cell_loss3(r, x, state)
    y = []
    for x_t in x
        y_t, state = r(x_t, state)
        y = [y..., y_t]
    end
    return sum(mean, y)
end

function cell_loss4(r, x, state)
    y = []
    for x_t in x
        y_t, state = r(x_t, state)
        y = vcat(y, [y_t])
    end
    y = stack(y, dims=2) # [D, L] or [D, L, B]
    return mean(y.^2)
end


@testset "RNNCell" begin
    
    r = RNNCell(3 => 5)
    @test length(Flux.trainables(r)) == 3
    # An input sequence of length 6 and batch size 4.
    x = [rand(Float32, 3, 4) for _ in 1:6]

    # Initial State is a single vector
    h = randn(Float32, 5)
    test_gradients(r, x, h, loss=cell_loss1) # for loop
    test_gradients(r, x, h, loss=cell_loss2) # comprehension
    test_gradients(r, x, h, loss=cell_loss3) # splat
    test_gradients(r, x, h, loss=cell_loss4) # vcat and stack

    # initial states are zero
    @test Flux.initialstates(r) ≈ zeros(Float32, 5)

    # no initial state same as zero initial state
    out, state = r(x[1])
    @test out === state
    @test out ≈ r(x[1], zeros(Float32, 5))[1]

    # Now initial state has a batch dimension.
    h = randn(Float32, 5, 4)
    test_gradients(r, x, h, loss=cell_loss4)

    # The input sequence has no batch dimension.
    x = [rand(Float32, 3) for _ in 1:6]
    h = randn(Float32, 5)
    test_gradients(r, x, h, loss=cell_loss4)

    
    # No Bias 
    r = RNNCell(3 => 5, bias=false)
    @test length(Flux.trainables(r)) == 2
    test_gradients(r, x, h, loss=cell_loss4)
end

@testset "RNN" begin
    struct ModelRNN
        rnn::RNN
        h0::AbstractVector
    end

    Flux.@layer ModelRNN

    (m::ModelRNN)(x) = m.rnn(x, m.h0)

    model = ModelRNN(RNN(2 => 4), zeros(Float32, 4))
    
    x = rand(Float32, 2, 3, 1)
    y = model(x)
    @test y isa Array{Float32, 3}
    @test size(y) == (4, 3, 1)
    test_gradients(model, x)

    rnn = model.rnn
    # initial states are zero
    @test Flux.initialstates(rnn) ≈ zeros(Float32, 4)
    
    # no initial state same as zero initial state
    @test rnn(x) ≈ rnn(x, zeros(Float32, 4))

    x = rand(Float32, 2, 3)
    y = model(x)
    @test y isa Array{Float32, 2}
    @test size(y) == (4, 3)
    test_gradients(model, x)

    # testing return state
    model = ModelRNN(RNN(2 => 4; return_state = true), zeros(Float32, 4))
    x = rand(Float32, 2, 3, 1)
    y, last_state = model(x)
    @test y isa Array{Float32, 3}
    @test size(y) == (4, 3, 1)

    @test last_state isa Matrix{Float32}
    @test size(last_state) == (4, 1)
end

@testset "LSTMCell" begin

    cell = LSTMCell(3 => 5)
    @test length(Flux.trainables(cell)) == 3
    x = [rand(Float32, 3, 4) for _ in 1:6]
    h = zeros(Float32, 5, 4)
    c = zeros(Float32, 5, 4)
    out, state = cell(x[1], (h, c))
    hnew, cnew = state
    @test out === hnew
    @test hnew isa Matrix{Float32}
    @test cnew isa Matrix{Float32}
    @test size(hnew) == (5, 4)
    @test size(cnew) == (5, 4)
    test_gradients(cell, x[1], (h, c), loss = (m, x, hc) -> mean(m(x, hc)[1]))
    test_gradients(cell, x, (h, c), loss = cell_loss4)

    # initial states are zero
    h0, c0 = Flux.initialstates(cell)
    @test h0 ≈ zeros(Float32, 5)
    @test c0 ≈ zeros(Float32, 5)

    # no initial state same as zero initial state
    _, (hnew1, cnew1) = cell(x[1])
    _, (hnew2, cnew2) = cell(x[1], (zeros(Float32, 5), zeros(Float32, 5)))
    @test hnew1 ≈ hnew2
    @test cnew1 ≈ cnew2

    # no bias
    cell = LSTMCell(3 => 5, bias=false)
    @test length(Flux.trainables(cell)) == 2
end

@testset "LSTM" begin
    struct ModelLSTM
        lstm::LSTM
        h0::AbstractVector
        c0::AbstractVector
    end

    Flux.@layer ModelLSTM

    (m::ModelLSTM)(x) = m.lstm(x, (m.h0, m.c0))

    model = ModelLSTM(LSTM(2 => 4), zeros(Float32, 4), zeros(Float32, 4))
    
    x = rand(Float32, 2, 3, 1)
    h = model(x)
    @test h isa Array{Float32, 3}
    @test size(h) == (4, 3, 1)
    test_gradients(model, x)

    x = rand(Float32, 2, 3)
    h = model(x)
    @test h isa Array{Float32, 2}
    @test size(h) == (4, 3)
    test_gradients(model, x, loss = (m, x) -> mean(m(x)[1]))

    # test default initial states
    lstm = model.lstm
    h = lstm(x)
    @test h isa Array{Float32, 2}
    @test size(h) == (4, 3)
    
    # initial states are zero
    h0, c0 = Flux.initialstates(lstm)
    @test h0 ≈ zeros(Float32, 4)
    @test c0 ≈ zeros(Float32, 4)

    # no initial state same as zero initial state
    h1 = lstm(x, (zeros(Float32, 4), zeros(Float32, 4)))
    @test h ≈ h1

    # testing return state
    model = ModelLSTM(LSTM(2 => 4; return_state = true), zeros(Float32, 4), zeros(Float32, 4))
    x = rand(Float32, 2, 3, 1)
    y, last_state = model(x)
    @test y isa Array{Float32, 3}
    @test size(y) == (4, 3, 1)

    @test last_state[1] isa Matrix{Float32}
    @test last_state[2] isa Matrix{Float32}
    @test size(last_state[1]) == (4, 1)
    @test size(last_state[2]) == (4, 1)
end

@testset "GRUCell" begin
    r = GRUCell(3 => 5)
    @test length(Flux.trainables(r)) == 3
    # An input sequence of length 6 and batch size 4.
    x = [rand(Float32, 3, 4) for _ in 1:6]

    # Initial State is a single vector
    h = randn(Float32, 5)
    out, state = r(x[1], h)
    @test out === state
    test_gradients(r, x, h; loss = cell_loss4)

    # initial states are zero
    @test Flux.initialstates(r) ≈ zeros(Float32, 5)

    # no initial state same as zero initial state
    @test r(x[1])[1] ≈ r(x[1], zeros(Float32, 5))[1]

    # Now initial state has a batch dimension.
    h = randn(Float32, 5, 4)
    test_gradients(r, x, h; loss = cell_loss4)

    # The input sequence has no batch dimension.
    x = [rand(Float32, 3) for _ in 1:6]
    h = randn(Float32, 5)
    test_gradients(r, x, h; loss = cell_loss4)

    # No Bias 
    r = GRUCell(3 => 5, bias=false)
    @test length(Flux.trainables(r)) == 2
end

@testset "GRU" begin
    struct ModelGRU
        gru::GRU
        h0::AbstractVector
    end

    Flux.@layer ModelGRU

    (m::ModelGRU)(x) = m.gru(x, m.h0)

    model = ModelGRU(GRU(2 => 4), zeros(Float32, 4))

    x = rand(Float32, 2, 3, 1)
    y = model(x)
    @test y isa Array{Float32, 3}
    @test size(y) == (4, 3, 1)
    test_gradients(model, x)

    
    gru = model.gru
    # initial states are zero
    @test Flux.initialstates(gru) ≈ zeros(Float32, 4)

    # no initial state same as zero initial state
    @test gru(x) ≈ gru(x, zeros(Float32, 4))
    
    # No Bias
    gru = GRU(2 => 4, bias=false)
    @test length(Flux.trainables(gru)) == 2
    test_gradients(gru, x)

    # testing return state
    model = ModelGRU(GRU(2 => 4; return_state = true), zeros(Float32, 4))
    x = rand(Float32, 2, 3, 1)
    y, last_state = model(x)
    @test y isa Array{Float32, 3}
    @test size(y) == (4, 3, 1)

    @test last_state isa Matrix{Float32}
    @test size(last_state) == (4, 1)
end

@testset "GRUv3Cell" begin 
    r = GRUv3Cell(3 => 5)
    @test length(Flux.trainables(r)) == 4
    x = rand(Float32, 3)

    # Initial State is a single vector
    h = randn(Float32, 5)
    out, state = r(x, h)
    @test out === state
    test_gradients(r, x, h, loss = (m, x, h) -> mean(m(x, h)[1]))

    # `Wh` holds only the reset and update gates, the candidate state uses `Wh_h̃` (#2806)
    @test size(r.Wh) == (10, 5)
    @test sum(length, Flux.trainables(r)) == 15 * 3 + 10 * 5 + 15 + 5 * 5
    Wir, Wiz, Wih = r.Wi[1:5, :], r.Wi[6:10, :], r.Wi[11:15, :]
    Whr, Whz = r.Wh[1:5, :], r.Wh[6:10, :]
    br, bz, bh = r.b[1:5], r.b[6:10], r.b[11:15]
    x, h = rand(Float32, 3, 4), randn(Float32, 5, 4)
    rg = sigmoid.(Wir * x .+ Whr * h .+ br)
    zg = sigmoid.(Wiz * x .+ Whz * h .+ bz)
    h̃ = tanh.(Wih * x .+ r.Wh_h̃ * (rg .* h) .+ bh)
    @test r(x, h)[1] ≈ (1 .- zg) .* h̃ .+ zg .* h

    # A state saved with the old layout, with `3out` rows in `Wh`, still loads (#2806)
    Wh3 = randn(Float32, 15, 5)
    old = GRUv3Cell(randn(Float32, 15, 3), Wh3, randn(Float32, 15), randn(Float32, 5, 5))
    new = Flux.loadmodel!(GRUv3Cell(3 => 5), Flux.state(old))
    @test new.Wh == Wh3[1:10, :]
    @test new.Wi == old.Wi && new.b == old.b && new.Wh_h̃ == old.Wh_h̃
    Whr, Whz = Wh3[1:5, :], Wh3[6:10, :]
    Wir, Wiz, Wih = old.Wi[1:5, :], old.Wi[6:10, :], old.Wi[11:15, :]
    br, bz, bh = old.b[1:5], old.b[6:10], old.b[11:15]
    rg = sigmoid.(Wir * x .+ Whr * h .+ br)
    zg = sigmoid.(Wiz * x .+ Whz * h .+ bz)
    h̃ = tanh.(Wih * x .+ old.Wh_h̃ * (rg .* h) .+ bh)
    @test new(x, h)[1] ≈ (1 .- zg) .* h̃ .+ zg .* h
    # also nested in a model, and real size mismatches still error
    oldm = Chain(Dense(2 => 3), GRUv3(old), Dense(5 => 2))
    newm = Flux.loadmodel!(Chain(Dense(2 => 3), GRUv3(3 => 5), Dense(5 => 2)), Flux.state(oldm))
    refcell = GRUv3Cell(old.Wi, Wh3[1:10, :], old.b, old.Wh_h̃)
    refm = Chain(oldm[1], GRUv3(refcell), oldm[3])
    xs = rand(Float32, 2, 6, 4)
    @test newm[2].cell.Wh == Wh3[1:10, :]
    @test newm(xs) == refm(xs)
    @test_throws DimensionMismatch Flux.loadmodel!(GRUv3Cell(3 => 5), Flux.state(GRUv3Cell(3 => 4)))
    @test_throws DimensionMismatch Flux.loadmodel!(GRUv3Cell(3 => 5),
        Flux.state(GRUv3Cell(randn(Float32, 15, 3), randn(Float32, 12, 5), randn(Float32, 15), randn(Float32, 5, 5))))

    # initial states are zero
    @test Flux.initialstates(r) ≈ zeros(Float32, 5)

    # no initial state same as zero initial state
    @test r(x)[1] ≈ r(x, zeros(Float32, 5))[1]

    # Now initial state has a batch dimension.
    h = randn(Float32, 5, 4)
    test_gradients(r, x, h, loss = (m, x, h) -> mean(m(x, h)[1]))

    # The input sequence has no batch dimension.
    x = rand(Float32, 3)
    h = randn(Float32, 5)
    test_gradients(r, x, h, loss = (m, x, h) -> mean(m(x, h)[1]))
end

@testset "GRUv3" begin
    struct ModelGRUv3
        gru::GRUv3
        h0::AbstractVector
    end

    Flux.@layer ModelGRUv3

    (m::ModelGRUv3)(x) = m.gru(x, m.h0)

    model = ModelGRUv3(GRUv3(2 => 4), zeros(Float32, 4))

    x = rand(Float32, 2, 3, 1)
    y = model(x)
    @test y isa Array{Float32, 3}
    @test size(y) == (4, 3, 1)
    test_gradients(model, x)

    gru = model.gru
    # initial states are zero
    @test Flux.initialstates(gru) ≈ zeros(Float32, 4)
    
    # no initial state same as zero initial state
    @test gru(x) ≈ gru(x, zeros(Float32, 4))

    # testing return state
    model = ModelGRUv3(GRUv3(2 => 4; return_state = true), zeros(Float32, 4))
    x = rand(Float32, 2, 3, 1)
    y, last_state = model(x)
    @test y isa Array{Float32, 3}
    @test size(y) == (4, 3, 1)

    @test last_state isa Matrix{Float32}
    @test size(last_state) == (4, 1)
end

@testset "Recurrence" begin
    x = rand(Float32, 2, 3, 4)
    for rnn in [RNN(2 => 3), LSTM(2 => 3), GRU(2 => 3), GRUv3(2 => 3)]
        cell = rnn.cell
        rec = Recurrence(cell)
        @test rec(x) ≈ rnn(x)
    end

    for rnn in [RNN(2 => 3; return_state = true), LSTM(2 => 3; return_state = true),
            GRU(2 => 3; return_state = true), GRUv3(2 => 3; return_state = true)]
        cell = rnn.cell
        rec = Recurrence(cell; return_state = true)
        @test rec(x)[1] ≈ rnn(x)[1]
        if !(typeof(rnn) <: LSTM)
            @test rec(x)[2] ≈ rnn(x)[2]
        else
            @test rec(x)[2][1] ≈ rnn(x)[2][1]
            @test rec(x)[2][2] ≈ rnn(x)[2][2]
        end
    end

    @testset "Functors.functor preserves return_state" begin
        for cell in [RNNCell(2 => 3), LSTMCell(2 => 3), GRUCell(2 => 3), GRUv3Cell(2 => 3)]
            for return_state in (false, true)
                rec = Recurrence(cell; return_state)

                ps1, re1 = Functors.functor(rec)
                @test re1(ps1) isa Recurrence{return_state}
                ps2, re2 = Functors.functor(typeof(rec), rec)
                @test re2(ps2) isa Recurrence{return_state}

                rec_fmap = Functors.fmap(identity, rec)
                @test rec_fmap isa Recurrence{return_state}

                rec64 = f64(rec)
                @test rec64 isa Recurrence{return_state}
                @test f32(rec64) isa Recurrence{return_state}
                out64 = rec64(Float64.(x))
                if return_state
                    @test out64 isa Tuple
                    @test size(out64[1]) == (3, 3, 4)
                else
                    @test out64 isa Array{Float64, 3}
                    @test size(out64) == (3, 3, 4)
                end

                flat, re = Flux.destructure(rec)
                @test re(flat) isa Recurrence{return_state}
            end

            rec = Recurrence(cell; return_state = true)
            opt = Flux.setup(Adam(), rec)
            grad = Flux.gradient(m -> sum(first(m(x))), rec)[1]
            _, rec_upd = Flux.update!(opt, rec, grad)
            @test rec_upd isa Recurrence{true}
            y_upd, state_upd = rec_upd(x)
            @test size(y_upd) == (3, 3, 4)
        end
    end
end

@testset "sequence of length 0" begin
    # https://github.com/FluxML/Flux.jl/issues/2822
    for rnn in [RNN(2 => 3), LSTM(2 => 3), GRU(2 => 3), GRUv3(2 => 3)]
        @test size(rnn(rand(Float32, 2, 0))) == (3, 0)
        y = @inferred rnn(rand(Float32, 2, 0, 4))
        @test y isa Array{Float32, 3} && size(y) == (3, 0, 4)
        @test size(Recurrence(rnn.cell)(rand(Float32, 2, 0, 4))) == (3, 0, 4)

        # return_state=true with default vector state must infer concrete types (batched & unbatched, Float32 & Float64)
        rnn_s = Recurrence(rnn.cell; return_state = true)
        y3, st3 = @inferred rnn_s(rand(Float32, 2, 0, 4))
        @test size(y3) == (3, 0, 4)
        @test (st3 isa Tuple ? all(s -> s isa Matrix{Float32} && size(s) == (3, 4), st3) : st3 isa Matrix{Float32} && size(st3) == (3, 4))
        @inferred rnn_s(rand(Float32, 2, 3, 4))
        @inferred rnn_s(rand(Float64, 2, 0, 4))
        @inferred rnn_s(rand(Float64, 2, 0))
    end

    # the state values are returned unchanged
    h = rand(Float32, 3, 4)
    y, h2 = RNN(2 => 3; return_state = true)(rand(Float32, 2, 0, 4), h)
    @test size(y) == (3, 0, 4) && h2 == h
    hc = (rand(Float32, 3, 4), rand(Float32, 3, 4))
    y, hc2 = LSTM(2 => 3; return_state = true)(rand(Float32, 2, 0, 4), hc)
    @test size(y) == (3, 0, 4) && hc2 == hc

    # nothing flows back through the empty output, the state passes straight through
    x = rand(Float32, 2, 0, 4)
    m = RNN(2 => 3; return_state = true)
    @test Zygote.gradient(h -> sum(m(x, h)[2]), h)[1] == ones(Float32, 3, 4)
    @test Zygote.gradient(h -> sum(m(x, h)[2]), rand(Float32, 3))[1] == fill(4f0, 3)
    gm, gx = Zygote.gradient((m, x) -> sum(m(x)[1]), m, x)
    @test gx === nothing
    @test gm === nothing || all(isnothing, Functors.fleaves(gm))

    # the output is made from sizes, without calling the cell
    @test Flux.cell_outputsize(LSTMCell(2 => 3), (2, 4), Flux.initialstates(LSTMCell(2 => 3))) == (3, 4)
    @test Flux.cell_outputsize(GRUCell(2 => 3), (2,), zeros(Float32, 3)) == (3,)
    @test RNN(2 => 3)(rand(2, 0, 4)) isa Array{Float64, 3}  # like a nonempty Float64 input

    # a custom cell is never called on empty input, leaves caller's state alone, and can override cell_outputsize
    calls = Ref(0)
    struct CountingTwiceCell{C}
        cell::C
        calls::Base.RefValue{Int}
    end
    function (m::CountingTwiceCell)(x, state)
        m.calls[] += 1
        state .= 1  # mutates the state, as some custom cells do
        y, state = m.cell(x, state)
        return vcat(y, y), state
    end
    Flux.cell_outputsize(m::CountingTwiceCell, xsize, state) =
        (2, 1) .* Flux.cell_outputsize(m.cell, xsize, state)
    rec = Recurrence(CountingTwiceCell(RNNCell(2 => 3), calls))
    h0 = copy(h)
    @test size(rec(rand(Float32, 2, 0, 4), h)) == (6, 0, 4)
    @test calls[] == 0 && h == h0
    @test size(rec(rand(Float32, 2, 2, 4), copy(h))) == (6, 2, 4)
    @test calls[] == 2

    # a state the default can't read asks for a method
    struct OpaqueCell end
    (::OpaqueCell)(x, state) = x, state
    @test_throws ArgumentError Recurrence(OpaqueCell())(rand(Float32, 2, 0), :s)
    @test size(Recurrence(OpaqueCell())(rand(Float32, 2, 3), :s)) == (2, 3)
end

@testset "type stability" begin
    for rnn in [RNN(2 => 3), LSTM(2 => 3), GRU(2 => 3), GRUv3(2 => 3)]
        @inferred rnn.cell(rand(Float32, 2, 4))
        @inferred rnn.cell(rand(Float32, 2))
        @inferred rnn(rand(Float32, 2, 5, 4))
        @inferred rnn(rand(Float32, 2, 5))
        @inferred Recurrence(rnn.cell)(rand(Float32, 2, 5, 4))
    end
end

@testset "NNlib.scan integration (#2876)" begin
    @test !isdefined(Flux, :scan)
    x2 = randn(Float32, 2, 3)
    x3 = randn(Float32, 2, 3, 4)
    x_single = randn(Float32, 2, 1, 4)
    x_empty = randn(Float32, 2, 0, 4)

    for (rnn, rnn_state) in [
        (RNN(2 => 3), RNN(2 => 3; return_state = true)),
        (LSTM(2 => 3), LSTM(2 => 3; return_state = true)),
        (GRU(2 => 3), GRU(2 => 3; return_state = true)),
        (GRUv3(2 => 3), GRUv3(2 => 3; return_state = true)),
        (Recurrence(RNNCell(2 => 3)), Recurrence(RNNCell(2 => 3); return_state = true)),
    ]
        st0 = Flux.initialstates(rnn)
        ci = only(Base.code_lowered(rnn, Tuple{typeof(x3), typeof(st0)}))
        @test any(stmt -> occursin("scan", string(stmt)), ci.code)

        @test rnn(x2) ≈ first(NNlib.scan(rnn.cell, x2, st0; dims = 2))
        @test rnn(x3) ≈ first(NNlib.scan(rnn.cell, x3, st0; dims = 2))

        y_rs, st_rs = rnn_state(x3, st0)
        y_nn, st_nn = NNlib.scan(rnn_state.cell, x3, st0; dims = 2)
        @test y_rs ≈ y_nn
        if st_rs isa Tuple
            @test all(a ≈ b for (a, b) in zip(st_rs, st_nn))
        else
            @test st_rs ≈ st_nn
        end

        @test size(rnn(x_single)) == (3, 1, 4)
        @test size(rnn(x_empty)) == (3, 0, 4)  # empty sequences are handled by Flux, see #2822
    end
end
