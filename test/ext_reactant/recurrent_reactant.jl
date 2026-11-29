struct TupleStateTestCell{I, H}
    Wi::I
    Wh::H
end

Flux.@layer TupleStateTestCell

Flux.initialstates(cell::TupleStateTestCell) =
    (zero.(cell.Wh[:, 1]), zero.(cell.Wh[:, 1]))

function (cell::TupleStateTestCell)(x::AbstractVecOrMat, (h, c))
    h_new = tanh.(cell.Wi * x .+ cell.Wh * h)
    c_new = tanh.(c .+ h_new)
    return h_new, (h_new, c_new)
end

_recurrent_state_loss(state::AbstractArray) = sum(abs2, state)
_recurrent_state_loss(state::Tuple) = sum(_recurrent_state_loss, state)

_recurrent_state_isapprox(a::AbstractArray, b::AbstractArray) = isapprox(a, b; rtol = 1e-4, atol = 1e-5)
_recurrent_state_isapprox(a::Tuple, b::Tuple) =
    length(a) == length(b) && all(_recurrent_state_isapprox(x, y) for (x, y) in zip(a, b))

function recurrent_return_state_loss(model, x, state)
    y, final_state = model(x, state)
    return sum(abs2, y) + _recurrent_state_loss(final_state)
end

_recurrent_host_state(state::AbstractArray) = Array(state)
_recurrent_host_state(state::Tuple) = map(_recurrent_host_state, state)

_apply_recurrent(model, x, state) = model(x, state)

@testset "Reactant traced recurrent scan" begin
    @testset "HLO contains a loop, without growing concatenations" begin
        cell = RNNCell(4 => 8)
        x = Reactant.to_rarray(randn(Float32, 4, 50))
        state = Reactant.to_rarray(randn(Float32, 8))
        hlo = sprint(show, Reactant.@code_hlo Flux.scan(cell, x, state))
        @test occursin("stablehlo.while", hlo)
        @test !occursin("stablehlo.concatenate", hlo)
    end

    @testset "single-step and empty sequences" begin
        cell = RNNCell(2 => 3)
        state = Reactant.to_rarray(zeros(Float32, 3))
        x = Reactant.to_rarray(ones(Float32, 2, 1))
        compiled = Reactant.@compile Flux.scan(cell, x, state)
        output, _ = compiled(cell, x, state)
        @test size(output) == (3, 1)

        empty_x = Reactant.to_rarray(zeros(Float32, 2, 0))
        @test_throws BoundsError Reactant.@compile Flux.scan(cell, empty_x, state)
    end

    @testset "initial-state preservation" begin
        model = LSTM(4 => 3; return_state = true)
        x = randn(Float32, 4, 5, 2)
        state = (randn(Float32, 3, 2), randn(Float32, 3, 2))
        expected_y, expected_state = model(x, state)
        model_re, x_re, state_re = (model, x, state) |> MLDataDevices.reactant_device(force = true)
        initial_state_before = _recurrent_host_state(state_re)
        forward = reactant_full_precision(() -> Reactant.@compile _apply_recurrent(model_re, x_re, state_re))
        actual_y, actual_state = forward(model_re, x_re, state_re)
        @test Array(actual_y) ≈ expected_y rtol=1e-4 atol=1e-5
        @test _recurrent_state_isapprox(_recurrent_host_state(actual_state), expected_state)
        @test _recurrent_host_state(state_re) == initial_state_before
    end

    @testset "return_state forward and gradients" begin
        x = randn(Float32, 4, 5, 2)
        kws = (; loss = recurrent_return_state_loss)
        test_reactant_gradients([
            (RNN(4 => 3; return_state = true), (x, randn(Float32, 3, 2)), "RNN", kws),
            (LSTM(4 => 3; return_state = true), (x, (randn(Float32, 3, 2), randn(Float32, 3, 2))), "LSTM", kws),
            (GRU(4 => 3; return_state = true), (x, randn(Float32, 3, 2)), "GRU", kws),
            (Recurrence(TupleStateTestCell(randn(Float32, 3, 4), randn(Float32, 3, 3)); return_state = true),
             (x, (randn(Float32, 3, 2), randn(Float32, 3, 2))), "custom tuple state", kws),
        ])
    end
end
