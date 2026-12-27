
@testset "DataLoader" begin
    X = reshape([1:10;], (2, 5))
    Y = [1:5;]

    d = DataLoader(X, batchsize=2)
    # @inferred first(d)
    batches = collect(d)
    # @test eltype(batches) == eltype(d) == typeof(X)
    @test eltype(batches) == typeof(X)
    @test length(batches) == 3
    @test batches[1] == X[:,1:2]
    @test batches[2] == X[:,3:4]
    @test batches[3] == X[:,5:5]

    d_cpu = d |> cpu  # does nothing but shouldn't error
    @test first(d_cpu) == X[:,1:2]
    @test length(d_cpu) == 3

    d = DataLoader(X, batchsize=2, partial=false)
    # @inferred first(d)
    batches = collect(d)
    # @test eltype(batches) == eltype(d) == typeof(X)
    @test eltype(batches) == typeof(X)
    @test length(batches) == 2
    @test batches[1] == X[:,1:2]
    @test batches[2] == X[:,3:4]

    d = DataLoader((X,), batchsize=2, partial=false)
    # @inferred first(d)
    batches = collect(d)
    # @test eltype(batches) == eltype(d) == Tuple{typeof(X)}
    @test eltype(batches) == Tuple{typeof(X)}
    @test length(batches) == 2
    @test batches[1] == (X[:,1:2],)
    @test batches[2] == (X[:,3:4],)

    d = DataLoader((X, Y), batchsize=2)
    # @inferred first(d)
    batches = collect(d)
    # @test eltype(batches) == eltype(d) == Tuple{typeof(X), typeof(Y)}
    @test eltype(batches) == Tuple{typeof(X), typeof(Y)}
    @test length(batches) == 3
    @test length(batches[1]) == 2
    @test length(batches[2]) == 2
    @test length(batches[3]) == 2
    @test batches[1][1] == X[:,1:2]
    @test batches[1][2] == Y[1:2]
    @test batches[2][1] == X[:,3:4]
    @test batches[2][2] == Y[3:4]
    @test batches[3][1] == X[:,5:5]
    @test batches[3][2] == Y[5:5]

    # test with NamedTuple
    d = DataLoader((x=X, y=Y), batchsize=2)
    # @inferred first(d)
    batches = collect(d)
    # @test eltype(batches) == eltype(d) == NamedTuple{(:x, :y), Tuple{typeof(X), typeof(Y)}}
    @test eltype(batches) ==  NamedTuple{(:x, :y), Tuple{typeof(X), typeof(Y)}}
    @test length(batches) == 3
    @test length(batches[1]) == 2
    @test length(batches[2]) == 2
    @test length(batches[3]) == 2
    @test batches[1][1] == batches[1].x == X[:,1:2]
    @test batches[1][2] == batches[1].y == Y[1:2]
    @test batches[2][1] == batches[2].x == X[:,3:4]
    @test batches[2][2] == batches[2].y == Y[3:4]
    @test batches[3][1] == batches[3].x == X[:,5:5]
    @test batches[3][2] == batches[3].y == Y[5:5]

    # Don't mutate state https://github.com/FluxML/Flux.jl/issues/1227
    d = DataLoader([1:10;], shuffle=true)
    cd = collect(zip(d, d))
    # skip the first since it used to be different also before fixing the bug
    @test [cd[i][1] for i=2:10] != [cd[i][2] for i=2:10] 
    
    # test interaction with `train!`
    θ = ones(2)
    X = zeros(2, 10)
    loss(θ, x) = sum((x .- θ).^2)
    d  = DataLoader(X)
    opt_state = Flux.setup(Descent(0.1), θ)
    Flux.train!(loss, θ, ncycle(d, 10), opt_state)
    @test norm(θ) < 1e-4

    # test interaction with `train!`
    θ = zeros(2)
    X = ones(2, 10)
    Y = fill(2, 10)
    loss(θ, x, y) = sum((y - x'*θ).^2)
    d  = DataLoader((X, Y))
    opt_state = Flux.setup(Descent(0.1), θ)
    Flux.train!(loss, θ, ncycle(d, 10), opt_state)
    @test norm(θ .- 1) < 1e-10

    # specify the rng
    d = map(identity, DataLoader(X, batchsize=2; shuffle=true, rng=Random.seed!(Random.default_rng(), 5)))
end

struct _CustomObsContainer
    xs::Matrix{Float32}
end
MLUtils.numobs(d::_CustomObsContainer) = size(d.xs, 2)
MLUtils.getobs(d::_CustomObsContainer, i) = d.xs[:, i]

@testset "DistributedDataContainer indexing" begin
    v = Float32.(1:6)
    X = reshape(Float32.(1:18), 3, 6)
    Y = collect(1:6)
    idxs = [2, 4, 6]

    @testset "Vector" begin
        ddc = Flux.DistributedUtils.DistributedDataContainer(v, idxs)
        @test length(ddc) == MLUtils.numobs(ddc) == 3
        for i in (1, 1:2, [1, 3], :)
            @test ddc[i] == MLUtils.getobs(ddc, i) == v[idxs[i]]
        end
    end

    @testset "Matrix" begin
        ddc = Flux.DistributedUtils.DistributedDataContainer(X, idxs)
        @test length(ddc) == MLUtils.numobs(ddc) == 3
        for i in (1, 1:2, [1, 3], :)
            @test ddc[i] == MLUtils.getobs(ddc, i) == X[:, idxs[i]]
        end
    end

    @testset "Tuple" begin
        ddc = Flux.DistributedUtils.DistributedDataContainer((X, Y), idxs)
        @test length(ddc) == MLUtils.numobs(ddc) == 3
        for i in (1, 2, 1:2, [1, 3], :)
            @test ddc[i] == MLUtils.getobs(ddc, i) == (X[:, idxs[i]], Y[idxs[i]])
        end
    end

    @testset "NamedTuple" begin
        ddc = Flux.DistributedUtils.DistributedDataContainer((x = X, y = Y), idxs)
        @test length(ddc) == MLUtils.numobs(ddc) == 3
        for i in (1, 2, 1:2, [1, 3], :)
            @test ddc[i] == MLUtils.getobs(ddc, i) == (x = X[:, idxs[i]], y = Y[idxs[i]])
        end
    end

    @testset "Custom MLUtils container" begin
        ddc = Flux.DistributedUtils.DistributedDataContainer(_CustomObsContainer(X), idxs)
        @test length(ddc) == MLUtils.numobs(ddc) == 3
        for i in (1, 1:2, [1, 3], :)
            @test ddc[i] == MLUtils.getobs(ddc, i) == X[:, idxs[i]]
        end
    end
end
