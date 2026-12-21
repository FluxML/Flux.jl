@testset "Normalization" begin
    include("../test_common/normalization.jl")
    normalization_testsuite(Flux.gpu_device(force=true))
    # One spatial element per channel would corrupt the running variance (issue #2868).
    @test_throws ArgumentError gpu(trainmode!(InstanceNorm(3; track_stats=true)))(gpu(rand(Float32, 1, 1, 3, 4)))
end
