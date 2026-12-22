##### SymmetryRotations: which rotations are kept, and that they are eigenvectors of the MFTIterator Jacobian with eigenvalue 1

##### The Néel cell of SquareHubbard with the on-site orders `mats` on both sites, optionally in a field h along z
function SpinHubbard(mats ; interaction = nothing, h::Float64 = 0.0) :: TBMFTModel
    base    =   SquareHubbard(; kSize = 6)
    UC      =   base.model.uc
    foreach(field -> field[3] = h, UC.fields)
    orders  =   Param{2, Float64}[]
    for site in 1:2, (a, mat) in enumerate(mats)
        p   =   Param(1.0, 2)
        AddAnisotropicBond!(p, UC, site, site, [0, 0], mat, 0.0, "S$a on $site")
        push!(orders, p)
    end
    H       =   Hamiltonian(UC, base.model.bz)
    DiagonalizeHamiltonian!(H)
    M       =   Model(UC, base.model.bz, H ; T = 0.1, filling = 0.5, stat = -1)
    return TBMFTModel(M, orders, interaction === nothing ? base.Interactions : [interaction(base.Interactions[1])])
end
RotationRank(D) = count(>(1e-8), svdvals(D))

@testset "SymmetryRotations" begin
    neel    =   [0.4, 0.3, 0.5, 1.0, -0.4, -0.3, -0.5, 1.0]         ##### (Sx, Sy, Sz, n) on each site
    mft     =   SpinHubbard(SpinVec)
    sc      =   SolveMFT!(mft, neel ; max_iter = 300, tol = 1e-10)
    v       =   sc.VIns[end]
    D       =   SymmetryRotations(mft)(v)
    @test sc.Status.converged && norm(v[1:3]) > 0.1
    @test size(D) == (8, 3)                                         ##### SU(2): three rotations, two move a collinear state
    @test RotationRank(D) == 2
    J       =   Jacobian(MFTIterator, v ; F_args = (mft,))
    @test J * D ≈ D atol = 1e-4
    @test SymmetryRotations(mft)([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]) == zeros(8, 3)     ##### the paramagnet keeps them all
    @test Stability(MFTIterator, v ; F_args = (mft,)) ≈ 1 atol = 1e-3                          ##### the Goldstone mode ...
    @test Stability(MFTIterator, v ; F_args = (mft,), null_directions = SymmetryRotations(mft)) < 0.99      ##### ... taken out
    @test maximum(sort(real.(eigvals(J)))[1:6]) ≈ Stability(MFTIterator, v ; F_args = (mft,), null_directions = SymmetryRotations(mft)) atol = 1e-3

    ##### broken by a field, by the order parameters kept, by the decomposition (Fock alone of n_up n_dn)
    @test size(SymmetryRotations(SpinHubbard(SpinVec ; h = 0.3))(v), 2) == 1
    @test size(SymmetryRotations(SpinHubbard(SpinVec[3:4]))(v[[3, 4, 7, 8]]), 2) == 1
    @test size(SymmetryRotations(SpinHubbard(SpinVec[1:2]))(v[[1, 2, 5, 6]]), 2) == 1
    @test size(SymmetryRotations(SpinHubbard(SpinVec ; interaction = U -> U => IntraQuarticToFock))(v), 2) == 1
end
