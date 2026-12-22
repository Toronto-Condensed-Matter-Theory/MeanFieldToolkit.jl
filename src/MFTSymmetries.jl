module MFTSymmetries
    export SymmetryRotations

    using TightBindingToolkit, LinearAlgebra, SparseArrays, Tullio

    using ..MeanFieldToolkit.TBMFT: TBMFTModel
    using ..MeanFieldToolkit.MFTDecompose: IntraQuarticToHopping


    ##### U_abcd c†_a c_b c†_c c_d under the local rotation c -> exp(iθX) c, to first order in θ (up to a factor i)
    function RotateQuartic(U::Array{ComplexF64, 4}, X::Matrix{ComplexF64}) :: Array{ComplexF64, 4}
        @tullio dU[a, b, c, d]  :=  U[a, e, c, d] * X[e, b] - X[a, e] * U[e, b, c, d] + U[a, b, c, e] * X[e, d] - X[c, e] * U[a, b, e, d]
        return dU
    end

    ##### On a site only the Hartree-Fock kernel is fixed by the operator, not U itself (n_up n_dn has many tensors)
    HartreeFockKernel(U::Array{ComplexF64, 4}) = U .+ permutedims(U, (3, 4, 1, 2)) .- permutedims(U, (3, 2, 1, 4)) .- permutedims(U, (1, 4, 3, 2))


@doc """
```julia
SymmetryRotations(mft::TBMFTModel) --> Function
```
The continuous symmetries of the mean-field theory, as the `null_directions` of the saddle escape and of `Stability` in
[FixedPointToolkit](https://github.com/Toronto-Condensed-Matter-Theory/FixedPointToolkit.jl). A solution that breaks a
continuous symmetry can be rotated at no cost, so the Jacobian of [`MFTIterator`](@ref) has eigenvalues exactly 1 along these
rotations. The returned function takes the order parameters `v` to a matrix with one column per symmetry: the change of `v`
under that infinitesimal rotation (zero if the solution keeps the symmetry).

The rotations are the same local `exp(iθX)` on every site, with every Hermitian traceless `X` that
- commutes with the free hoppings and on-site fields,
- leaves every interaction invariant,
- takes the `HoppingOrders` into combinations of themselves (with only Sz as an order parameter, a rotation about x does not).

```julia
SolveMFT!(mft, Initial ; stall_window = 50, null_directions = SymmetryRotations(mft))
```
"""
    function SymmetryRotations(mft::TBMFTModel{T, R}) :: Function where {T, R}
        uc      =   mft.model.uc
        N       =   uc.localDim
        Xs      =   filter(X -> abs(tr(X)) < 1e-12, HermitianBasis(N))

        ##### the free Hamiltonian: hoppings (without the mean fields of an earlier iteration) and on-site fields
        free    =   Matrix{ComplexF64}[bond.mat for bond in uc.bonds if !startswith(bond.label, "MFT =>")]
        append!(free, [sum(field .* uc.OnSiteMats) for field in uc.fields])
        free    =   unique([M ./ norm(M) for M in free if norm(M) > 0])
        quartic =   unique([(f === IntraQuarticToHopping ? HartreeFockKernel : identity)(ComplexF64.(bond.mat))
                            for (p, f) in zip(mft.Interactions, mft.MFTDecomposition) for bond in p.unitBonds])

        ##### the order parameters as columns over (matrix element, bond), and G = Σ v_k M_k on each bond: δG = i [G, transpose(X)]
        bonds   =   Dict{Any, Int64}()
        foreach(b -> get!(bonds, (b.base, b.target, b.offset), length(bonds) + 1), b for p in mft.HoppingOrders for b in p.unitBonds)
        Orders  =   spzeros(ComplexF64, N^2 * length(bonds), length(mft.HoppingOrders))
        for (k, p) in enumerate(mft.HoppingOrders), b in p.unitBonds
            block   =   N^2 * (bonds[(b.base, b.target, b.offset)] - 1)
            Orders[block + 1 : block + N^2, k] .+=  vec(b.mat)
        end
        Dual    =   Diagonal(1 ./ vec(sum(abs2, Orders ; dims = 1))) * Orders'
        changes =   map(Xs) do X
            dG  =   kron(sparse(I, length(bonds), length(bonds)), sparse(im .* (kron(X, I(N)) .- kron(I(N), transpose(X))))) * Orders
            dv  =   Dual * dG
            dv  =   R <: Real ? real.(dv) : dv
            return dv, dG .- Orders * dv
        end

        ##### everything that must vanish is linear in X: the symmetries are the null space of its Gram matrix
        broken  =   [vcat([vec(M * X .- X * M) for M in free]..., [vec(RotateQuartic(U, X)) for U in quartic]..., ComplexF64[]) for X in Xs]
        Gram    =   [real(dot(broken[i], broken[j]) + dot(changes[i][2], changes[j][2])) for i in eachindex(Xs), j in eachindex(Xs)]
        E       =   eigen(Symmetric(Gram))
        kept    =   findall(<(1e-12 * max(1.0, maximum(E.values ; init = 0.0))), E.values)
        rotate  =   [sum(E.vectors[i, s] .* changes[i][1] for i in eachindex(Xs)) for s in kept]

        return v -> reduce(hcat, [Vector(dv * v) for dv in rotate] ; init = zeros(R, length(v), 0))
    end


end
