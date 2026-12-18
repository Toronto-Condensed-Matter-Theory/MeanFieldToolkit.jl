module BdGMFT

    export BdGMFTModel, GetMFTEnergy, GetMFTEntropy, GetMFTFreeEnergy

    using TightBindingToolkit, LinearAlgebra, Logging

    using ..MeanFieldToolkit.MFTBonds: GetBondCoorelation, GetBondDictionary
    using ..MeanFieldToolkit.MFTEnergies: GetMFTBondEnergies, BondMultiplicity, FermionEntropy
    using ..MeanFieldToolkit.MFTDecompose: ResolveDecompositions, IntraQuarticToHopping, InterQuarticToHopping, IntraQuarticToPairing, InterQuarticToPairing

    import ..MeanFieldToolkit.TBMFT: GetMFTEnergy, GetMFTEntropy, GetMFTFreeEnergy
    

@doc """
`BdGMFTModel{T, R, S}` is a data type representing a general mean-field simulation on a BdG model.

# Attributes
- `model                  ::  BdGModel`: The BdG model on which mean-field simulations are going to run, contains info about free hopping and pairing.
- `HoppingOrders          ::  Vector{Param{2, R}}`: a vector of hopping order parameters to decompose the interactions in during MFT.
- `PairingOrders          ::  Vector{Param{2, S}}`: a vector of pairing order parameters to decompose the interactions in during MFT.
- `HoppingInteractions    ::  Vector{Param{T, Float64}}`: the interactions decomposed into hoppings, with their `HoppingDecomposition`.
- `PairingInteractions    ::  Vector{Param{T, Float64}}`: the interactions decomposed into pairings, with their `PairingDecomposition`.
- `HoppingScaling         ::  Dict{String, Float64}`: relative scaling parameters for different hopping mean-field channels.
- `PairingScaling         ::  Dict{String, Float64}`: relative scaling parameters for different pairing mean-field channels.
- `HoppingLabels          ::  Dict{String, String}`: The labels of the different hopping mean-field channels.
- `PairingLabels          ::  Dict{String, String}`: The labels of the different pairing mean-field channels.

Initialize this structure using
```julia
BdGMFTModel(model::BdGModel, HoppingOrders::Vector{Param{2, R}}, PairingOrders::Vector{Param{2, S}} ; hopping::AbstractVector = [], pairing::AbstractVector = [], HoppingScaling, PairingScaling, HoppingLabels, PairingLabels)
```
An interaction listed in `hopping` is decomposed into hoppings ([`IntraQuarticToHopping`](@ref) on on-site bonds,
[`InterQuarticToHopping`](@ref) otherwise), one listed in `pairing` into pairings ([`IntraQuarticToPairing`](@ref),
[`InterQuarticToPairing`](@ref)); list it in both for both channels. An entry `Param => f` uses its own decomposition `f`.
Scalings default to 1 in every channel.
"""
    mutable struct BdGMFTModel{T, R, S}
        ##### The full BdG MFT Model
        model                   ::  BdGModel
        ##### Two vectors of Params tracking hopping and pairing order parameters.
        HoppingOrders           ::  Vector{Param{2, R}}
        PairingOrders           ::  Vector{Param{2, S}}
        ##### The interactions of each channel and their MFT decomposition functions
        HoppingInteractions     ::  Vector{Param{T, Float64}}
        HoppingDecomposition    ::  Vector{Function}
        PairingInteractions     ::  Vector{Param{T, Float64}}
        PairingDecomposition    ::  Vector{Function}
        ##### The MFT expectation value of the full interacting Hamiltonian
        MFTEnergy               ::  Vector{Float64}
        ##### The relative scaling b/w different MFT channels for hopping and pairing
        HoppingScaling          ::  Dict{String, Float64}
        PairingScaling          ::  Dict{String, Float64}
        ##### The user defined labels of the different MFT channels for hopping and pairing
        HoppingLabels           ::  Dict{String, String}
        PairingLabels           ::  Dict{String, String}
    end

    function BdGMFTModel(model::BdGModel, HoppingOrders::Vector{Param{2, R}}, PairingOrders::Vector{Param{2, S}} ; hopping::AbstractVector = Param{4, Float64}[], pairing::AbstractVector = Param{4, Float64}[], HoppingScaling::Dict{String, Float64} = Dict("ij" => 1.0, "ii" => 1.0, "jj" => 1.0), PairingScaling::Dict{String, Float64} = Dict("ij" => 1.0, "ii" => 1.0, "jj" => 1.0), HoppingLabels::Dict{String, String} = Dict("ij" => "Hopping", "ii" => "Hopping On-Site", "jj" => "Hopping On-Site"), PairingLabels::Dict{String, String} = Dict("ij" => "Pairing", "ii" => "Pairing On-Site", "jj" => "Pairing On-Site")) where {R <: Union{Float64, ComplexF64}, S <: Union{Float64, ComplexF64}}

        Hopping, HoppingDecomposition   =   ResolveDecompositions(hopping, IntraQuarticToHopping, InterQuarticToHopping)
        Pairing, PairingDecomposition   =   ResolveDecompositions(pairing, IntraQuarticToPairing, InterQuarticToPairing)

        return BdGMFTModel(model, HoppingOrders, PairingOrders, Hopping, HoppingDecomposition, Pairing, PairingDecomposition, Float64[], HoppingScaling, PairingScaling, HoppingLabels, PairingLabels)
    end


    ##### /// TODO: Add Free Hopping and pairing energies also
    ##### TODO: Test
@doc """
```julia
GetMFTEnergy(bdgMFT::BdGMFTModel{T, R}) --> Float64
```
Returns the total mean-field energy of the BdG model including decomposed interactions.

"""
    function GetMFTEnergy(bdgMFT::BdGMFTModel{T, R, S}) :: Float64 where {T, R, S}

        Energy             =   0.0
        HoppingLookup      =   Lookup(bdgMFT.model.uc_hop)
        PairingLookup      =   Lookup(bdgMFT.model.uc_pair)

        for BondKey in keys(HoppingLookup)

            G_ij        =   GetBondCoorelation(bdgMFT.model.Gr, BondKey..., bdgMFT.model.uc_hop, bdgMFT.model.bz)
            t_ij        =   HoppingLookup[BondKey]

            Energy      +=  BondMultiplicity(BondKey) * real(sum((t_ij .* G_ij)))
        end

        for BondKey in keys(PairingLookup)

            F_ij        =   GetBondCoorelation(bdgMFT.model.Fr, BondKey..., bdgMFT.model.uc_pair, bdgMFT.model.bz)
            p_ij        =   PairingLookup[BondKey]

            ##### every pairing term, on-site included, enters the Hamiltonian together with its Hermitian conjugate
            Energy      +=  2 * real(sum((p_ij .* F_ij)))
        end

        DC_Energy = 0.0
        HoppingOrderLookup =   Dict{Tuple, Matrix{ComplexF64}}(Lookup(bdgMFT.HoppingOrders))
        PairingOrderLookup =   Dict{Tuple, Matrix{ComplexF64}}(Lookup(bdgMFT.PairingOrders))

        ##### GetMFTBondEnergies returns the double-counting energy ½⟨V_MF⟩ directly; on-site pairing terms carry a Hermitian conjugate, so they are not halved.
        for (Interactions, Decompositions, OrderLookup, uc, scaling, onsite_weight) in
                ((bdgMFT.HoppingInteractions, bdgMFT.HoppingDecomposition, HoppingOrderLookup, bdgMFT.model.uc_hop, bdgMFT.HoppingScaling, 0.5),
                 (bdgMFT.PairingInteractions, bdgMFT.PairingDecomposition, PairingOrderLookup, bdgMFT.model.uc_pair, bdgMFT.PairingScaling, 1.0))
            for (i, Interaction) in enumerate(Interactions), (BondKey, U) in Lookup([Interaction])
                Expectations    =   GetBondDictionary(OrderLookup, BondKey, uc.localDim)
                DC_Energy       +=  GetMFTBondEnergies(Expectations, Decompositions[i](U, Expectations), uc ; scaling, onsite_weight)
            end
        end

        return real(Energy - DC_Energy) / length(bdgMFT.model.uc_hop.basis)
    end


@doc """
```julia
GetMFTEntropy(bdgMFT::BdGMFTModel) --> Float64
```
Returns the entropy per site (in units of k_B) of the Bogoliubov quasiparticles at the model's temperature.
The BdG spectrum (with μ already included) contains every quasiparticle twice, at ±E, so only the lower half is summed:
S = Σ_{k, n ≤ N/2} s(E_kn / T) / N_sites. Zero at `T = 0`.

"""
    function GetMFTEntropy(bdgMFT::BdGMFTModel) :: Float64
        M   =   bdgMFT.model
        @assert M.stat == -1 "GetMFTEntropy is implemented for fermions only."
        iszero(M.T) && return 0.0

        half    =   length(first(M.Ham.bands)) ÷ 2
        S       =   sum(sum(E -> FermionEntropy(E / M.T), bands[1:half]) for bands in M.Ham.bands)
        return S / (length(M.Ham.bands) * length(M.uc_hop.basis))
    end

    GetMFTFreeEnergy(bdgMFT::BdGMFTModel) :: Float64 = GetMFTEnergy(bdgMFT) - bdgMFT.model.T * GetMFTEntropy(bdgMFT)

end
