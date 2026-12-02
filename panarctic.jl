# Pan-Arctic coupled ocean–sea ice simulation (Oceananigans ocean + ClimaSeaIce, NumericalEarth coupling).
# JRA55 atmosphere, GLORYS initial state and open-boundary strips (built beforehand with prepare_boundaries.jl).
#
#   julia +1.13 --project=. panarctic.jl [config.toml]      (default: config.toml)

include("setup.jl")

include("jra55_read_fix.jl")   # workaround: JRA55 records that wrap around (NumericalEarth bug)

using Oceananigans.BoundaryConditions: ObliqueRadiation, TracerReservoir, GravityWaveRadiationBoundaryCondition, NormalFlowBoundaryCondition
using Oceananigans.Operators: Δzᶠᶜᶜ, Δzᶜᶠᶜ, intrinsic_vector
using Oceananigans.ImmersedBoundaries: immersed_peripheral_node, immersed_inactive_node
using Printf
using ClimaSeaIce: IncrementalRemapping

# Fill the halos of in-memory FieldTimeSeries on the calling task. Oceananigans fills them inside `asyncmap`, which on
# GPU can run before the data just written has landed, so two identical runs diverge (CliMA/Oceananigans.jl issue).
using Oceananigans.OutputReaders: InMemoryFTS, time_indices, MAX_FTS_TUPLE_SIZE
import Oceananigans.BoundaryConditions: fill_halo_regions!

function fill_halo_regions!(fts::InMemoryFTS)
    for indices in Iterators.partition(time_indices(fts), MAX_FTS_TUPLE_SIZE)
        fill_halo_regions!(Tuple(fts[n] for n in indices))
    end
    return nothing
end

include("albedo_formulations.jl")
include("boundary_data.jl")

# Switches (see config.toml); each defaults to the reference run.
switches        = get(config, "switches", Dict())
dynamics_on     = get(switches, "sea_ice_dynamics", true)  # false: dynamics = nothing
albedo_offset   = get(switches, "albedo_offset", 0.0)      # added to the ice and snow albedos
@info "Switches" dynamics_on albedo_offset

# ## GLORYS initial state: the whole region, for the start date only

# T and S need full inpainting: capped inpainting leaves gaps in deep basins (Baffin Bay overturning, #2).
initial_dates = start_date:Day(1):start_date
Tᵉˣᵗ = FieldTimeSeries(Metadata(:temperature;  dates = initial_dates, dataset, region, glorys_kw...), grid, time_indices_in_memory=1)
Sᵉˣᵗ = FieldTimeSeries(Metadata(:salinity;     dates = initial_dates, dataset, region, glorys_kw...), grid, time_indices_in_memory=1)
uᵉˣᵗ = FieldTimeSeries(Metadata(:u_velocity;   dates = initial_dates, dataset, region, glorys_kw...), grid, inpainting=100, time_indices_in_memory=1)
vᵉˣᵗ = FieldTimeSeries(Metadata(:v_velocity;   dates = initial_dates, dataset, region, glorys_kw...), grid, inpainting=100, time_indices_in_memory=1)
ηᵉˣᵗ = FieldTimeSeries(Metadata(:free_surface; dates = initial_dates, dataset, region, glorys_kw...), grid, inpainting=100, time_indices_in_memory=1)

# Rotate GLORYS velocities from east/north into the grid frame.

@inline grid_frame_u(i, j, k, grid, uₑ, vₑ) = intrinsic_vector(i, j, k, grid, uₑ, vₑ)[1]
@inline grid_frame_v(i, j, k, grid, uₑ, vₑ) = intrinsic_vector(i, j, k, grid, uₑ, vₑ)[2]

for n in eachindex(uᵉˣᵗ.times)
    uₙ, vₙ = uᵉˣᵗ[n], vᵉˣᵗ[n]
    uᵍ = compute!(Field(KernelFunctionOperation{Center, Center, Center}(grid_frame_u, grid, uₙ, vₙ)))
    vᵍ = compute!(Field(KernelFunctionOperation{Center, Center, Center}(grid_frame_v, grid, uₙ, vₙ)))
    interior(uₙ) .= interior(uᵍ)
    interior(vₙ) .= interior(vᵍ)
    fill_halo_regions!((uₙ, vₙ))
end

# Interpolate the rotated velocities to the faces where the model's u and v live.

uᶠ = FieldTimeSeries{Face, Center, Center}(grid, uᵉˣᵗ.times; time_indexing = uᵉˣᵗ.time_indexing)
vᶠ = FieldTimeSeries{Center, Face, Center}(grid, vᵉˣᵗ.times; time_indexing = vᵉˣᵗ.time_indexing)

for n in eachindex(uᵉˣᵗ.times)
    set!(uᶠ[n], compute!(Field(@at((Face, Center, Center), uᵉˣᵗ[n]))))
    set!(vᶠ[n], compute!(Field(@at((Center, Face, Center), vᵉˣᵗ[n]))))
end
@info "Rotated GLORYS velocities into the grid frame and interpolated them to faces"

T₀, S₀, u₀, v₀, η₀ = Tᵉˣᵗ[1], Sᵉˣᵗ[1], uᶠ[1], vᶠ[1], ηᵉˣᵗ[1]
centring = first(Array(Tᵉˣᵗ.times))   # time of a daily mean after 00:00 of its day (0 or 12 h)

# ## GLORYS boundary data: the strips along the two open edges, a few days in memory
#
# Same names as the full-region time series, so the boundary conditions below are unchanged: they read
# rows 1, Ny and Ny+1 only. The strips are already in the grid frame; FaceAverage puts u and v on faces.

boundary_dir   = config["boundary_data"]["dir"]
boundary_start = DateTime(config["boundary_data"]["start_date"])
strip_z = vertical_discretization(config["grid"])
strip(edge) = boundary_strip_grid(child_architecture(arch), edge; x = (x₁, x₂), y = (y₁, y₂), size = (Nx, Ny, Nz), z = strip_z, halo = (7, 7, 7))
atlantic_strip, pacific_strip = strip(:atlantic), strip(:pacific)

# Strip time = model time + offset: the strips count from 00:00 on boundary_start, with day n at (n-1) days.
time_offset = Second(dates[1] - boundary_start).value - centring
edge_series(name) = EdgeTimeSeries(boundary_dir, name, atlantic_strip, pacific_strip, size(grid, 2); time_offset)

Tᵉˣᵗ, Sᵉˣᵗ, ηᵉˣᵗ = edge_series("T"), edge_series("S"), edge_series("η")
uᶠ = FaceAverage{1}(edge_series("u"))
vᶠ = FaceAverage{2}(edge_series("v"))

last(Array(ηᵉˣᵗ.atlantic.times)) ≥ time_offset + start_time + config["time"]["stop_hours"] * hours ||
    error("The boundary strips in $boundary_dir end before the run does")
time_offset + start_time ≥ first(Array(ηᵉˣᵗ.atlantic.times)) ||
    error("The boundary strips in $boundary_dir start after the run does ([boundary_data] start_date)")
@info "Open edges from the strips in $boundary_dir (time offset $(time_offset / days) days)"

# ## Open boundary conditions
#
# Velocities: oblique radiation (Raymond & Kuo 1984), nudged toward GLORYS on inflow, on both the normal (v)
# and the tangential (u) component. Tracers: reservoirs (as in MOM6) that relax toward GLORYS over a
# length scale on inflow. Barotropic transport: Flather. Timescale and length scales are in the config.

bc = config["boundaries"]
velocity_scheme()  = ObliqueRadiation(inflow_timescale = bc["velocity_inflow_days"] * days)
atlantic_tracer_scheme() = TracerReservoir(inflow_length_scale = bc["tracer_inflow_km_atlantic"] * kilometers)
pacific_tracer_scheme()  = TracerReservoir(inflow_length_scale = bc["tracer_inflow_km_pacific"]  * kilometers)

@inline atlantic_obc(i, k, grid, clock, fields, φ) = @inbounds φ[i, 1,          k, Oceananigans.Units.Time(clock.time)]
@inline  pacific_obc(i, k, grid, clock, fields, φ) = @inbounds φ[i, grid.Ny,    k, Oceananigans.Units.Time(clock.time)]
@inline pacific_face_obc(i, k, grid, clock, fields, φ) = @inbounds φ[i, grid.Ny+1, k, Oceananigans.Units.Time(clock.time)]

u_obcs = FieldBoundaryConditions(
    south = ValueBoundaryCondition(atlantic_obc, discrete_form = true, parameters = uᶠ, scheme = velocity_scheme()),
    north = ValueBoundaryCondition(pacific_obc,  discrete_form = true, parameters = uᶠ, scheme = velocity_scheme()))

v_obcs = FieldBoundaryConditions(
    south = NormalFlowBoundaryCondition(atlantic_obc,    discrete_form = true, parameters = vᶠ, scheme = velocity_scheme()),
    north = NormalFlowBoundaryCondition(pacific_face_obc, discrete_form = true, parameters = vᶠ, scheme = velocity_scheme()))

T_obcs = FieldBoundaryConditions(
    south = ValueBoundaryCondition(atlantic_obc, discrete_form = true, parameters = Tᵉˣᵗ, scheme = atlantic_tracer_scheme()),
    north = ValueBoundaryCondition(pacific_obc,  discrete_form = true, parameters = Tᵉˣᵗ, scheme = pacific_tracer_scheme()))

S_obcs = FieldBoundaryConditions(
    south = ValueBoundaryCondition(atlantic_obc, discrete_form = true, parameters = Sᵉˣᵗ, scheme = atlantic_tracer_scheme()),
    north = ValueBoundaryCondition(pacific_obc,  discrete_form = true, parameters = Sᵉˣᵗ, scheme = pacific_tracer_scheme()))

@inline wetcell(i, j, k, grid, ℓx, ℓy, ℓz) =
    !immersed_peripheral_node(i, j, k, grid, ℓx, ℓy, ℓz) & !immersed_inactive_node(i, j, k, grid, ℓx, ℓy, ℓz)

@inline function vertical_integral(i, j, grid, u, t, Δz, ℓx, ℓy, ℓz)
    U = zero(eltype(grid))
    @inbounds for k in 1:grid.Nz
        wet = wetcell(i, j, k, grid, ℓx, ℓy, ℓz)
        U += ifelse(wet, u[i, j, k, t] * Δz(i, j, k, grid), zero(U))
    end
    return U
end

@inline function atlantic_V_obc(i, k, grid, clock, fields, p)
    t = Oceananigans.Units.Time(clock.time)
    V = vertical_integral(i, 1, grid, p.v, t, Δzᶜᶠᶜ, Center(), Face(), Center())
    return (V, @inbounds p.η[i, 1, 1, t])
end

@inline function pacific_V_obc(i, k, grid, clock, fields, p)
    j = grid.Ny+1
    t = Oceananigans.Units.Time(clock.time)
    V = vertical_integral(i, j, grid, p.v, t, Δzᶜᶠᶜ, Center(), Face(), Center())
    return (V, @inbounds p.η[i, grid.Ny, 1, t])
end

V_obcs = FieldBoundaryConditions(grid, (Center(), Face(), nothing);
    south = GravityWaveRadiationBoundaryCondition(atlantic_V_obc, discrete_form = true, parameters = (v = vᶠ, η = ηᵉˣᵗ)),
    north = GravityWaveRadiationBoundaryCondition(pacific_V_obc,  discrete_form = true, parameters = (v = vᶠ, η = ηᵉˣᵗ)))

# ## Ocean and sea ice

Δt      = config["time"]["dt_minutes"] * minutes
closure = CATKEVerticalDiffusivity()
time_discretization = AdaptiveVerticallyImplicitDiscretization(cfl=0.5)

ocean = ocean_simulation(grid;
                         clock = Clock(time = start_time),
                         free_surface = SplitExplicitFreeSurface(grid; cfl = 0.7, fixed_Δt = Δt),
                         momentum_advection = WENOVectorInvariant(; order=5, time_discretization),
                         tracer_advection = WENO(; order=7, time_discretization, minimum_buffer_upwind_order=1),
                         closure,
                         boundary_conditions = (u = u_obcs, v = v_obcs,
                                                T = T_obcs, S = S_obcs,
                                                V = V_obcs))

# EVP dynamics (default). Incremental remapping (Lipscomb & Hunke 2004) transports ice area and volume together, so
# the thickness h = volume / area stays bounded where the concentration is small; it needs forward-Euler steps
# (the NumericalEarth default) and an ice Courant number below one.
#
# Ice leaves through the open edges at the normal velocity of the first interior face and does not enter.
# On with `[boundaries] sea_ice_outflow = true`.
@inline atlantic_ice_outflow(i, k, grid, clock, fields) = @inbounds min(fields.v[i, 2, 1], 0)
@inline  pacific_ice_outflow(i, k, grid, clock, fields) = @inbounds max(fields.v[i, grid.Ny, 1], 0)

ice_v_bcs = FieldBoundaryConditions(grid, (Center(), Face(), nothing);
    south = NormalFlowBoundaryCondition(atlantic_ice_outflow, discrete_form = true),
    north = NormalFlowBoundaryCondition(pacific_ice_outflow,  discrete_form = true),
    immersed = ValueBoundaryCondition(0))
outflow_kw = get(bc, "sea_ice_outflow", false) ? (; boundary_conditions = (; v = ice_v_bcs)) : (;)

# Tunable sea-ice parameters from the optional `[sea_ice]` section; without it, the NumericalEarth 0.9.2 defaults.
using ClimaSeaIce: snow_slab_thermodynamics
using ClimaSeaIce.SeaIceThermodynamics.HeatBoundaryConditions: PrescribedTemperature
using ClimaSeaIce.Rheologies: ElastoViscoPlasticRheology
using ClimaSeaIce.SeaIceDynamics: LandfastBasalStress
using NumericalEarth.SeaIces: sea_ice_dynamics
using NumericalEarth.EarthSystemModels: ThreeEquationHeatFlux
using NumericalEarth.EarthSystemModels.InterfaceComputations: SimilarityTheoryFluxes, SimilarityScales, SplitStabilityFunction,
    MomentumRoughnessLength, ScalarRoughnessLength, ReynoldsScalingFunction, ConvectiveGustiness,
    PaulsonMomentumStabilityFunction, PaulsonScalarStabilityFunction, ShebaMomentumStabilityFunction, ShebaScalarStabilityFunction

ice_parameters = get(config, "sea_ice", Dict{String, Any}())
ice_parameter(key, default) = get(ice_parameters, key, default)
# thermodynamics
ice_conductivity          = ice_parameter("ice_conductivity", 2)                 # W m⁻¹ K⁻¹
snow_conductivity         = ice_parameter("snow_conductivity", 0.31)             # W m⁻¹ K⁻¹
sea_ice_density           = ice_parameter("sea_ice_density", 900)                # kg m⁻³
snow_density              = ice_parameter("snow_density", 330)                   # kg m⁻³
ice_salinity              = ice_parameter("ice_salinity", 4)                     # psu
consolidation_thickness   = ice_parameter("ice_consolidation_thickness", 0.05)   # m
# ice–ocean
heat_transfer_coefficient = ice_parameter("heat_transfer_coefficient", 0.0095)   # three-equation flux
salt_transfer_coefficient = ice_parameter("salt_transfer_coefficient", heat_transfer_coefficient / 35)
# ice_ocean_heat_factor multiplies γ_T·u★ (the transfer velocity of the three-equation flux) through u★; the salt transfer
# velocity scales with it (γ_S = γ_T / 35 is kept). Default 1: 0.002 × 1.0, bit-identical.
ice_ocean_heat_factor     = ice_parameter("ice_ocean_heat_factor", 1.0)
ice_ocean_friction_velocity = ice_parameter("ice_ocean_friction_velocity", 0.002) * ice_ocean_heat_factor   # m s⁻¹
ice_ocean_drag            = ice_parameter("ice_ocean_drag_coefficient", 5.5e-3)
# dynamics
ice_strength              = ice_parameter("ice_compressive_strength", 27500)     # P*, N m⁻²
compaction_hardening      = ice_parameter("ice_compaction_hardening", 20)        # C
yield_curve_eccentricity  = ice_parameter("yield_curve_eccentricity", 2)         # e
landfast = (; critical_thickness_parameter = ice_parameter("landfast_critical_thickness_parameter", 8),   # k₁
              stress_parameter             = ice_parameter("landfast_stress_parameter", 15),               # k₂, N m⁻³
              concentration_hardening      = ice_parameter("landfast_concentration_hardening", 20),
              maximum_water_depth          = ice_parameter("landfast_maximum_water_depth", 30))            # m
@info "Sea-ice parameters set in the config (all others: defaults)" ice_parameters

snow_thermodynamics = snow_slab_thermodynamics(grid; conductivity = convert(eltype(grid), snow_conductivity),
                          top_heat_boundary_condition = PrescribedTemperature(Field{Center, Center, Nothing}(grid).data))
rheology = ElastoViscoPlasticRheology(; ice_compressive_strength = ice_strength, ice_compaction_hardening = compaction_hardening,
                                        yield_curve_eccentricity)
dynamics = dynamics_on ? sea_ice_dynamics(grid, ocean; sea_ice_ocean_drag_coefficient = ice_ocean_drag, rheology,
                                          basal_stress = LandfastBasalStress(eltype(grid); landfast...)) : nothing
sea_ice = sea_ice_simulation(grid, ocean; clock = Clock(time = start_time),
                             advection = IncrementalRemapping(), timestepper = :ForwardEuler,
                             conductivity = ice_conductivity, snow_thermodynamics, dynamics, outflow_kw...,
                             sea_ice_density, snow_density, ice_salinity,
                             ice_consolidation_thickness = consolidation_thickness)

# Atmosphere–sea-ice turbulent fluxes: NumericalEarth's sea-ice similarity theory (Paulson unstable, SHEBA stable,
# COARE roughness lengths, convective gustiness), with each coefficient settable in `[sea_ice]`
float_type = eltype(grid)
stable_momentum   = ShebaMomentumStabilityFunction{float_type}(a = ice_parameter("stable_momentum_a", 6.5), b = ice_parameter("stable_momentum_b", 1.3))
unstable_momentum = PaulsonMomentumStabilityFunction{float_type}(a = ice_parameter("unstable_momentum_a", 16.0))
stable_scalar     = ShebaScalarStabilityFunction{float_type}(a = ice_parameter("stable_scalar_a", 5.0), b = ice_parameter("stable_scalar_b", 5.0),
                                                     c = ice_parameter("stable_scalar_c", 3.0))
unstable_scalar   = PaulsonScalarStabilityFunction{float_type}(a = ice_parameter("unstable_scalar_a", 16.0))
scalar_stability  = SplitStabilityFunction(stable_scalar, unstable_scalar)
scalar_roughness() = ScalarRoughnessLength(float_type; maximum_roughness_length = ice_parameter("maximum_scalar_roughness_length", 1.6e-4),
                         reynolds_number_scaling_function = ReynoldsScalingFunction(float_type; A = ice_parameter("scalar_roughness_A", 5.85e-5),
                                                                                        b = ice_parameter("scalar_roughness_b", 0.72)))

# Factors on the air–ice transfer coefficients, over ice only (the ocean has its own flux formulation):
#   turbulent_transfer_factor f_T multiplies C_H and C_E, air_ice_drag_factor f_D multiplies C_D.
# NumericalEarth forms Ξ = κ / similarity_profile(...) and then C_D = Ξu², C_H = Ξu Ξθ, C_E = Ξu Ξq. Dividing the momentum
# profile by √f_D and the scalar profiles by f_T / √f_D gives exactly C_D·f_D, C_H·f_T, C_E·f_T, inside the iteration (so
# the skin temperature and the stability see the scaled fluxes). Defaults 1: division by exactly 1.0, bit-identical.
struct ScaledSimilarityProfile{F, FT}
    base     :: F
    momentum :: FT   # √f_D
    scalar   :: FT   # f_T / √f_D
end
import NumericalEarth.EarthSystemModels.InterfaceComputations: similarity_profile
using NumericalEarth.EarthSystemModels.InterfaceComputations: LogarithmicSimilarityProfile
const IceMomentumStability = SplitStabilityFunction{<:ShebaMomentumStabilityFunction, <:PaulsonMomentumStabilityFunction}
@inline similarity_profile(f::ScaledSimilarityProfile, ψ::IceMomentumStability, h, ℓ, L) = similarity_profile(f.base, ψ, h, ℓ, L) / f.momentum
@inline similarity_profile(f::ScaledSimilarityProfile, ψ, h, ℓ, L) = similarity_profile(f.base, ψ, h, ℓ, L) / f.scalar
turbulent_transfer_factor = convert(float_type, ice_parameter("turbulent_transfer_factor", 1.0))
air_ice_drag_factor       = convert(float_type, ice_parameter("air_ice_drag_factor", 1.0))
ice_similarity_form = ScaledSimilarityProfile(LogarithmicSimilarityProfile(), sqrt(air_ice_drag_factor),
                                              turbulent_transfer_factor / sqrt(air_ice_drag_factor))
@info "Air–ice transfer factors (ice only)" turbulent_transfer_factor air_ice_drag_factor
atmosphere_sea_ice_fluxes = SimilarityTheoryFluxes(float_type;
    stability_functions = SimilarityScales(SplitStabilityFunction(stable_momentum, unstable_momentum), scalar_stability, scalar_stability),
    momentum_roughness_length = MomentumRoughnessLength(float_type; wave_formulation = ice_parameter("charnock_coefficient", 0.02),
                                                            smooth_wall_parameter = ice_parameter("smooth_wall_coefficient", 0.11),
                                                            maximum_roughness_length = ice_parameter("maximum_momentum_roughness_length", 1)),
    temperature_roughness_length = scalar_roughness(),
    water_vapor_roughness_length = scalar_roughness(),
    subgrid_velocities = ConvectiveGustiness{float_type}(gustiness_parameter = ice_parameter("gustiness_parameter", 1.2),
                                                 minimum_gustiness = ice_parameter("minimum_gustiness", 0.01)),
    similarity_form = ice_similarity_form)

# ## Initial conditions: GLORYS (ocean and sea ice)

# uᶠ, vᶠ are already rotated into the grid frame (above), so tell set! not to rotate them again:
# since Oceananigans 0.116 (#6316) it treats velocities as east/north on immersed curvilinear grids too.
set!(ocean.model, T = T₀, S = S₀, u = u₀, v = v₀, η = η₀, intrinsic_velocities = true)

set!(sea_ice.model, h = Metadatum(:sea_ice_thickness;     date = start_date, dataset, region, glorys_kw...),
                    ℵ = Metadatum(:sea_ice_concentration; date = start_date, dataset, region, glorys_kw...))

# GLORYS sea-ice fields are NaN on land and open water; after interpolation make them consistent:
# concentration in [0, 1], and thickness and concentration either both zero or both positive.
h = Array(interior(sea_ice.model.ice_thickness))
ℵ = Array(interior(sea_ice.model.ice_concentration))
@info @sprintf("GLORYS ice: %d / %d NaN cells; max h %.2f m, max ℵ %.3f",
               count(isnan, h), count(isnan, ℵ), maximum(filter(!isnan, h); init = 0), maximum(filter(!isnan, ℵ); init = 0))
replace!(h, NaN => 0)
replace!(ℵ, NaN => 0)
clamp!(ℵ, 0, 1)
h .= max.(h, 0)
no_ice = (h .== 0) .| (ℵ .== 0)
h[no_ice] .= 0
ℵ[no_ice] .= 0
set!(sea_ice.model, h = h, ℵ = ℵ)

# set! from an array fills only the interior; the halos still hold the NaN from the GLORYS fields.
fill_halo_regions!(sea_ice.model.ice_thickness)
fill_halo_regions!(sea_ice.model.ice_concentration)

# Warn about unstable stratification (N² < -1e-6 s⁻² between wet cells) in the initial state.

cpu_grid = Oceananigans.Architectures.on_architecture(CPU(), grid)
nx, ny, _ = size(grid)
wet = [!immersed_inactive_node(i, j, k, cpu_grid, Center(), Center(), Center()) for i in 1:nx, j in 1:ny, k in 1:Nz]
b = Field(Oceananigans.Models.buoyancy_operation(ocean.model))
compute!(b)
N² = Array(interior(compute!(Field(∂z(b)))))
unstable = [(i, j, k) for i in 1:nx, j in 1:ny, k in 2:Nz if wet[i, j, k-1] && wet[i, j, k] && N²[i, j, k] < -1e-6]

if isempty(unstable)
    @info "Initial state is gravitationally stable (no N² < -1e-6 s⁻² between wet cells)"
else
    on_rank = arch isa Distributed ? " on rank $(arch.local_rank)" : ""
    @warn "$(length(unstable)) faces with N² < -1e-6 s⁻² in the initial state$on_rank; the five most unstable (i, j, k):"
    for (i, j, k) in first(sort(unstable, by = c -> N²[c...]), 5)
        @warn @sprintf("   (%d, %d, %d)   N² = %.2e s⁻²", i, j, k, N²[i, j, k])
    end
end

# ## Atmosphere and coupled model

# JRA55 for the run's own dates, so the winds match the GLORYS initial and boundary data ("multi_year"),
# or the 1990–91 repeat year whatever the start date ("repeat_year"). Same dates as GLORYS (including the margin
# days), so its time also counts from 00:00 on dates[1].

jra55 = if config["atmosphere"]["jra55"] == "multi_year"
    (; dataset = MultiYearJRA55(), start_date = dates[1], end_date = dates[end])
elseif config["atmosphere"]["jra55"] == "repeat_year"
    (; dataset = RepeatYearJRA55())
else
    error("Unknown JRA55 forcing \"$(config["atmosphere"]["jra55"])\"; use \"multi_year\" or \"repeat_year\"")
end

# Sea-ice albedo from the `[albedo]` section; `albedo_offset` is added to the snow and ice albedos.
hˢⁱ = sea_ice.model.ice_thickness
hˢⁿ = sea_ice.model.snow_thickness
Tₛ  = sea_ice.model.snow_thermodynamics.top_surface_temperature

albedo_scheme = config["albedo"]["scheme"]
if albedo_scheme == "constant"
    sea_ice_albedo = config["albedo"]["value"] + albedo_offset
elseif albedo_scheme == "surface_type"
    # Each of the four values can be set in `[albedo]`; otherwise the scheme's default. `albedo_offset` is added to all four.
    α₀ = SurfaceTypeAlbedo(hˢⁿ, Tₛ)
    value(name) = get(config["albedo"], string(name), getproperty(α₀, name)) + albedo_offset
    sea_ice_albedo = SurfaceTypeAlbedo(hˢⁿ, Tₛ; snow_albedo         = value(:snow_albedo),
                                                melting_snow_albedo = value(:melting_snow_albedo),
                                                ice_albedo          = value(:ice_albedo),
                                                melting_ice_albedo  = value(:melting_ice_albedo),
                                                melting_temperature = get(config["albedo"], "melting_temperature", α₀.melting_temperature),
                                                minimum_snow_depth  = get(config["albedo"], "minimum_snow_depth", α₀.minimum_snow_depth))
elseif albedo_scheme == "ccsm3"
    sea_ice_albedo = SeaIceAlbedo(hˢⁱ, hˢⁿ, Tₛ)
else
    throw(ArgumentError("albedo scheme must be constant, surface_type or ccsm3, found $albedo_scheme"))
end
albedo_offset == 0 || albedo_scheme in ("constant", "surface_type") ||
    throw(ArgumentError("albedo_offset is only implemented for the constant and surface_type schemes"))
@info "Sea ice albedo: $albedo_scheme" sea_ice_albedo
sea_ice_surface = SurfaceRadiationProperties(sea_ice_albedo, ice_parameter("sea_ice_emissivity", 1.0))
ocean_surface   = SurfaceRadiationProperties(ice_parameter("open_water_albedo", 0.05), ice_parameter("open_water_emissivity", 0.97))

# The JRA55 time window in memory (3-hourly records) must contain the start time: the run starts at
# start_time = (start_date − dates[1]) + 12 h, which is 1.5 days when GLORYS has the day before (e.g. 2010-10-01).
# With the default 10 records (27 h) the first flux calculation then saw no atmosphere (0 K air → NaN at step 1).
jra55_window = get(config["atmosphere"], "time_indices_in_memory", max(10, ceil(Int, start_time / 3hours) + 4))
# `[atmosphere] prefetch = true`: the next JRA55 window is read on a background task while the model runs
# (NumericalEarth.jl#890), so a reload costs one copy instead of reading and regridding the files. Needs Julia
# started with more than one thread (julia --threads=4). Off unless set in the config.
prefetch = get(config["atmosphere"], "prefetch", false)
prefetch && include("prefetch_fix.jl")
@info "JRA55 prefetch: $prefetch (Julia threads: $(Threads.nthreads()))"
atmosphere = JRA55PrescribedAtmosphere(arch; jra55..., jra55_kw..., time_indices_in_memory = jra55_window, prefetch)
radiation  = JRA55PrescribedRadiation(arch; jra55..., sea_ice_surface, ocean_surface, jra55_kw..., time_indices_in_memory = jra55_window, prefetch)
# `[switches] rivers = false` leaves out the JRA55 river runoff (land component); default true (unchanged).
land          = get(switches, "rivers", true) ? JRA55PrescribedLand(grid; jra55..., jra55_kw..., prefetch) : nothing

for component in filter(!isnothing, (atmosphere, radiation, land))
    component.clock.time = start_time
end

coupled_model = EarthSystemModel(; ocean, sea_ice, land, atmosphere, radiation, clock = Clock(time = start_time),
                                 sea_ice_ocean_heat_flux = ThreeEquationHeatFlux(sea_ice; heat_transfer_coefficient,
                                                                                 salt_transfer_coefficient,
                                                                                 friction_velocity = ice_ocean_friction_velocity),
                                 atmosphere_sea_ice_fluxes)

# ## Simulation

stop_time = start_time + config["time"]["stop_hours"] * hours
simulation = Simulation(coupled_model; Δt, stop_time)


# Restart files every `[checkpoint] interval_days` (0: none). A run whose output_dir already holds restart files
# resumes from the latest one and appends to its output, so a preempted or requeued job continues where it stopped.
checkpoint_days = get(get(config, "checkpoint", Dict()), "interval_days", 0)
resuming = checkpoint_days > 0 && any(f -> occursin(r"^checkpoint(_rank\d+)?_iteration\d+\.jld2$", f), readdir(output_dir))

wall_time = Ref(time_ns())

function progress(sim)
    ocean = sim.model.ocean
    sea_ice = sim.model.sea_ice
    T = ocean.model.tracers.T
    S = ocean.model.tracers.S
    u, v, w = ocean.model.velocities
    h = sea_ice.model.ice_thickness
    msg = @sprintf("time: %s, iter: %d, extrema(T, S): (%.1f, %.1f) °C (%.1f, %.1f) psu, extrema(u) (%.2e, %.2e, %.2e) max(h): %.2f m, wall: %s",
                   prettytime(sim), iteration(sim),
                   extrema(T)..., extrema(S)..., maximum(abs, u), maximum(abs, v), maximum(abs, w), maximum(h),
                   prettytime(1e-9 * (time_ns() - wall_time[])))
    @info msg
    wall_time[] = time_ns()
    return nothing
end

add_callback!(simulation, progress, TimeInterval(1hours))


# ## Output: fields near the surface, every `[output] interval_hours` (default 1 hour)

u, v, w = ocean.model.velocities
h = sea_ice.model.ice_thickness
ℵ = sea_ice.model.ice_concentration
𝒱 = @at((Center, Center, Center), sqrt(u^2 + v^2))
he = h * ℵ
ocean_outputs = merge(ocean.model.tracers, (; 𝒱))

@inline surface_albedo(i, j, k, grid, α) = NumericalEarth.stateindex(α, i, j, k, grid, nothing, (Center, Center, Center))
α = KernelFunctionOperation{Center, Center, Nothing}(surface_albedo, grid, sea_ice_albedo)

ℐꜜˢʷ = coupled_model.interfaces.exchanger.radiation.state.ℐꜜˢʷ                   # downwelling shortwave
ℐₐˢʷ = coupled_model.radiation.interface_fluxes.sea_ice.downwelling_shortwave     # absorbed by the ice, (1-α)ℐꜜˢʷ

sea_ice_outputs = (; he, h, ℵ, hs = sea_ice.model.snow_thickness, uᵢ = sea_ice.model.velocities.u, vᵢ = sea_ice.model.velocities.v,
                   α)
output_interval = get(get(config, "output", Dict()), "interval_hours", 1) * hours

# Fluxes as means over each output interval (not snapshots): shortwave, and the ocean heat at the ice bottom
ice_ocean = coupled_model.interfaces.sea_ice_ocean_interface.fluxes
air_ice   = coupled_model.interfaces.atmosphere_sea_ice_interface.fluxes
ice_rad   = coupled_model.radiation.interface_fluxes.sea_ice
ice_net   = coupled_model.interfaces.net_fluxes.sea_ice
flux_outputs = (; SW_down = ℐꜜˢʷ, SW_absorbed = ℐₐˢʷ,
                  Q_ice_ocean = ice_ocean.interface_heat,   # ocean heat flux at the ice bottom (drives bottom melt)
                  Q_frazil = ice_ocean.frazil_heat,
                  # energy-budget terms over the ice (per unit ice area unless noted)
                  LW_down_absorbed = ice_rad.downwelling_longwave,   # ϵ ℐꜜˡʷ
                  LW_up            = ice_rad.upwelling_longwave,     # ϵ σ T⁴
                  Q_sensible       = air_ice.sensible_heat,
                  Q_latent         = air_ice.latent_heat,
                  Q_bottom_net     = ice_net.bottom.heat,            # Q_frazil + ℵ Q_io (per cell)
                  snowfall         = ice_net.top.snowfall,
                  T_surface        = sea_ice.model.ice_thermodynamics.top_surface_temperature)

ocean.output_writers[:surface] = JLD2Writer(ocean.model, ocean_outputs;
                                            filename = ocean_surface_file,
                                            indices = (:, :, grid.Nz-2),
                                            schedule = TimeInterval(output_interval),
                                            overwrite_files = !resuming)

sea_ice.output_writers[:surface] = JLD2Writer(sea_ice.model, sea_ice_outputs;
                                              filename = sea_ice_surface_file,
                                              schedule = TimeInterval(output_interval),
                                              with_halos = false,
                                              overwrite_files = !resuming)

# The global grid, its land and the date of model time 0, for animate_sea_ice.jl. On several ranks each output file
# holds the rows of one rank, in rank order from the Atlantic edge.
using Oceananigans.DistributedComputations: reconstruct_global_grid, construct_global_array, @root
using JLD2: jldsave
global_grid = on_architecture(CPU(), reconstruct_global_grid(underlying_grid))
global_bottom_height = construct_global_array(Array(interior(bottom_height, :, :, 1)), arch, (size(grid, 1), size(grid, 2), 1))
@root jldsave(joinpath(output_dir, "arctic_grid.jld2");
              λ = Array(global_grid.λᶜᶜᵃ[1:Nx, 1:Ny]), φ = Array(global_grid.φᶜᶜᵃ[1:Nx, 1:Ny]),
              area = Array(global_grid.Azᶜᶜᵃ[1:Nx, 1:Ny]), bottom_height = Array(global_bottom_height),
              x = (x₁, x₂), y = (y₁, y₂), radius = global_grid.radius,
              central_longitude = domain_projection.central_longitude, time_origin = dates[1])

sea_ice.output_writers[:fluxes] = JLD2Writer(sea_ice.model, flux_outputs;
                                             filename = joinpath(output_dir, "arctic_sea_ice_fluxes.jld2"),
                                             schedule = AveragedTimeInterval(output_interval),
                                             overwrite_files = !resuming)

if checkpoint_days > 0
    simulation.output_writers[:checkpointer] = Checkpointer(coupled_model; schedule = TimeInterval(checkpoint_days * days),
                                                            dir = output_dir, prefix = "checkpoint")
    # Oceananigans 0.116 restores some 2D state element by element, which the GPU forbids by default; allow it for
    # this one-time copy (a few arrays of ~60,000 values).
    if resuming && arch isa Distributed
        # The latest iteration that every rank has a checkpoint for
        own = Regex("^checkpoint_rank$(arch.local_rank)_iteration(\\d+)\\.jld2\$")
        latest = maximum(f -> (m = match(own, f); isnothing(m) ? -1 : parse(Int, m[1])), readdir(output_dir))
        CUDA.@allowscalar set!(simulation; iteration = MPI.Allreduce(latest, min, arch.communicator))
    elseif resuming
        CUDA.@allowscalar set!(simulation; checkpoint = :latest)
    end
    @info resuming ? "Resuming from the latest checkpoint in $output_dir (day $(round(time(simulation) / days, digits = 2)))" :
                     "Checkpoints every $checkpoint_days days in $output_dir"
end

run!(simulation)
