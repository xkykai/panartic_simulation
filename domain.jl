# The model domain: its map projection and extent (independent of the grid spacing), its vertical levels, and the
# GLORYS download boxes along the two open edges. Included by setup.jl (the model grid) and prepare_boundaries.jl
# (the boundary strips), so that both always use the same grid. Same layout as domain.jl in Nora Loose's
# PanArcticShenanigans.

using NumericalEarth: BoundingBox
using Oceananigans: ExponentialDiscretization

# Exponentially stretched levels from `[grid]`: the top cell is `top_cell_m` thick if given, else scale = depth / 4.
function vertical_discretization(grid_config; mutable = false)
    Nz, depth = grid_config["Nz"], grid_config["depth"]
    scale = haskey(grid_config, "top_cell_m") ? exponential_scale(Nz, depth, grid_config["top_cell_m"]) : depth / 4
    return ExponentialDiscretization(Nz, -depth, 0; scale, mutable)
end

# The scale whose top cell is Δz_top thick
function exponential_scale(Nz, depth, Δz_top)
    Δz(h) = depth * expm1(depth / Nz / h) / expm1(depth / h)
    h₁, h₂ = depth / 700, 1000depth
    for _ in 1:200
        h = (h₁ + h₂) / 2
        Δz(h) < Δz_top ? (h₁ = h) : (h₂ = h)
    end
    h = (h₁ + h₂) / 2
    Δz(h) ≈ Δz_top || error("no exponential grid with Nz = $Nz and depth = $depth m has a $Δz_top m top cell")
    return h
end

# Polar stereographic (ConformalConicGrid, λ₀ = −40°). Open boundaries on the Atlantic (south) and Pacific (north) edges.
const domain_projection = (central_longitude  = -40,   # λ₀: mid-Atlantic
                           standard_parallel  = 90,
                           latitude_of_origin = 90)
const domain_x = (-3280e3, 3616e3)   # west–east projected extent (m)
const domain_y = (-4100e3, 2700e3)   # south–north projected extent (m)
const φ_south  = 43                  # southern limit of the GLORYS data read for the domain (the grid reaches 43.6°N)

# GLORYS download boxes for the boundary strips (longitude, latitude). They contain every wet column of the strips with
# at least 1° to spare. The Pacific edge is open only across the Bering Sea, which straddles the antimeridian, so it
# is downloaded as two boxes. Land outside the boxes is set to zero.
const atlantic_region    = BoundingBox(longitude = (-60, 2),     latitude = (44, 57))
const bering_west_region = BoundingBox(longitude = (170, 180),   latitude = (51, 64))
const bering_east_region = BoundingBox(longitude = (-180, -165), latitude = (51, 64))
