# Workaround for ClimaSeaIce's `extended_external_variable` (SeaIceDynamics/sea_ice_external_stress.jl): on several
# ranks the sea-ice grid has wider halos than the ocean, so the ocean surface velocities are copied onto it, and the
# copy takes the ocean's boundary conditions. Its open-boundary (radiation) conditions need the clock and model
# fields, which the copy's `fill_halo_regions!` does not pass, so the GPU kernel fails to compile (InvalidIRError in
# `_fill_only_north_halo!`). The copy gets the default boundary conditions of its grid instead.
# To be fixed upstream in ClimaSeaIce (present at e91d722); remove this file then.

import ClimaSeaIce

@eval ClimaSeaIce.SeaIceDynamics function extended_external_variable(src::Field, grid)
    grids_match(src, grid) && return src
    field = Field{Oceananigans.location(src)...}(grid)
    interior(field) .= interior(src)
    return field
end
