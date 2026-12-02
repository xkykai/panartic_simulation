# Prepare the GLORYS open-boundary data for `panarctic.jl`.
#
# Downloads daily GLORYS near the two open edges only, interpolates it onto the edge strips of the
# pan-Arctic grid, rotates the velocities into the grid frame, and writes one file per edge to the
# `[boundary_data] dir` of the config. Days already in the files are skipped, so an interrupted job
# continues where it stopped. Needs Copernicus Marine credentials (see README). CPU only.
#
#   julia +1.13 --project=. prepare_boundaries.jl [config.toml]      (default: config.toml)
#
# Environment variables: EDGES=atlantic or EDGES=pacific (one edge per job, so the two can run at the same time;
# never two jobs on the same edge), DAYS=a:b (only the day indices a to b, for splitting long periods into parts).

include("config.jl")

using NumericalEarth, Oceananigans, Oceananigans.Units
using NumericalEarth.DataWrangling: metadata_path
using Oceananigans.Operators: intrinsic_vector
using Oceananigans.Grids: λnode
using Oceananigans.Fields: instantiated_location
using Oceananigans.BoundaryConditions: fill_halo_regions!
using CopernicusMarine   # enables the GLORYS download extension
using JLD2, Dates

include("domain.jl")          # domain_x, domain_y, download boxes (shared with setup.jl)
include("boundary_data.jl")

# Same grid as setup.jl (extent, spacing, vertical levels)
Nz      = config["grid"]["Nz"]
depth   = config["grid"]["depth"] * meters
spacing = config["grid"]["spacing_km"] * kilometers
(x₁, x₂), (y₁, y₂) = domain_x, domain_y
Nx      = round(Int, (x₂ - x₁) / spacing)
Ny      = round(Int, (y₂ - y₁) / spacing)
z       = ExponentialDiscretization(Nz, -depth, 0; scale = depth/4)

# Day n of the strips is 00:00 on start + (n-1) days; the run reads them from `[boundary_data] start_date`.
start_date = DateTime(config["boundary_data"]["start_date"])
run_days   = ceil(Int, config["time"]["stop_hours"] / 24) + Day(DateTime(config["time"]["start_date"]) - start_date).value
dates      = start_date : Day(1) : start_date + Day(max(run_days, 1))
times      = [Second(date - start_date).value for date in dates]

dir            = mkpath(config["boundary_data"]["dir"])
keep_downloads = config["boundary_data"]["keep_downloads"]

dataset = GLORYSDaily()

# Inpainting as in `panarctic.jl`: full for T and S, 100 iterations for u, v and η.
inpainting = (T = nothing, S = nothing, u = 100, v = 100, η = 100)
variables  = (T = :temperature, S = :salinity, u = :u_velocity, v = :v_velocity, η = :free_surface)

inpainting_kw(name) = isnothing(inpainting[name]) ? (;) : (; inpainting = inpainting[name])

# One field of GLORYS on `strip` for `date`. The Pacific edge merges the two Bering Sea boxes by longitude.
function strip_field(name, date, edge, strip)
    kw = (; dataset, glorys_kw...)
    regions = edge == :atlantic ? (atlantic_region,) : (bering_west_region, bering_east_region)
    metadata = [Metadatum(variables[name]; date, region, kw...) for region in regions]
    fields = [Field(md, strip; cache_inpainted_data = false, inpainting_kw(name)...) for md in metadata]
    field = first(fields)

    if edge == :pacific
        east = last(fields)
        for j in 1:boundary_rows, i in 1:Nx
            if λnode(i, j, 1, strip, Center(), Center(), Center()) < 0
                interior(field)[i, j, :] .= interior(east)[i, j, :]
            end
        end
    end

    # Land outside the download boxes may come back non-finite; it is never used, but must not be NaN.
    data = interior(field)
    data[.!isfinite.(data)] .= 0

    keep_downloads || foreach(md -> rm(metadata_path(md); force = true), metadata)

    return field
end

@inline grid_frame_u(i, j, k, grid, uₑ, vₑ) = intrinsic_vector(i, j, k, grid, uₑ, vₑ)[1]
@inline grid_frame_v(i, j, k, grid, uₑ, vₑ) = intrinsic_vector(i, j, k, grid, uₑ, vₑ)[2]

function rotate_to_grid_frame!(u, v)
    grid = u.grid
    fill_halo_regions!((u, v))
    uᵍ = compute!(Field(KernelFunctionOperation{Center, Center, Center}(grid_frame_u, grid, u, v)))
    vᵍ = compute!(Field(KernelFunctionOperation{Center, Center, Center}(grid_frame_v, grid, u, v)))
    interior(u) .= interior(uᵍ)
    interior(v) .= interior(vᵍ)
    return nothing
end

day_written(path, n) = isfile(path) && jldopen(file -> haskey(file, "timeseries/η/$n"), path)

edges = Tuple(Symbol.(split(isempty(get(ENV, "EDGES", "")) ? "atlantic,pacific" : ENV["EDGES"], ",")))
all(in((:atlantic, :pacific)), edges) || error("EDGES must be atlantic, pacific or atlantic,pacific; got $(ENV["EDGES"])")

day_range = haskey(ENV, "DAYS") ? (r = parse.(Int, split(ENV["DAYS"], ":")); r[1]:r[2]) : eachindex(dates)

for edge in edges
    strip = boundary_strip_grid(CPU(), edge; x = (x₁, x₂), y = (y₁, y₂), size = (Nx, Ny, Nz), z, halo = (7, 7, 7))
    path  = boundary_data_path(dir, edge)

    for (n, date) in enumerate(dates)
        n in day_range || continue
        day_written(path, n) && continue

        fields = NamedTuple{keys(variables)}(strip_field(name, date, edge, strip) for name in keys(variables))
        rotate_to_grid_frame!(fields.u, fields.v)

        # η last, so that a day counts as written only once all its variables are.
        for name in keys(variables)
            field = fields[name]
            fts = FieldTimeSeries(instantiated_location(field), strip, times; backend = OnDisk(), path, name = string(name))
            set!(fts, field, n)
        end

        @info "GLORYS $edge boundary written for $date ($n of $(length(dates)))"
    end
end
