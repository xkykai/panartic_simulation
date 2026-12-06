# Movie of the sea-ice concentration of a run next to the observations (OSI SAF), with the observed ice edge on the model map
# and the ice extent of both below.
#
#   julia +1.13 --project=visualization visualization/movie.jl [config.toml]               # movie of the whole run
#   julia +1.13 --project=visualization visualization/movie.jl [config.toml] 2010-10-15    # one still of that day
#
# Reads arctic_sea_ice_surface.jld2 (one file per rank on several GPUs) in the config's output_dir and writes
# <output_dir>/movie/. Downloads what is missing into
# `observations/` (or [visualization] observations_dir in the config): daily OSI SAF ice concentration (OSI-450-a, 1978–2020,
# ~1 MB per day) and the 12 monthly Blue Marble images of NASA Earth Observatory for the land (~30 MB).
#
# Model map: concentration below 0.15 drawn as open water; red line = observed ice edge (OSI SAF concentration 0.15).
# With `[visualization] sea_surface_temperature = true`: the model's surface temperature (arctic_ocean_surface.jld2)
# under its ice, drawn white and more opaque with concentration; black line = model ice edge.
# Observed map: OSI SAF interpolated to the model grid (nearest point within 80 km). Land: Blue Marble, blended between
# the two neighbouring months day by day, drawn on the model's land cells (model coastline in black).

using NumericalEarth, Oceananigans, JLD2, NCDatasets, FileIO, CairoMakie, TOML, Dates, Statistics, Downloads
using Oceananigans.Grids: λnode, φnode
using Oceananigans.Operators: Azᶜᶜᶜ
using Oceananigans.ImmersedBoundaries: immersed_inactive_node

config_file = get(ARGS, 1, joinpath(@__DIR__, "..", "config.toml"))
config      = TOML.parsefile(config_file)
still_day   = length(ARGS) ≥ 2 ? Date(ARGS[2]) : nothing
output_dir  = config["paths"]["output_dir"]
start_date  = Date(config["time"]["start_date"])
visualization = get(config, "visualization", Dict())
obs_dir     = mkpath(get(visualization, "observations_dir", "observations"))
sst         = get(visualization, "sea_surface_temperature", false)
movie_dir   = mkpath(joinpath(output_dir, "movie"))

edge_color = "#ff1f1f"   # observed ice edge (and the observed extent line)
fps        = 24

# ## Model grid and output

# One file, or on several GPUs one per rank, each with a strip of rows along y in rank order
function output_files(name)
    rank_files = filter(f -> occursin(Regex("^$(name)_rank\\d+\\.jld2\$"), f), readdir(output_dir))
    return joinpath.(output_dir, isempty(rank_files) ? ["$name.jld2"] :
                                 sort(rank_files; by = f -> parse(Int, match(r"(\d+)\.jld2$", f)[1])))
end
surface_files = output_files("arctic_sea_ice_surface")
# Per-rank grids hold the run's MPI communicator, unreadable under another MPI library; the movie needs none
const MPI = Oceananigans.DistributedComputations.MPI
JLD2.rconvert(::Type{MPI.Comm}, ::NamedTuple) = MPI.COMM_NULL
reader_kw = (; typemap = Dict("MPI.Comm" => JLD2.Upgrade(MPI.Comm)))
grids = [FieldTimeSeries(f, "ℵ"; backend = OnDisk(), reader_kw).grid for f in surface_files]
Nz = size(first(grids), 3)
c = Center()
on_cells(f) = reduce(hcat, [[f(i, j, grid) for i in 1:size(grid, 1), j in 1:size(grid, 2)] for grid in grids])
land   = on_cells((i, j, grid) -> immersed_inactive_node(i, j, Nz, grid, c, c, c))
ocean  = .!land
area   = on_cells((i, j, grid) -> Azᶜᶜᶜ(i, j, 1, grid))
lon    = on_cells((i, j, grid) -> λnode(i, j, 1, grid, c, c, c))
lat    = on_cells((i, j, grid) -> φnode(i, j, 1, grid, c, c, c))
Nx, Ny = size(land)

files = jldopen.(surface_files)
file = first(files)
iterations = sort([k for k in keys(file["timeseries/t"]) if all(isdigit, k)]; by = k -> file["timeseries/t/$k"])
t₀ = file["timeseries/t/$(first(iterations))"]   # the first snapshot is at noon on start_date
record_of = Dict(start_date + Day(round(Int, (file["timeseries/t/$k"] - t₀) / 86400)) => k for k in iterations)

function without_halos(a, grid)
    nx, ny = size(grid, 1), size(grid, 2)
    hx, hy = (size(a, 1) - nx) ÷ 2, (size(a, 2) - ny) ÷ 2
    return Float32.(a[hx+1:hx+nx, hy+1:hy+ny, 1])
end
function model_surface(files, name, day)
    field = reduce(hcat, [without_halos(f["timeseries/$name/$(record_of[day])"], grid) for (f, grid) in zip(files, grids)])
    field[land] .= NaN32
    return field
end

# ## Observations: OSI SAF ice concentration

osisaf_name(day) = "ice_conc_nh_ease2-250_cdr-v3p0_" * Dates.format(day, "yyyymmdd") * "1200.nc"
osisaf_url(day)  = "https://thredds.met.no/thredds/fileServer/osisaf/met.no/reprocessed/ice/conc_450a_files/" *
                   Dates.format(day, "yyyy/mm/") * osisaf_name(day)
function osisaf_file(day)
    path = joinpath(obs_dir, "osisaf", osisaf_name(day))
    if !isfile(path)
        mkpath(dirname(path))
        try
            Downloads.download(osisaf_url(day), path * ".part"); mv(path * ".part", path)
        catch
            @warn "No OSI SAF file for $day; this day is skipped"; return nothing
        end
    end
    return path
end

days = sort(collect(keys(record_of)))
days = [d for d in days if osisaf_file(d) !== nothing]
still_day === nothing || still_day in days || error("$still_day is not in the output, or has no OSI SAF file")
isempty(days) && error("no days with both model output and OSI SAF data")
@info "$(length(days)) days, $(first(days)) to $(last(days))"

read_osisaf(path) = NCDataset(ds -> Float32.(coalesce.(ds["ice_conc"][:, :, 1], NaN)), path)

# Nearest OSI SAF point (within 80 km) for every model ocean cell, in polar stereographic coordinates (km)
stereo(φ, λ) = (r = 2 * 6371 * sind((90 - φ) / 2); (r * cosd(λ), r * sind(λ)))
obs_lat, obs_lon = NCDataset(ds -> (Array(ds["lat"]), Array(ds["lon"])), osisaf_file(first(days)))
obs_valid = isfinite.(read_osisaf(osisaf_file(first(days))))           # OSI SAF ocean points
obs_xy = [stereo(φ, λ) for (φ, λ) in zip(obs_lat, obs_lon)]
buckets = Dict{Tuple{Int, Int}, Vector{Int}}()                         # 40 km boxes for the search
for k in eachindex(obs_xy)
    obs_valid[k] && push!(get!(buckets, (floor(Int, obs_xy[k][1] / 40), floor(Int, obs_xy[k][2] / 40)), Int[]), k)
end
nearest = zeros(Int, Nx, Ny)
for j in 1:Ny, i in 1:Nx
    land[i, j] && continue
    x, y = stereo(lat[i, j], lon[i, j]); best = (80.0, 0)
    for di in -1:1, dj in -1:1, k in get(buckets, (floor(Int, x / 40) + di, floor(Int, y / 40) + dj), Int[])
        d = hypot(obs_xy[k][1] - x, obs_xy[k][2] - y); d < best[1] && (best = (d, k))
    end
    nearest[i, j] = best[2]
end

function observed_concentration(day)
    v = read_osisaf(osisaf_file(day)) ./ 100
    ℵ = [nearest[i, j] > 0 ? v[nearest[i, j]] : 0f0 for i in 1:Nx, j in 1:Ny]
    ℵ[.!isfinite.(ℵ)] .= 0
    ℵ[land] .= NaN32
    return ℵ
end

ice_extent(ℵ) = sum(area[ocean .& (ℵ .>= 0.15f0)]) / 1e12    # million km²
model_extent    = [ice_extent(model_surface(files, "ℵ", d)) for d in days]
observed_extent = [ice_extent(observed_concentration(d)) for d in days]

# ## Land: Blue Marble (NASA Earth Observatory, 2004, monthly; 5400 × 2700, 180°W–180°E, 90°N–90°S)

const MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
function blue_marble_file(month)
    name = "world.topo.bathy.2004" * lpad(month, 2, '0') * ".3x5400x2700.jpg"
    path = joinpath(obs_dir, "blue_marble", name)
    isfile(path) && return path
    mkpath(dirname(path))
    url = "https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/bmng-topography-bathymetry/" * MONTHS[month] * "/" * name
    Downloads.download(url, path * ".part"); mv(path * ".part", path)
    return path
end

colormap = cgrad(cgrad(:oslo)[range(0.25, 1, length = 256)])
open_water = colormap[0.0]

# The image is drawn 4× finer than the model grid, only on model land cells; positions interpolated between cell centres
upsampling = 4
xs = range(0.5 + 0.5 / upsampling, Nx + 0.5 - 0.5 / upsampling; length = upsampling * Nx)
ys = range(0.5 + 0.5 / upsampling, Ny + 0.5 - 0.5 / upsampling; length = upsampling * Ny)
X, Y, Z = cosd.(lat) .* cosd.(lon), cosd.(lat) .* sind.(lon), sind.(lat)   # unit vectors, smooth across the dateline
function bilinear(A, x, y)
    i = clamp(floor(Int, x), 1, Nx - 1); j = clamp(floor(Int, y), 1, Ny - 1); a = clamp(x - i, 0, 1); b = clamp(y - j, 0, 1)
    return (1 - a) * (1 - b) * A[i, j] + a * (1 - b) * A[i + 1, j] + (1 - a) * b * A[i, j + 1] + a * b * A[i + 1, j + 1]
end
land_pixel  = Int[]   # linear index in the fine grid
image_pixel = Int[]   # linear index in the Blue Marble image
for (q, y) in enumerate(ys), (p, x) in enumerate(xs)
    land[clamp(round(Int, x), 1, Nx), clamp(round(Int, y), 1, Ny)] || continue
    vx, vy, vz = bilinear(X, x, y), bilinear(Y, x, y), bilinear(Z, x, y)
    φ, λ = atand(vz, hypot(vx, vy)), atand(vy, vx)
    push!(land_pixel, LinearIndices((length(xs), length(ys)))[p, q])
    push!(image_pixel, LinearIndices((2700, 5400))[clamp(round(Int, (90 - φ) / 180 * 2700 + 0.5), 1, 2700),
                                                   clamp(round(Int, (λ + 180) / 360 * 5400 + 0.5), 1, 5400)])
end
is_image_water(x) = x.b > 1.4f0 * x.r && x.b > 1.15f0 * x.g && x.r + x.g + x.b < 1.5f0   # lakes and coastal water in the image
month_colors = Dict{Int, Vector{RGBf}}()
land_colors(month) = get!(month_colors, month) do
    image = FileIO.load(blue_marble_file(month))
    [(x = RGBf(image[k]); is_image_water(x) ? RGBf(open_water.r, open_water.g, open_water.b) : x) for k in image_pixel]
end

land_image = Observable(fill(RGBAf(0, 0, 0, 0), length(xs), length(ys)))
function set_land!(day)   # linear blend between the images of the two neighbouring mid-months
    mid = Date(year(day), month(day), 15)
    a, b = day >= mid ? (mid, mid + Month(1)) : (mid - Month(1), mid)
    w = Float32(Dates.value(day - a) / Dates.value(b - a))
    ca, cb = land_colors(month(a)), land_colors(month(b))
    L = land_image[]
    for k in eachindex(land_pixel)
        c = (1 - w) * ca[k] + w * cb[k]; L[land_pixel[k]] = RGBAf(c.r, c.g, c.b, 1)
    end
    notify(land_image)
end

# ## Figure

latitude  = Float32.(lat)
longitude = Float32.(ifelse.((abs.(lon) .> 165) .| (lat .> 84), NaN, lon))             # meridians, two branches so no line
longitude_dateline = Float32.(ifelse.((abs.(lon) .< 15) .| (lat .> 84), NaN, mod.(lon, 360)))   # runs along the ±180° cut

open_water_below_15(ℵ) = ifelse.(isfinite.(ℵ) .& (ℵ .< 0.15f0), 0f0, ℵ)

translucent_ice = cgrad([RGBAf(0.96, 0.97, 1, a) for a in range(0, 1, length = 256)])
edge_widths = sst ? (2.6, 1.5) : (6.8, 4)

function concentration_map!(position, ℵ; title, edge = nothing, temperature = nothing)
    ax = Axis(position; aspect = DataAspect(), title, titlesize = 30)
    hidedecorations!(ax); hidespines!(ax)
    if temperature === nothing
        hm = heatmap!(ax, ℵ; colormap, colorrange = (0, 1), nan_color = :transparent)
    else
        hm = heatmap!(ax, temperature; colormap = :turbo, colorrange = (-2, 16), lowclip = first(cgrad(:turbo)),
                      nan_color = :transparent)
        heatmap!(ax, ℵ; colormap = translucent_ice, colorrange = (0, 1), nan_color = :transparent)
        contour!(ax, 1:Nx, 1:Ny, ℵ; levels = [0.15], color = :black, linewidth = 1.3)
    end
    image!(ax, (0.5, Nx + 0.5), (0.5, Ny + 0.5), land_image; interpolate = false)
    graticule = (:gray45, 0.5)
    contour!(ax, 1:Nx, 1:Ny, latitude; levels = [60, 70, 80], color = graticule, linewidth = 0.9)
    contour!(ax, 1:Nx, 1:Ny, longitude; levels = -150:30:150, color = graticule, linewidth = 0.9)
    contour!(ax, 1:Nx, 1:Ny, longitude_dateline; levels = [180], color = graticule, linewidth = 0.9)
    contour!(ax, 1:Nx, 1:Ny, Float32.(land); levels = [0.5], color = (:black, 0.85), linewidth = 1.1)   # coastline
    if edge !== nothing
        contour!(ax, 1:Nx, 1:Ny, edge; levels = [0.15], color = (:black, 0.45), linewidth = edge_widths[1])   # thin dark outline
        contour!(ax, 1:Nx, 1:Ny, edge; levels = [0.15], color = edge_color, linewidth = edge_widths[2])
    end
    return hm
end

n = Observable(1)
on(k -> set_land!(days[k]), n); set_land!(days[1])
model    = @lift model_surface(files, "ℵ", days[$n])
observed = @lift observed_concentration(days[$n])

fig = Figure(size = (1920, 1080), backgroundcolor = :white, fontsize = 24)
Label(fig[0, 1:2], @lift(Dates.format(days[$n], "d U yyyy")); fontsize = 40, font = :bold)
ocean_files = sst ? jldopen.(output_files("arctic_ocean_surface")) : []
temperature = sst ? @lift(model_surface(ocean_files, "T", days[$n])) : nothing
hm_model = concentration_map!(fig[1, 1], sst ? model : @lift(open_water_below_15($model)); title = "Oceananigans + ClimaSeaIce",
                              edge = observed, temperature)
hm = concentration_map!(fig[1, 2], @lift(open_water_below_15($observed)); title = "OSI SAF")
sst && Colorbar(fig[1, 0], hm_model; label = "sea surface temperature [°C]", flipaxis = false, ticks = -2:2:16)
Colorbar(fig[1, 3], hm; label = "ice concentration")

N = length(days)
ticks = N > 400 ? [k for (k, d) in enumerate(days) if day(d) == 1 && month(d) == 10] :
        N > 120 ? [k for (k, d) in enumerate(days) if day(d) == 1] : [k for (k, d) in enumerate(days) if dayofweek(d) == 1]
ax = Axis(fig[2, 1:2]; ylabel = "ice extent\n[10⁶ km²]", xgridvisible = false, ygridcolor = (:black, 0.1),
          topspinevisible = false, rightspinevisible = false,
          xticks = (ticks, Dates.format.(days[ticks], N > 400 ? "u yyyy" : N > 120 ? "u" : "d u")))
lines!(ax, 1:N, model_extent; color = :black, linewidth = 3, label = "model")
lines!(ax, 1:N, observed_extent; color = edge_color, linewidth = 3, label = "OSI SAF")
vlines!(ax, @lift([$n]); color = (:black, 0.6), linewidth = 1.5)
axislegend(ax; position = :lb, framevisible = false, orientation = :horizontal)
xlims!(ax, 0, N + 1)
rowsize!(fig.layout, 1, Relative(0.68))

name = sst ? "sea_ice_sst" : "sea_ice_concentration"
if still_day === nothing
    path = joinpath(movie_dir, name * ".mp4")
    record(fig, path, 1:N; framerate = fps) do k
        n[] = k
    end
else
    n[] = findfirst(==(still_day), days)
    path = joinpath(movie_dir, name * "_" * Dates.format(still_day, "yyyy-mm-dd") * ".png")
    save(path, fig)
end
foreach(close, [files; ocean_files])
@info "Saved $path"
