# Daily sea ice concentration of the model next to OSI SAF, over NASA Blue Marble, with the OSI SAF 15% ice edge on
# the model and the ice extent (area of the cells with at least 15% ice) of both, over the model domain.
#
#   julia +1.13 --project=animation animation/animate_sea_ice.jl <output_dir> [movie.mp4]
#
# Reads `arctic_grid.jld2` and the sea ice output (`arctic_sea_ice_surface*.jld2`, one file per rank) of panarctic.jl,
# and the observations downloaded by animation/download_observations.sh (directories OSISAF_DIR, BLUEMARBLE_DIR).

using CairoMakie, JLD2, NCDatasets, NearestNeighbors, Dates, Printf
using JpegTurbo: jpeg_decode

output_dir     = ARGS[1]
movie          = get(ARGS, 2, joinpath(output_dir, "arctic_sea_ice_concentration.mp4"))
osisaf_dir     = get(ENV, "OSISAF_DIR", expanduser("~/OSISAF_data"))
bluemarble_dir = get(ENV, "BLUEMARBLE_DIR", expanduser("~/BlueMarble_data"))

# ## Model grid and output

grid = load(joinpath(output_dir, "arctic_grid.jld2"))
λ, φ, area = grid["λ"], grid["φ"], grid["area"]
land = grid["bottom_height"] .>= 0
(x₁, x₂), (y₁, y₂) = grid["x"], grid["y"]
R, λ₀ = grid["radius"], grid["central_longitude"]
Nx, Ny = size(λ)
x = range(x₁, x₂, length = 2Nx + 1)[2:2:end]   # cell centres
y = range(y₁, y₂, length = 2Ny + 1)[2:2:end]

rank_files = filter(f -> occursin(r"^arctic_sea_ice_surface_rank\d+\.jld2$", f), readdir(output_dir))
files = isempty(rank_files) ? ["arctic_sea_ice_surface.jld2"] : sort(rank_files, by = f -> parse(Int, match(r"(\d+)\.jld2$", f)[1]))
outputs = [jldopen(joinpath(output_dir, f)) for f in files]

iterations = sort(parse.(Int, keys(outputs[1]["timeseries/t"])))
dates = [grid["time_origin"] + Millisecond(round(Int, 1000 * outputs[1]["timeseries/t/$n"])) for n in iterations]

function model_concentration(n)
    ℵ = reduce(hcat, (output["timeseries/ℵ/$(iterations[n])"][:, :, 1] for output in outputs))
    return ifelse.(land, NaN32, Float32.(ℵ))
end

# ## OSI SAF (OSI-450-a), nearest 25 km cell to each model cell

osisaf_file(date) = joinpath(osisaf_dir, "ice_conc_nh_ease2-250_cdr-v3p0_$(Dates.format(date, "yyyymmdd"))1200.nc")
unit_vector(λ, φ) = [cosd(φ) * cosd(λ), cosd(φ) * sind(λ), sind(φ)]

nearest = NCDataset(osisaf_file(dates[findfirst(isfile ∘ osisaf_file, dates)])) do ds
    tree = KDTree(reduce(hcat, vec(unit_vector.(ds["lon"][:, :], ds["lat"][:, :]))))
    first(nn(tree, reduce(hcat, vec(unit_vector.(λ, φ)))))
end

function observed_concentration(date)
    isfile(osisaf_file(date)) || return fill(NaN32, Nx, Ny)
    c = NCDataset(ds -> Float32.(coalesce.(ds["ice_conc"][:, :, 1], NaN)) ./ 100, osisaf_file(date))
    return ifelse.(land, NaN32, reshape(c[nearest], Nx, Ny))
end

extent(ℵ) = sum(area[i] for i in eachindex(ℵ) if ℵ[i] ≥ 0.15; init = 0.0) / 1e12   # 10⁶ km²

@info "Ice extent over $(length(dates)) days"
model_extent    = [extent(model_concentration(n)) for n in eachindex(dates)]
observed_extent = [isfile(osisaf_file(d)) ? extent(observed_concentration(d)) : NaN for d in dates]

# ## Blue Marble (2004, monthly) in the model's polar stereographic projection

function stereographic_to_geographic(x, y)
    ρ = hypot(x, y)
    return λ₀ + atand(x, -y), 90 - 2atand(ρ / 2R)
end

geographic_to_stereographic(λ, φ) = (ρ = 2R * tand(45 - φ / 2); (ρ * sind(λ - λ₀), -ρ * cosd(λ - λ₀)))

pixels_x = 1800
pixels_y = round(Int, pixels_x * (y₂ - y₁) / (x₂ - x₁))
image_x  = range(x₁, x₂, length = pixels_x)
image_y  = range(y₁, y₂, length = pixels_y)

function projected_blue_marble(month)
    world = jpeg_decode(joinpath(bluemarble_dir, @sprintf("world.topo.bathy.2004%02d.3x5400x2700.jpg", month)))
    rows, columns = size(world)
    return [begin
                λ, φ = stereographic_to_geographic(xᵢ, yⱼ)
                world[clamp(ceil(Int, (90 - φ) / 180 * rows), 1, rows), clamp(ceil(Int, mod(λ + 180, 360) / 360 * columns), 1, columns)]
            end for xᵢ in image_x, yⱼ in image_y]
end

blue_marble = [RGBf.(projected_blue_marble(month)) for month in 1:12]

# Linear in time between the middles of the months
function background(date)
    middle(year, month) = Date(year, month, 15)
    previous = Date(date) ≥ middle(year(date), month(date)) ? middle(year(date), month(date)) : middle(year(date - Month(1)), month(date - Month(1)))
    next = previous + Month(1)
    w = Float32((Date(date) - previous).value / (next - previous).value)
    mix(a, b) = RGBf((1 - w) * a.r + w * b.r, (1 - w) * a.g + w * b.g, (1 - w) * a.b + w * b.b)
    return mix.(blue_marble[month(previous)], blue_marble[month(next)])
end

# ## Figure

colormap = cgrad(["#14335c", "#3f6fc4", "#b8c6dc", "#ffffff"], [0, 0.3, 0.7, 1])
observation_color = Makie.wong_colors()[2]

n = Observable(1)
date = @lift dates[$n]
ℵ_model = @lift model_concentration($n)
ℵ_observed = @lift observed_concentration($date)
image = @lift background($date)

fig = Figure(size = (1920, 1080), fontsize = 22)
Label(fig[0, 1:3], @lift(Dates.format($date, "d U yyyy")), fontsize = 38, font = :bold)

function map_axis(position, title)
    ax = Axis(position; title, titlesize = 30, aspect = DataAspect(), limits = (x₁, x₂, y₁, y₂))
    hidedecorations!(ax)
    hidespines!(ax)
    image!(ax, (x₁, x₂), (y₁, y₂), image)
    for latitude in 60:10:80
        lines!(ax, [geographic_to_stereographic(longitude, latitude) for longitude in 0:361]; color = (:gray, 0.5), linewidth = 0.6)
    end
    for longitude in 0:30:330
        lines!(ax, [geographic_to_stereographic(longitude, latitude) for latitude in 50:80]; color = (:gray, 0.5), linewidth = 0.6)
    end
    return ax
end

model_axis = map_axis(fig[1, 1], "Oceananigans + ClimaSeaIce")
heatmap!(model_axis, x, y, ℵ_model; colormap, colorrange = (0, 1))
contour!(model_axis, x, y, ℵ_observed; levels = [0.15], color = observation_color, linewidth = 2)
contour!(model_axis, x, y, Float32.(land); levels = [0.5], color = :black, linewidth = 0.7)

observed_axis = map_axis(fig[1, 2], "OSI SAF")
hm = heatmap!(observed_axis, x, y, ℵ_observed; colormap, colorrange = (0, 1))
contour!(observed_axis, x, y, Float32.(land); levels = [0.5], color = :black, linewidth = 0.7)

Colorbar(fig[1, 3], hm; label = "ice concentration", ticks = 0:0.5:1)

days = [(d - first(dates)) / Day(1) for d in dates]
octobers = [DateTime(y, 10, 1) for y in year(first(dates)):year(last(dates)) if first(dates) - Day(1) ≤ DateTime(y, 10, 1) ≤ last(dates)]
extent_axis = Axis(fig[2, 1:3]; ylabel = "ice extent\n[10⁶ km²]",
                   xticks = ([(d - first(dates)) / Day(1) for d in octobers], Dates.format.(octobers, "u yyyy")),
                   xgridvisible = false, topspinevisible = false, rightspinevisible = false,
                   limits = ((0, last(days)), nothing))
lines!(extent_axis, days, model_extent; color = :black, linewidth = 2.5, label = "model")
lines!(extent_axis, days, observed_extent; color = observation_color, linewidth = 2.5, label = "OSI SAF")
vlines!(extent_axis, @lift(days[$n]); color = :black, linewidth = 0.8)
axislegend(extent_axis; position = :lb, orientation = :horizontal, framevisible = false)

rowsize!(fig.layout, 1, Relative(0.68))
colgap!(fig.layout, 1, 60)

@info "Recording $(length(dates)) frames to $movie"
record(fig, movie, eachindex(dates); framerate = 24, px_per_unit = 2) do i
    n[] = i
end
