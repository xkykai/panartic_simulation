# Reads the config file (first command-line argument; default config.toml) and sets the paths.
# Included by setup.jl and prepare_boundaries.jl.

using Pkg
Pkg.activate(@__DIR__)

using TOML, Dates

config_file = isempty(ARGS) ? joinpath(@__DIR__, "config.toml") : ARGS[1]
config = TOML.parsefile(config_file)
@info "Settings from $config_file" config

# Download directories: `data_dir` for all datasets, or `glorys_dir` / `jra55_dir` for those two; "" is inside ~/.julia
paths = config["paths"]
directory_kw(key) = (dir = get(paths, key, paths["data_dir"]); isempty(dir) ? (;) : (; dir = expanduser(dir)))
dir_kw     = directory_kw("data_dir")
glorys_kw  = directory_kw("glorys_dir")
jra55_kw   = directory_kw("jra55_dir")
output_dir = mkpath(paths["output_dir"])

# Output files written by panarctic.jl
ocean_surface_file   = joinpath(output_dir, "arctic_ocean_surface.jld2")
sea_ice_surface_file = joinpath(output_dir, "arctic_sea_ice_surface.jld2")

# Days of the boundary strips: day n is 00:00 on `[boundary_data] start_date` + (n-1) days, through the end of the run
strip_start = DateTime(config["boundary_data"]["start_date"])
strip_days  = ceil(Int, config["time"]["stop_hours"] / 24) + Day(DateTime(config["time"]["start_date"]) - strip_start).value
strip_dates = strip_start : Day(1) : strip_start + Day(max(strip_days, 1))
