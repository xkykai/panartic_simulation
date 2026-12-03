# Reads the config file (first command-line argument; default config.toml) and sets the paths.
# Included by setup.jl and prepare_boundaries.jl.

using Pkg
Pkg.activate(@__DIR__)

using TOML

config_file = isempty(ARGS) ? joinpath(@__DIR__, "config.toml") : ARGS[1]
config = TOML.parsefile(config_file)
@info "Settings from $config_file" config

paths = config["paths"]
directory_kw(key, default) = (; dir = mkpath(expanduser(get(paths, key, default))))
glorys_kw  = directory_kw("glorys_dir", "~/glorys_data")
jra55_kw   = directory_kw("jra55_dir",  "~/jra55_data")
gebco_kw   = directory_kw("gebco_dir",  "~/gebco_data")
output_dir = mkpath(paths["output_dir"])

# Output files written by panarctic.jl
ocean_surface_file   = joinpath(output_dir, "arctic_ocean_surface.jld2")
sea_ice_surface_file = joinpath(output_dir, "arctic_sea_ice_surface.jld2")
