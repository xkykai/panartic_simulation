# Reads the config file (first command-line argument; default config.toml) and sets the paths.
# Included by setup.jl and prepare_boundaries.jl.

using Pkg
Pkg.activate(@__DIR__)

using TOML

config_file = isempty(ARGS) ? joinpath(@__DIR__, "config.toml") : ARGS[1]
config = TOML.parsefile(config_file)
@info "Settings from $config_file" config

# Download directory of each dataset: its own `*_dir` if set, else `data_dir`; "" for both is inside ~/.julia
paths = config["paths"]
function directory_kw(key)
    dir = isempty(get(paths, key, "")) ? paths["data_dir"] : paths[key]
    return isempty(dir) ? (;) : (; dir = expanduser(dir))
end
glorys_kw  = directory_kw("glorys_dir")
jra55_kw   = directory_kw("jra55_dir")
gebco_kw   = directory_kw("gebco_dir")
output_dir = mkpath(paths["output_dir"])

# Output files written by panarctic.jl
ocean_surface_file   = joinpath(output_dir, "arctic_ocean_surface.jld2")
sea_ice_surface_file = joinpath(output_dir, "arctic_sea_ice_surface.jld2")
