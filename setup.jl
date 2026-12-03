# Shared setup for panarctic.jl and prepare_boundaries.jl: settings, grid and GLORYS dates/region.
# Included with `include("setup.jl")`; the config file is the first command-line argument (default config.toml).

include("config.jl")

using NumericalEarth, Oceananigans, Oceananigans.Units
using Oceananigans.OrthogonalSphericalShellGrids: ConformalConicGrid
using Oceananigans.Architectures: on_architecture
using NumericalEarth.DataWrangling: GEBCO2026, all_dates   # not exported by NumericalEarth
using Dates, CUDA
using CopernicusMarine   # enables the GLORYS download extension
using MPI
using Logging: ConsoleLogger, Warn, global_logger

include("domain.jl")   # domain_x, domain_y, domain_projection, φ_south, vertical_discretization
include("distributed_conformal_conic_grid.jl")

# `gpus = R` splits the grid into R strips along y, one GPU (MPI rank) each, so every rank holds whole rows and the
# open edges stay on the first and last rank. Started without mpiexec, the run starts itself on R ranks.
gpus = get(config, "gpus", 1)
started_by_mpiexec = any(haskey(ENV, v) for v in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK"))
if gpus > 1 && !started_by_mpiexec
    julia = `$(Base.julia_cmd()) --threads=$(Threads.nthreads()) --project=$(Base.active_project())`
    run(addenv(`$(MPI.mpiexec()) -n $gpus $julia $PROGRAM_FILE $ARGS`, "JULIA_CUDA_MEMORY_POOL" => "none"))
    exit()
end

arch = config["architecture"] == "GPU" ? GPU() : CPU()
if gpus > 1
    arch = Distributed(arch; partition = Partition(y = gpus))
    arch.local_rank > 0 && global_logger(ConsoleLogger(stderr, Warn))
end

# ## Grid
#
# Polar stereographic (ConformalConicGrid, λ₀ = −40°) over the domain of domain.jl. Open boundaries on the Atlantic
# (j = 1) and Pacific (j = Ny) edges; east/west edges are land. `spacing_km` is the largest
# spacing (at the pole; cells shrink ~15% toward the Atlantic edge).

Nz      = config["grid"]["Nz"]
spacing = config["grid"]["spacing_km"] * kilometers
z       = vertical_discretization(config["grid"]; mutable = true)

(x₁, x₂), (y₁, y₂) = domain_x, domain_y
Nx, Ny = round(Int, (x₂ - x₁) / spacing), round(Int, (y₂ - y₁) / spacing)
underlying_grid = ConformalConicGrid(arch;
                                     size               = (Nx, Ny, Nz),
                                     x                  = (x₁, x₂),
                                     y                  = (y₁, y₂),
                                     domain_projection...,
                                     z,
                                     halo = (7, 7, 7))

@info "Grid: $Nx × $Ny × $Nz, largest spacing $(spacing / 1e3) km, on $arch"

# GEBCO 2026 (15″; includes IBCAO for the Arctic). First run downloads ~7.5 GB, and regridding a new grid
# needs ~55 GB of memory (the global file is read in full); the result is cached, so later runs are quick.
# On one GPU, regrid on a CPU copy of the grid: the whole file would otherwise go to the GPU (~28 GB, too much for
# 40 GB cards).
# The cache does not depend on the architecture, so CPU and GPU runs share it.
bathymetry = Metadatum(:bottom_height; dataset = GEBCO2026(), gebco_kw...)
bathymetry_grid = arch isa Distributed ? underlying_grid : on_architecture(CPU(), underlying_grid)
bottom_height = regrid_bathymetry(bathymetry_grid, bathymetry;
                                  minimum_depth = 15,
                                  interpolation_passes = 2,
                                  major_basins = 1)

grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(Array(interior(bottom_height, :, :, 1)));
                            active_cells_map = true)

# ## GLORYS dates and region
#
# Daily means (centred at noon), with one extra day before the start date and after the end of the run as
# margin, where GLORYS has them (it starts on 1993-01-01). Time counts from 00:00 on dates[1], and the run
# starts at noon on the start date, dates[start_index].

dataset    = GLORYSDaily()
available  = all_dates(dataset, :temperature)
start_date = DateTime(config["time"]["start_date"])
run_days   = ceil(Int, config["time"]["stop_hours"] / 24)
dates      = max(start_date - Day(1), first(available)) : Day(1) : min(start_date + Day(max(run_days, 1) + 1), last(available))
start_index = findfirst(==(start_date), dates)
isnothing(start_index) && error("start_date $start_date is outside the GLORYS record ($(first(available)) to $(last(available))).")
start_time  = (start_index - 1) * days + 12hours
last_noon   = (length(dates) - 1) * days + 12hours
start_time + config["time"]["stop_hours"] * hours ≤ last_noon ||
    error("The run ends after the last GLORYS daily mean ($(last(available))); use an earlier start_date or a shorter run.")

region  = BoundingBox(longitude = (-180, 180), latitude = (φ_south, 90))
