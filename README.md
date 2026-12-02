# panarctic_simulation

Pan-Arctic coupled ocean–sea ice simulation: an [Oceananigans](https://github.com/CliMA/Oceananigans.jl) ocean and
[ClimaSeaIce](https://github.com/CliMA/ClimaSeaIce.jl) sea ice (with snow), coupled with
[NumericalEarth](https://github.com/NumericalEarth/NumericalEarth.jl), driven by the JRA55 atmosphere, started from
GLORYS and nested in GLORYS along the open Atlantic and Pacific edges. Same layout as Nora Loose's
[PanArcticShenanigans](https://github.com/NoraLoose/PanArcticShenanigans), on a pinned, tested set of package versions.

The default `config.toml` is a 1/12° (9 km), 50-level run: 30 days from 1 October 2010.

## Requirements

- **Julia 1.13** via [juliaup](https://github.com/JuliaLang/juliaup) (`juliaup add 1.13`; the commands below use
  `julia +1.13`). `Manifest.toml` is written by 1.13.
- **A GPU** with ≥ 16 GB for 50 levels (uses 12 GB) or ≥ 24 GB for 100 levels (uses 20 GB).
- **A Copernicus Marine account** ([marine.copernicus.eu](https://marine.copernicus.eu)) for GLORYS, exported in the
  shell you submit from:
  `export COPERNICUSMARINE_SERVICE_USERNAME=... COPERNICUSMARINE_SERVICE_PASSWORD=...`
- **Internet on the nodes that run both steps.** The strips download GLORYS near the edges; the first model run
  downloads the GLORYS initial state, GEBCO (~7.5 GB) and JRA55 for the run period. All downloads are cached.
- **~55 GB of CPU memory** the first time a run uses a new grid (regridding GEBCO; cached afterwards).
- **Disk:** downloads tens of GB, boundary strips ~1.3 GB per edge per month (50 levels), output ~30 MB per simulated
  day, restart files ~3.6 GB each. Put all of it on scratch (see Configs).

Package versions are pinned: NumericalEarth 0.9.2, Oceananigans 0.116.1, ClimaSeaIce at commit
[`e91d722`](https://github.com/CliMA/ClimaSeaIce.jl/commit/e91d72258c0eda5f4f27cc6355eaff7310e1adbc), CUDA 6.4.2
(`Project.toml`), and every other package in `Manifest.toml`.

## Running

Submit everything from the repo root, and use the same config file for both steps.

```bash
julia +1.13 --project=. -e 'using Pkg; Pkg.instantiate()'   # once (needs GitHub for ClimaSeaIce)
cp config.toml my.toml                                       # edit the paths (and dates) in my.toml
mkdir -p logs

# 1. GLORYS strips along the two open edges (CPU). Both must finish before step 2.
sbatch slurm/prepare_boundaries.sbatch atlantic my.toml
sbatch slurm/prepare_boundaries.sbatch pacific  my.toml

# 2. The run (GPU)
sbatch slurm/run.sbatch my.toml
```

First edit the partition and account in `slurm/*.sbatch` (and `--gres` if your cluster names GPUs differently).
Without Slurm, the same commands are `EDGES=atlantic julia +1.13 --project=. prepare_boundaries.jl my.toml` and
`julia +1.13 --threads=4 --project=. panarctic.jl my.toml`.

**Several GPUs.** With `gpus = R` in the config, `panarctic.jl` starts itself on R MPI ranks and splits the grid into R
strips along y, one GPU each (`sbatch slurm/run_8gpu.sbatch my.toml` for the 8 GPUs of one node). This needs a
CUDA-aware MPI: `LocalPreferences.toml` selects MPItrampoline, and the script sources `MPI_ENV` to point it at your MPI
library. Each rank writes its own output files (`*_rank0.jld2`, ...).

## Configs

| file | grid | levels | time step | period |
|---|---|---|---|---|
| `config.toml` | 9 km (1/12°), 766 × 756 | 50 | 3 min | 30 days from 2010-10-01 |
| `config_oct2010_9km_nz100.toml` | 9 km (1/12°), 766 × 756 | 100 | 3 min | 30 days from 2010-10-01 |
| `config_oct2010_2yr_9km_nz100_8gpu.toml` | 9 km (1/12°), 766 × 756, 8 GPUs | 100 (1.5 m top cell, 5500 m) | 6 min | 2 years from 2010-10-01 |

Set these in your copy:

- `[paths] data_dir`: where downloads are cached (default `""` is inside `~/.julia`; `glorys_dir`, `jra55_dir` and
  `gebco_dir` override it for one dataset), `output_dir`: model output, and `[boundary_data] dir`: the strips. Use
  scratch for all.
  For a `glorys_dir` shared between runs, set `[boundary_data] keep_downloads = true`.
- `[grid] top_cell_m`: thickness of the top cell; without it the levels are stretched with scale `depth / 4`.
- `[time] start_date` and `stop_hours`, and `[boundary_data] start_date` (normally the same date). The strips cover
  exactly the config's period, so after changing dates or the grid (`spacing_km`, `Nz`, `depth`, `top_cell_m`), build new strips in a new
  `[boundary_data] dir`. The period must lie within GLORYS and JRA55.

## A three-year run

1. In your config: `stop_hours = 26304` (1 Oct 2010 noon to 1 Oct 2013 noon), new `output_dir` and strip `dir`.
2. Strips: ~36 h per edge, so split each edge into parts by day index (day 1 = `[boundary_data] start_date`); the
   parts of one edge must run one after another (they write to the same file), the two edges in parallel:
   ```bash
   for e in atlantic pacific; do
     j=$(DAYS=1:370    sbatch --parsable slurm/prepare_boundaries.sbatch $e my.toml)
     j=$(DAYS=371:740  sbatch --parsable -d afterok:$j slurm/prepare_boundaries.sbatch $e my.toml)
         DAYS=741:1097 sbatch -d afterok:$j slurm/prepare_boundaries.sbatch $e my.toml
   done
   ```
3. The run takes ~2.5 days on an A100 (~1.5 on an H100; set `dt_minutes = 5` for ~40% less). If your wall-time limit is shorter, chain jobs; each resumes from the latest
   restart file (`[checkpoint] interval_days`; use e.g. 90 for long runs and delete older restart files):
   ```bash
   j=$(sbatch --parsable slurm/run.sbatch my.toml)
   for i in 1 2 3; do j=$(sbatch --parsable -d afterany:$j slurm/run.sbatch my.toml); done
   ```
   Each resubmission spends ~30 min starting up; extra jobs after the run has finished end right away.

## Cost (measured at 1/12°)

| | GPU memory | A100, per simulated day | H100, per simulated day | 3 years, A100 / H100 |
|---|---|---|---|---|
| 50 levels, 3-min step | 12 GB | 3.3 min | 2.0 min | ~2.5 / ~1.5 days |
| 50 levels, 5-min step | 12 GB | ~2 min | 1.2 min | ~1.5 days / ~22 h |
| 100 levels, 3-min step | 20 GB | 4.5 min | ~2.8 min (estimate) | ~3.4 / ~2.1 days |

Start-up adds ~25–35 min per job (including compiling). Time step: 3 minutes is tested over 30 days; 5 minutes over
5 days (50 levels); 10 minutes blows up in the first hour.

## Output

In `output_dir`, every `[output] interval_hours` (default daily): `arctic_ocean_surface.jld2` (T, S, speed near the
surface), `arctic_sea_ice_surface.jld2` (ice thickness, concentration, snow, ice velocity, albedo),
`arctic_sea_ice_fluxes.jld2` (radiation and heat fluxes over the ice), and `checkpoint_iteration*.jld2` restart files.

## Movie

`visualization/movie.jl` makes a movie of the run's sea-ice concentration next to the satellite observations (OSI SAF),
with the observed ice edge in red on the model map and the ice extent of both below. It has its own package
environment (plotting packages are kept out of the run's environment) and runs on a CPU node with internet:

```bash
julia +1.13 --project=visualization -e 'using Pkg; Pkg.instantiate()'           # once
julia +1.13 --project=visualization visualization/movie.jl my.toml              # movie of the whole run
julia +1.13 --project=visualization visualization/movie.jl my.toml 2010-10-20   # a still of one day
```

It reads `arctic_sea_ice_surface.jld2` in `output_dir` and writes `<output_dir>/movie/`. Missing observations are
downloaded into `observations/` (set `[visualization] observations_dir` in the config to put them elsewhere): daily
OSI SAF ice concentration (OSI-450-a, available 1978–2020, ~1 MB per day) and the 12 monthly Blue Marble images of NASA
Earth Observatory for the land (~30 MB). A three-year movie takes about 20 minutes with 4 cores and 24 GB of memory.

## Files

| file | what |
|---|---|
| `panarctic.jl` | the run: ocean, sea ice, forcing, open boundaries, output |
| `setup.jl`, `config.jl`, `domain.jl` | config, grid, bathymetry, GLORYS dates; the domain (shared with `prepare_boundaries.jl`) |
| `prepare_boundaries.jl`, `boundary_data.jl` | writing and reading the GLORYS strips along the open edges |
| `albedo_formulations.jl` | the surface-type sea ice albedo (`[albedo] scheme = "surface_type"`) |
| `jra55_read_fix.jl` | workaround for a NumericalEarth bug for runs that do not start on 1 January (from Nora's repo) |
| `distributed_conformal_conic_grid.jl` | the grid on several GPUs (`ConformalConicGrid` on a `Distributed` architecture) |
| `visualization/movie.jl` | the movie of sea-ice concentration against OSI SAF (own environment in `visualization/`) |
| `prefetch_fix.jl` | [NumericalEarth.jl#974](https://github.com/NumericalEarth/NumericalEarth.jl/pull/974) (approved, not yet released), for `prefetch = true` |

`[atmosphere] prefetch = true` loads the next JRA55 window in the background while the model runs
([NumericalEarth.jl#890](https://github.com/NumericalEarth/NumericalEarth.jl/pull/890)); it needs `--threads=4`
(set in `slurm/run.sbatch`). Tested: identical results with and without it; at 1/12° it gains no measurable speed
(reading JRA55 is not the slow part), so `prefetch = false` with a single thread is fine too. Remove `prefetch_fix.jl` once
a NumericalEarth release contains #974.
Sea-ice parameters not in the config keep the defaults in `panarctic.jl` (`ice_parameter(...)`); any of them can be
set in `[sea_ice]` (albedos in `[albedo]`).

## Animation

`animation/animate_sea_ice.jl` makes a movie of the daily sea ice concentration, model next to the OSI SAF climate
data record (OSI-450-a) over NASA Blue Marble, with the OSI SAF 15% ice edge on the model and the ice extent of both:

```bash
julia +1.13 --project=animation -e 'using Pkg; Pkg.instantiate()'
bash animation/download_observations.sh 2010-09-30 2012-10-02          # OSI SAF and Blue Marble, ~1 GB
julia +1.13 --project=animation animation/animate_sea_ice.jl <output_dir> movie.mp4
```

It reads `arctic_grid.jld2` and the sea ice output that `panarctic.jl` writes to `output_dir`, one frame per
snapshot, so the run needs daily output (`[output] interval_hours = 24`).
