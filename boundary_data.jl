using Oceananigans
using Oceananigans.Units: Time
using Oceananigans.OrthogonalSphericalShellGrids: ConformalConicGrid
using Oceananigans.OutputReaders: InMemory
using Adapt: Adapt
using JLD2: jldopen

# GLORYS is only needed near the two open edges: the Atlantic edge (j = 1) and the Pacific edge (j = Ny).
# The strips of `boundary_rows` grid rows along these edges are written once by `prepare_boundaries.jl`,
# with the velocities already rotated into the grid frame. `panarctic.jl` reads them back with a few days
# in memory, instead of GLORYS on the whole region for every day of the run.

const boundary_rows = 12   # covers the open-boundary stencils

"""
    boundary_strip_grid(arch, edge; x, y, size, z, halo)

Return the rows of the pan-Arctic grid with projected extent `x`, `y` and `size = (Nx, Ny, Nz)`
that lie along `edge` (`:atlantic` or `:pacific`). The strip's cells coincide with those of the full grid.
"""
function boundary_strip_grid(arch, edge; x, y, size, z, halo)
    Nx, Ny, Nz = size
    Δy = (y[2] - y[1]) / Ny
    strip_y = edge == :atlantic ? (y[1], y[1] + boundary_rows * Δy) : (y[2] - boundary_rows * Δy, y[2])

    return ConformalConicGrid(arch;
                              size = (Nx, boundary_rows, Nz),
                              x, y = strip_y, z, halo,
                              domain_projection...)   # domain.jl
end

boundary_data_path(dir, edge) = joinpath(dir, "glorys_$(edge)_boundary.jld2")

"""
    EdgeTimeSeries(atlantic, pacific, Ny, time_offset)

GLORYS data on the two edge strips, indexed like a time series on a grid of `Ny` rows (one rank's rows on several
GPUs): row `j` reads the Atlantic strip for `j ≤ boundary_rows` and the Pacific strip otherwise. Rows beyond the
strips and the halo rows `j < 1` and `j > Ny` read the nearest strip row. `time_offset` (s) is added to the model
time, because the strips count time from their own first day.
"""
struct EdgeTimeSeries{A, P, FT}
    atlantic :: A
    pacific :: P
    Ny :: Int
    time_offset :: FT
end

Adapt.adapt_structure(to, e::EdgeTimeSeries) =
    EdgeTimeSeries(Adapt.adapt(to, e.atlantic), Adapt.adapt(to, e.pacific), e.Ny, e.time_offset)

Oceananigans.location(e::EdgeTimeSeries) = Oceananigans.location(e.atlantic)

Base.summary(e::EdgeTimeSeries) = string("EdgeTimeSeries of ", summary(e.atlantic))
Base.show(io::IO, e::EdgeTimeSeries) = print(io, summary(e))

@inline function Base.getindex(e::EdgeTimeSeries, i, j, k, time::Time)
    t = Time(time.time + e.time_offset)
    if j ≤ boundary_rows
        return @inbounds e.atlantic[i, max(j, 1), k, t]
    else
        jᵖ = min(max(j - (e.Ny - boundary_rows), 1), boundary_rows)
        return @inbounds e.pacific[i, jᵖ, k, t]
    end
end

"""
    EdgeTimeSeries(dir, name, atlantic_grid, pacific_grid, Ny; time_offset = 0, time_indices_in_memory = 4)

Read the time series `name` written by `prepare_boundaries.jl` to `dir`, keeping
`time_indices_in_memory` days in memory on the strips' architecture.
"""
function EdgeTimeSeries(dir, name, atlantic_grid, pacific_grid, Ny; time_offset = 0, time_indices_in_memory = 4)
    Ny > boundary_rows || error("each rank needs more than $boundary_rows rows of the grid, found $Ny")
    paths = (boundary_data_path(dir, :atlantic), boundary_data_path(dir, :pacific))
    Nt = minimum(path -> jldopen(file -> length(keys(file["timeseries/t"])), path), paths)
    backend = InMemory(min(time_indices_in_memory, Nt))
    atlantic = FieldTimeSeries(paths[1], name; grid = atlantic_grid, backend)
    pacific  = FieldTimeSeries(paths[2], name; grid = pacific_grid,  backend)
    return EdgeTimeSeries(atlantic, pacific, Ny, convert(eltype(atlantic_grid), time_offset))
end

"""
    FaceAverage{D}(series)

`series` (cell centred) averaged onto the faces in direction `D` (1: x faces, for u; 2: y faces, for v), as
`@at` does for the full fields in Nora's panarctic.jl. Needed by the edge conditions on the u and v faces.
"""
struct FaceAverage{D, S}
    series :: S
end

FaceAverage{D}(series) where D = FaceAverage{D, typeof(series)}(series)

Adapt.adapt_structure(to, f::FaceAverage{D}) where D = FaceAverage{D}(Adapt.adapt(to, f.series))

@inline Base.getindex(f::FaceAverage{1}, i, j, k, t) = (f.series[max(i - 1, 1), j, k, t] + f.series[i, j, k, t]) / 2
@inline Base.getindex(f::FaceAverage{2}, i, j, k, t) = (f.series[i, j - 1, k, t] + f.series[i, j, k, t]) / 2

# Oceananigans finds the two FieldTimeSeries inside an EdgeTimeSeries (also inside FaceAverage) and moves their
# in-memory windows to the model time, but getindex above reads them at model time + time_offset. With a non-zero
# offset the window lags behind the time that is read: in 2010 (offset −1.5 days) the Pacific edge read 0 °C water
# from step 218 on and the run blew up; in 1993 (offset −0.5 days) it periodically read a wrong day. Fix: hand
# Oceananigans wrappers that move each window to model time + time_offset.
struct OffsetFieldTimeSeries{F, T}
    fts    :: F
    offset :: T
end

Oceananigans.OutputReaders.extract_field_time_series(e::EdgeTimeSeries) =
    (OffsetFieldTimeSeries(e.atlantic, e.time_offset), OffsetFieldTimeSeries(e.pacific, e.time_offset))

Oceananigans.OutputReaders.update_field_time_series!(o::OffsetFieldTimeSeries, t::Time) =
    Oceananigans.OutputReaders.update_field_time_series!(o.fts, Time(t.time + o.offset))

Oceananigans.OutputReaders.update_field_time_series!(o::OffsetFieldTimeSeries, t₁::Time, t₂::Time) =
    Oceananigans.OutputReaders.update_field_time_series!(o.fts, Time(t₁.time + o.offset), Time(t₂.time + o.offset))
