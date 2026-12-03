# ConformalConicGrid on a `Distributed` architecture. Each rank builds its own cells of the global grid on its child
# architecture: the projection is analytic, so the local coordinates and metrics, halos included, equal those of the
# global grid.

using Oceananigans.Grids: Bounded, OrthogonalSphericalShellGrid, architecture, constructor_arguments, halo_size, topology
using Oceananigans.Architectures: child_architecture
using Oceananigans.DistributedComputations: Distributed, local_size, insert_connected_topology, concatenate_local_sizes
using Oceananigans.OrthogonalSphericalShellGrids: ConformalConic

import Oceananigans.OrthogonalSphericalShellGrids: ConformalConicGrid
import Oceananigans.DistributedComputations: reconstruct_global_grid
import Oceananigans.Grids: with_halo

const DistributedConformalConicGrid =
    OrthogonalSphericalShellGrid{<:Any, <:Any, <:Any, <:Any, <:Any, <:ConformalConic, <:Any, <:Any, <:Any, <:Any, <:Distributed}

cells_before(N, R, r) = sum(local_size(N, R, s) for s in 1:r-1; init = 0)

function distribute(grid, arch::Distributed)
    (Rx, Ry, _), (ri, rj, _) = arch.ranks, arch.local_index
    TX = insert_connected_topology(Bounded, Rx, ri)
    TY = insert_connected_topology(Bounded, Ry, rj)
    TZ = topology(grid, 3)

    names = (:λᶜᶜᵃ, :λᶠᶜᵃ, :λᶜᶠᵃ, :λᶠᶠᵃ, :φᶜᶜᵃ, :φᶠᶜᵃ, :φᶜᶠᵃ, :φᶠᶠᵃ, :z,
             :Δxᶜᶜᵃ, :Δxᶠᶜᵃ, :Δxᶜᶠᵃ, :Δxᶠᶠᵃ, :Δyᶜᶜᵃ, :Δyᶠᶜᵃ, :Δyᶜᶠᵃ, :Δyᶠᶠᵃ,
             :Azᶜᶜᵃ, :Azᶠᶜᵃ, :Azᶜᶠᵃ, :Azᶠᶠᵃ)

    return OrthogonalSphericalShellGrid{TX, TY, TZ}(arch, grid.Nx, grid.Ny, grid.Nz, grid.Hx, grid.Hy, grid.Hz, grid.Lz,
                                                    (getproperty(grid, name) for name in names)...,
                                                    grid.radius, grid.conformal_mapping)
end

# `size`, `x` and `y` describe the global grid; the partition in z must be 1.
function ConformalConicGrid(arch::Distributed, FT::DataType = Oceananigans.defaults.FloatType; size, x, y, kw...)
    Nx, Ny, _ = size
    nx, ny, nz = local_size(arch, size)
    i₀ = cells_before(Nx, arch.partition.x, arch.local_index[1])
    j₀ = cells_before(Ny, arch.partition.y, arch.local_index[2])
    Δx = (x[2] - x[1]) / Nx
    Δy = (y[2] - y[1]) / Ny

    local_grid = ConformalConicGrid(child_architecture(arch), FT; size = (nx, ny, nz),
                                    x = (x[1] + i₀ * Δx, x[1] + (i₀ + nx) * Δx),
                                    y = (y[1] + j₀ * Δy, y[1] + (j₀ + ny) * Δy), kw...)

    return distribute(local_grid, arch)
end

function serial_arguments(grid::DistributedConformalConicGrid)
    _, kw = constructor_arguments(grid)
    kw[:topology] = (Bounded, Bounded, topology(grid, 3))
    kw[:warn] = false
    return kw
end

function with_halo(halo, grid::DistributedConformalConicGrid)
    arch = architecture(grid)
    local_grid = ConformalConicGrid(child_architecture(arch), eltype(grid); serial_arguments(grid)..., halo)
    return distribute(local_grid, arch)
end

function reconstruct_global_grid(grid::DistributedConformalConicGrid)
    arch = architecture(grid)
    nx, ny, _ = concatenate_local_sizes(size(grid), arch)
    ri, rj, _ = arch.local_index
    map = grid.conformal_mapping
    x₁ = map.x₁ - sum(nx[1:ri-1]) * map.Δx
    y₁ = map.y₁ - sum(ny[1:rj-1]) * map.Δy

    return ConformalConicGrid(child_architecture(arch), eltype(grid); serial_arguments(grid)...,
                              size = (sum(nx), sum(ny), grid.Nz),
                              x = (x₁, x₁ + sum(nx) * map.Δx),
                              y = (y₁, y₁ + sum(ny) * map.Δy),
                              halo = halo_size(grid))
end
