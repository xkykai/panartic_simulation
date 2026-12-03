# Downloads the GLORYS days that prepare_boundaries.jl reads, one request per month, variable and box, and splits them
# into the daily files it looks for (same names, variables and attributes). Needs Copernicus Marine credentials.
#
#   julia +1.13 --project=. download_glorys.jl [config.toml]      (default: config.toml)
#
# Environment variable: PART=p/n downloads every n-th month request from the p-th, for several downloads at once.

include("config.jl")
include("domain.jl")   # the download boxes

using NumericalEarth, CopernicusMarine, Downloads
using NumericalEarth.DataWrangling: metadata_path
using NumericalEarth.DataWrangling.GLORYS: start_date_str, end_date_str
using NumericalEarth.DataWrangling.NCDatasets: NCDataset, defDim, defVar, dimnames

dataset   = GLORYSDaily()
variables = (:temperature, :salinity, :u_velocity, :v_velocity, :free_surface)
regions   = (atlantic_region, bering_west_region, bering_east_region)
months    = [filter(date -> yearmonth(date) == month, strip_dates) for month in unique(yearmonth.(strip_dates))]
requests  = [(name, region, days) for name in variables, region in regions, days in months]
part, parts = parse.(Int, split(get(ENV, "PART", "1/1"), "/"))

daily_path(name, region, date) = metadata_path(Metadatum(name; date, region, dataset, glorys_kw...))

function split_month(monthly, name, region, days)
    NCDataset(monthly) do source
        packed = Dict(vname => Array(variable.var) for (vname, variable) in source)   # values as stored in the file
        for (n, date) in enumerate(days)
            source["time"][n] == date || error("$monthly: record $n is $(source["time"][n]), expected $date")
            path = daily_path(name, region, date)
            NCDataset("$path.part", "c") do daily
                foreach(((dim, len),) -> defDim(daily, dim, dim == "time" ? 1 : len), source.dim)
                foreach(((key, value),) -> daily.attrib[key] = value, source.attrib)
                for (vname, variable) in source
                    dims = dimnames(variable)
                    t = findfirst(==("time"), dims)
                    out = defVar(daily, vname, eltype(packed[vname]), dims; attrib = copy(variable.attrib))
                    out.var[:] = isnothing(t) ? packed[vname] : selectdim(packed[vname], t, n:n)
                end
            end
            mv("$path.part", path; force = true)
        end
    end
end

# The initial state: the whole region on the start date
if part == 1
    initial_date = DateTime(config["time"]["start_date"])
    initial_region = BoundingBox(longitude = (-180, 180), latitude = (φ_south, 90))
    foreach(name -> Downloads.download(Metadata(name; dates = initial_date:Day(1):initial_date, dataset,
                                                 region = initial_region, glorys_kw...)),
            (variables..., :sea_ice_thickness, :sea_ice_concentration))
end

for (name, region, days) in requests[part:parts:end]
    all(date -> isfile(daily_path(name, region, date)), days) && continue
    tmp = mktempdir(mkpath(dirname(daily_path(name, region, first(days)))))
    metadatum = Metadatum(name; date = first(days), region, dataset, dir = tmp)
    Downloads.download(metadatum; start_datetime = start_date_str(days), end_datetime = end_date_str(days),
                       output_filename = "month.nc", output_directory = tmp)
    split_month(joinpath(tmp, "month.nc"), name, region, days)
    rm(tmp; recursive = true)
    @info "GLORYS $name, $(Date(first(days))) to $(Date(last(days))), $(region.longitude)° E, $(region.latitude)° N"
end
