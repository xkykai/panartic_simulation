#!/bin/bash
# Observations for animate_sea_ice.jl:
#   OSI SAF sea ice concentration climate data record (OSI-450-a: 1978–2020; 25 km EASE2 grid, daily at 12:00),
#   NASA Blue Marble Next Generation (2004, monthly, 5400 x 2700).
#
#   bash animation/download_observations.sh [first day] [last day]      (default: 2010-09-30 to 2012-10-02)
#
# Files go to OSISAF_DIR (default ~/OSISAF_data) and BLUEMARBLE_DIR (default ~/BlueMarble_data); existing ones are kept.

first_day=${1:-2010-09-30}
last_day=${2:-2012-10-02}
osisaf_dir=${OSISAF_DIR:-$HOME/OSISAF_data}
bluemarble_dir=${BLUEMARBLE_DIR:-$HOME/BlueMarble_data}
mkdir -p $osisaf_dir $bluemarble_dir

# fetch <file> <url>: download unless the file exists; report a failed download
fetch() {
  [ -s "$1" ] && return
  curl -sSf --retry 3 -o "$1.part" "$2" && mv "$1.part" "$1" || echo "failed: $2" >&2
}

d=$first_day
while [[ ! "$d" > "$last_day" ]]; do
  f=ice_conc_nh_ease2-250_cdr-v3p0_${d//-/}1200.nc
  fetch $osisaf_dir/$f https://thredds.met.no/thredds/fileServer/osisaf/met.no/reprocessed/ice/conc_450a_files/${d:0:4}/${d:5:2}/$f
  d=$(date -I -d "$d + 1 day")
done

m=1
for month in january february march april may june july august september october november december; do
  f=world.topo.bathy.2004$(printf %02d $m).3x5400x2700.jpg
  fetch $bluemarble_dir/$f https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/bmng-topography-bathymetry/$month/$f
  m=$((m + 1))
done
