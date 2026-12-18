#!/bin/bash
# Downloads the data of the applications and converts it, and downloads the third-party source
# that is not part of this repository. The sample of DBLP takes about five minutes.
#   ./fetch.sh [APP ...]     default: all applications; those without downloads are skipped
# Needs internet access, git, curl, gunzip, unzip and python3 with Pillow and venv; about 2 GB
# of disk. gasoptics and delaunay need numpy, h5py and scipy, which are installed into
# tools/venv. Nothing is compiled.
#   polygon    countries of Natural Earth (public domain) and the places of GeoNames with more
#              than 500 inhabitants (CC BY 4.0; updated daily, so the number varies)
#   geodesic   GeodTest.dat, the test set of GeographicLib (C. Karney)
#   steam      IF97.h of CoolProp, the reference of the check
#   cascade    OpenCV's frontal face cascade of local binary patterns, and a group photo of 1927
#              (Solvay conference, public domain); poisson uses the same photo
#   gasoptics  gas tables of RRTMGP, atmospheres and reference fluxes of RFMIP
#   transit    two source files of batman (GPL 3); the orbits of the NASA Exoplanet Archive
#              (updated often, so the number of planets varies)
#   setjoin    two source files of gpussjoin (GPL 3); the DBLP bibliography of December 2026
#   lattice    kernel.cpp of FluidX3D (its licence excludes commercial and military use); the
#              scan of a Berea sandstone of Imperial College London, from PorousMediaGan
#   flow       the photos RubberWhale of the Middlebury benchmark and their true movement
#   delaunay   uses the scan of lattice
#   swalign    UniProtKB/Swiss-Prot (swalign/fetch.sh)
#   quicksilver, mcgpu   the source of Quicksilver and of MC-GPU with its example data, with
#              the patches of this repository applied (their build.sh fetch)
# The point sets of treewalk are not downloaded; see treewalk/run.sh.
set -euo pipefail
cd "$(dirname "$0")"
APPS=${*:-polygon geodesic steam cascade poisson gasoptics transit setjoin lattice flow delaunay swalign quicksilver mcgpu}
GH=https://raw.githubusercontent.com

get() {   # get FILE URL: downloads FILE unless it is there
  [ -f "$1" ] && return
  mkdir -p "$(dirname "$1")"
  curl -fsSL -o "$1.part" "$2" && mv "$1.part" "$1"
}
venv() {
  [ -x tools/venv/bin/python ] && return
  python3 -m venv tools/venv
  tools/venv/bin/pip install -q --only-binary=:all: numpy==2.5.5 h5py==3.12.1 scipy==1.18.1
}

fetch_polygon() {
  local d=polygon/data
  get $d/countries.geojson $GH/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson
  if [ ! -f $d/cities500.txt ]; then
    get $d/cities500.zip https://download.geonames.org/export/dump/cities500.zip
    unzip -oq $d/cities500.zip -d $d && rm $d/cities500.zip
  fi
  [ -f $d/places.bin ] || python3 -I polygon/prepare.py $d/countries.geojson $d/cities500.txt $d
}
fetch_geodesic() {
  local d=geodesic/data
  [ -f $d/GeodTest.dat ] && return
  get $d/GeodTest.dat.gz https://sourceforge.net/projects/geographiclib/files/testdata/GeodTest.dat.gz/download
  gunzip -k $d/GeodTest.dat.gz
}
fetch_steam() { get steam/upstream/IF97.h $GH/CoolProp/IF97/v2.4.0/IF97.h; }
fetch_cascade() {
  local d=cascade/data
  get $d/lbpcascade_frontalface.xml $GH/opencv/opencv/4.12.0/data/lbpcascades/lbpcascade_frontalface.xml
  get $d/photo.jpg https://upload.wikimedia.org/wikipedia/commons/6/6e/Solvay_conference_1927.jpg
  [ -f $d/photo.pgm ] || python3 -I cascade/prepare.py $d/lbpcascade_frontalface.xml $d/photo.jpg $d
}
fetch_poisson() { fetch_cascade; }
fetch_gasoptics() {
  local d=gasoptics/data base=$GH/earth-system-radiation/rrtmgp-data/dd983b15da21e6c482b004c50e73f6319bffdd21
  local atmospheres=multiple_input4MIPs_radiation_RFMIP_UColorado-RFMIP-1-2_none.nc flux=rld_Efx_RTE-RRTMGP-181204_rad-irf_r1i1p1f1_gn.nc
  get $d/rrtmgp-gas-lw-g256.nc $base/rrtmgp-gas-lw-g256.nc
  get $d/$atmospheres $base/examples/rfmip-clear-sky/inputs/$atmospheres
  get $d/$flux $base/examples/rfmip-clear-sky/reference/$flux
  [ -f $d/atmosphere.bin ] && return
  venv
  tools/venv/bin/python -I gasoptics/prepare.py $d/rrtmgp-gas-lw-g256.nc $d/$atmospheres $d/$flux $d
}
fetch_transit() {
  local u=transit/upstream base=$GH/lkreidberg/batman/3c69c4381d9785cd4d06e898c2cdf83b22ffb365/c_src
  get $u/_quadratic_ld.c $base/_quadratic_ld.c
  get $u/_rsky.c $base/_rsky.c
  python3 -I transit/port.py $u/_quadratic_ld.c $u/_rsky.c $u/quadratic_ld.h
  local query="select pl_name,pl_orbper,pl_ratdor,pl_ratror,pl_orbincl,pl_orbeccen,pl_orblper from pscomppars where tran_flag=1 and pl_orbper is not null and pl_ratdor is not null and pl_ratror is not null and pl_orbincl is not null order by pl_name"
  mkdir -p transit/data
  [ -f transit/data/planets.csv ] || curl -fsSL -G -o transit/data/planets.csv --data-urlencode "format=csv" \
    --data-urlencode "query=$query" https://exoplanetarchive.ipac.caltech.edu/TAP/sync
}
fetch_setjoin() {
  local u=setjoin/upstream d=setjoin/data base=$GH/chribell/gpussjoin/9154a78bffd8122d90b1fe6be6915c062047d835/gpujoin
  get $u/scenarios.cu $base/scenarios.cu
  get $u/functions.hxx $base/functions.hxx
  python3 -I setjoin/port.py $u/scenarios.cu $u/functions.hxx $u/scenario_a.h
  mkdir -p $d
  if [ ! -f $d/dblp.txt ]; then
    curl -fsSL https://dblp.org/xml/release/dblp-2026-12-01.xml.gz | python3 -I setjoin/sample.py 400000 > $d/dblp.txt.part
    mv $d/dblp.txt.part $d/dblp.txt
  fi
  [ -f $d/sets.bin ] || python3 -I setjoin/prepare.py $d/dblp.txt $d
}
fetch_lattice() {
  local u=lattice/upstream d=lattice/data
  get $u/kernel.cpp $GH/ProjectPhysX/FluidX3D/abdc306b573c0869f638def4075667cec3826bd5/src/kernel.cpp
  python3 -I lattice/port.py $u/kernel.cpp $u/stream_collide.h
  [ -f $d/rock.bin ] && return
  get $d/berea.zip $GH/LukasMosser/PorousMediaGan/14775b026b59f04d8bd235cb55a68142c519639e/data/berea/original/raw/berea.zip
  unzip -oq $d/berea.zip -d $d
  python3 -I lattice/prepare.py $d/berea.tif $d
}

fetch_flow() {
  local d=flow/data f
  for f in RubberWhale1.png RubberWhale2.png RubberWhale.flo; do get $d/$f $GH/opencv/opencv_extra/4.12.0/testdata/cv/optflow/$f; done
  [ -f $d/second.pgm ] || python3 -I flow/prepare.py $d/RubberWhale1.png $d/RubberWhale2.png $d
}
fetch_delaunay() {
  local d=delaunay/data
  [ -f $d/rock.bin ] && return
  fetch_lattice
  venv
  mkdir -p $d
  tools/venv/bin/python -I delaunay/prepare.py lattice/data/rock.bin $d/rock.bin
}

fetch_swalign() { [ -f swalign/data/uniprot_sprot.fasta.gz ] || swalign/fetch.sh; }
fetch_quicksilver() { quicksilver/build.sh fetch; }
fetch_mcgpu() { mcgpu/build.sh fetch; }

for app in $APPS; do
  case $app in igamma|impvol|kepler|twoway|skew|xsbench|rsbench|mcml|pilots|treewalk) continue ;; esac   # nothing to download
  [ "$(type -t "fetch_$app")" = function ] || { echo "unknown application $app" >&2; exit 1; }
  "fetch_$app"
done
echo "data ready"
