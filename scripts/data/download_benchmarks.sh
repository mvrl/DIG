#!/usr/bin/env bash
# MP-16 training images (MP16-Pro mirror) and the classic Flickr test sets (Im2GPS3k, YFCC4k, Im2GPS).
#
#   DIG_DATA=/path/to/data scripts/data/download_benchmarks.sh            # everything
#   DIG_DATA=/path/to/data scripts/data/download_benchmarks.sh test-sets  # only the three test sets

set -euo pipefail
DATA="${DIG_DATA:?set DIG_DATA to the data root}"
WHAT="${1:-all}"

mf_fetch () {  # mf_fetch <mediafire page url> <out file>: resolve the direct link, then wget -c
  local page direct
  page=$(curl -sL -A "Mozilla/5.0" "$1")
  direct=$(grep -oP 'https://download[0-9]+\.mediafire\.com/[^"'\'' ]+' <<<"$page" | head -1) || true
  if [ -z "${direct:-}" ]; then
    direct=$(grep -oP 'data-scrambled-url="\K[^"]+' <<<"$page" | head -1 | base64 -d)
  fi
  echo "resolved: $direct"
  wget -c -O "$2" "$direct"
}

mkdir -p "$DATA"/{im2gps3k,yfcc4k,im2gps}
mf_fetch "https://www.mediafire.com/file/7ht7sn78q27o9we/im2gps3ktest.zip" "$DATA/im2gps3k/im2gps3ktest.zip"
unzip -q -n "$DATA/im2gps3k/im2gps3ktest.zip" -d "$DATA/im2gps3k"
hf download Jia-py/G3-checkpoint im2gps3k_places365.csv --local-dir "$DATA/im2gps3k"

mf_fetch "https://www.mediafire.com/file/3og8y3o6c9de3ye/yfcc4k.zip" "$DATA/yfcc4k/yfcc4k.zip"
unzip -q -n "$DATA/yfcc4k/yfcc4k.zip" -d "$DATA/yfcc4k"
hf download Jia-py/G3-checkpoint yfcc4k_places365.csv --local-dir "$DATA/yfcc4k"

wget -c -O "$DATA/im2gps/gps_query_imgs.zip" http://graphics.cs.cmu.edu/projects/im2gps/gps_query_imgs.zip
unzip -q -n "$DATA/im2gps/gps_query_imgs.zip" -d "$DATA/im2gps"
wget -c -O "$DATA/im2gps/im2gps_places365.csv" \
  https://raw.githubusercontent.com/eric-mb/GeoEstimation/original_tf/meta/im2gps_places365.csv

for d in im2gps3k yfcc4k im2gps; do
  echo "$d: $(find "$DATA/$d" -type f -not -name '*.zip' -not -name '*.csv' | wc -l) image files"
done
# the manifests use 2,997 / 4,536 / 237 of them (the Im2GPS3k zip ships a few extra files)

if [ "$WHAT" = "all" ]; then
  mkdir -p "$DATA/mp16"
  hf download Jia-py/MP16-Pro --repo-type dataset --include "metadata/*" --local-dir "$DATA/mp16"
  hf download Jia-py/MP16-Pro --repo-type dataset --local-dir "$DATA/mp16" --max-workers 8
fi
