#!/bin/bash
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
export KMP_DUPLICATE_LIB_OK=TRUE
run() { [ -f "runs/$1/scores.csv" ] || $PY scripts/train.py "data/$2" data/crops "runs/$1" "$3" "${4:-0}"; }

$PY scripts/make_dataset.py data/manifest.csv data/checked.csv data/dataset.csv clean
$PY scripts/make_dataset.py data/manifest.csv data/checked.csv data/dataset_raw.csv raw
run pretrained dataset.csv pretrained
[ -f runs/baseline/scores.csv ] || $PY scripts/baseline.py data/dataset.csv data/crops runs/baseline
run scratch dataset.csv scratch
run pretrained_raw dataset_raw.csv pretrained

if [ "$1" = hard ]; then
  $PY scripts/make_dataset.py data/manifest.csv data/checked.csv data/dataset_hard.csv hard data/mined.csv
  run pretrained_hn dataset_hard.csv pretrained
  for s in 1 2; do
    run pretrained_s$s dataset.csv pretrained $s
    run pretrained_raw_s$s dataset_raw.csv pretrained $s
    run pretrained_hn_s$s dataset_hard.csv pretrained $s
  done
fi
