#!/bin/sh
# Week 2: transfer test of the week-1 parameters to a second SO-101 dataset, in a throwaway container.
# Run from the repo root. Writes out/results_week2.json and out/week2.png.
#   WEEK1_DATA  directory of lerobot/svla_so101_pickplace (week-1 dataset)
#   WEEK2_DATA  directory of youliangtan/so101-table-cleanup (meta/ and data/chunk-000/ parquet)
# Usage: WEEK1_DATA=data/svla_so101_pickplace WEEK2_DATA=data/so101-table-cleanup sh run_week2.sh
set -eu
: "${WEEK1_DATA:?set WEEK1_DATA}"
: "${WEEK2_DATA:?set WEEK2_DATA}"
DOCKER="${DOCKER:-docker}"
DATASET_ID="youliangtan/so101-table-cleanup@f9b5e3f004d4dceee8bc8efbaf55cd013e46b707"
"$DOCKER" run --rm --name so101sysid-week2 --cpus 2 --memory 3g -v "$PWD":/w \
  -v "$(cd "$WEEK1_DATA" && pwd)":/data1:ro -v "$(cd "$WEEK2_DATA" && pwd)":/data2:ro -w /w \
  -e PIP_CACHE_DIR=/w/.pip-cache -e PYTHONUSERBASE=/w/.pyuser -e MPLCONFIGDIR=/tmp python:3.11-slim sh -c "
  pip install -q --user mujoco numpy pandas pyarrow matplotlib &&
  python -m unittest discover -s tests &&
  python week2.py gate --week1-data /data1 --week1-results out/results.json \
    --data-dir /data2 --dataset-id $DATASET_ID \
    --out out/results_week2.json --plot out/week2.png &&
  python week2.py refit --week1-data /data1 --seed 1 --out out/results_week2.json &&
  python week2.py refit --week1-data /data1 --seed 2 --out out/results_week2.json &&
  python week2.py refit --week1-data /data1 --seed 0 --kp-max 10000 --out out/results_week2.json"
