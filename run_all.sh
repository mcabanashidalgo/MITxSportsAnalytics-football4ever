#!/usr/bin/env bash
# End-to-end: raw DFL XML -> Codabench-format data -> features -> validation -> final models -> figures -> pre-upload check.
# Usage: ./run_all.sh RAW_XML_DIR WORK_DIR STARTING_KIT_DIR PUBLIC_DATA_DIR
#   RAW_XML_DIR      the 18 DFL files (matchinformation, events_raw, positions_raw_observed for six matches)
#   WORK_DIR         scratch space (about 4 GB): parsed XML cache, rebuilt data, feature tables
#   STARTING_KIT_DIR the course starting kit (starting_kit_v2), for the official ingestion/scoring programs
#   PUBLIC_DATA_DIR  the unzipped public_data.zip (match J03WMX in Codabench format)
# About 50 minutes on 2 CPU cores.
set -euo pipefail
RAW=$1; WORK=$2; KIT=$3; PUB=$4
HERE=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
mkdir -p "$WORK"/{parsed,data,features,features_swap}

echo "== 1/7 rebuild the Codabench data format from raw XML (all matches found in $RAW)"
python "$HERE/pipeline/build_dataset.py" --raw-xml-dir "$RAW" --parsed-dir "$WORK/parsed" --out "$WORK/data"

echo "== 2/7 check the rebuild against the official public match"
python "$HERE/pipeline/verify_dataset.py" "$PUB" "$WORK/data/J03WMX" | tee "$HERE/results/verify_dataset_J03WMX.txt" | tail -1

echo "== 3/7 feature tables (the submission's own feature code)"
for d in "$WORK"/data/*/; do m=$(basename "$d"); python "$HERE/pipeline/extract_features.py" "$WORK/data" "$m" "$WORK/features/$m.npz"; done
# the same windows with home and away exchanged: extra training rows for the control model (team-swap augmentation)
for d in "$WORK"/data/*/; do m=$(basename "$d"); python "$HERE/pipeline/extract_features.py" "$WORK/data" "$m" "$WORK/features_swap/$m.npz" --swap; done

echo "== 4/7 leave-one-match-out validation with the official metrics"
python "$HERE/pipeline/evaluate_lomo.py" --features "$WORK/features" --data "$WORK/data" --out "$HERE/results" --kit "$KIT" --swap-features "$WORK/features_swap"

echo "== 5/7 final models on all matches + figures"
python "$HERE/pipeline/train.py" --features "$WORK/features" --submission "$HERE/submission" --swap-features "$WORK/features_swap"
python "$HERE/pipeline/build_event_data.py" --data "$WORK/data" --out "$WORK/event_data.npz"
python "$HERE/pipeline/train_events.py" --events "$WORK/event_data.npz" --submission "$HERE/submission" --out "$HERE/results/event_model.json"
python "$HERE/tools/official_heldout.py" --features "$WORK/features" --kit "$KIT" --public "$PUB" --swap-features "$WORK/features_swap"
python "$HERE/pipeline/make_figures.py" --results "$HERE/results" --data "$WORK/data" --out "$HERE/figures"

echo "== 6/7 football facts and what the models learned (held-out)"
python "$HERE/pipeline/football_insights.py" --data "$WORK/data" --out "$HERE/results/football_insights.json"
python "$HERE/pipeline/model_insights.py" --features "$WORK/features" --out "$HERE/results/model_insights.json"
python "$HERE/pipeline/event_analysis.py" --data "$WORK/data" --out "$HERE/results/event_analysis.json"
python "$HERE/pipeline/effort_analysis.py" --data "$WORK/data" --out "$HERE/results/effort_analysis.json"
python "$HERE/pipeline/data_audit.py" --raw "$RAW" --data "$WORK/data" --out "$HERE/results/data_audit.json"
python "$HERE/tools/export_predictions.py" --features "$WORK/features" --submission "$HERE/submission"

echo "== 7/7 package and run the official Codabench programs on the public data"
python "$HERE/tools/check_submission.py" --submission "$HERE/submission" --kit "$KIT" --data "$PUB" --zip "$HERE/submission.zip"

echo "== tests (optional, under a minute)"
F4E_PUBLIC_DATA="$PUB" F4E_KIT="$KIT" F4E_DATA="$WORK/data" python -m pytest -q "$HERE/tests" || echo "pytest not installed or a test failed: see above"
