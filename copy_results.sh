#!/bin/bash
# usage: bash copy_results.sh <folder with the unzipped Kaggle results>
SRC="$1"
REG=$(find "$SRC" -name model_registry.json -not -path '*/__MACOSX/*' 2>/dev/null | head -1)
if [ -z "$REG" ]; then echo "STOP: model_registry.json was not found in $SRC"; exit 1; fi
ROOT=$(dirname "$(dirname "$REG")")
echo "Results found in: $ROOT"
mkdir -p mlops results/tables results/figures models data
MISSING=0
copy() {
  if [ -e "$ROOT/$1" ]; then cp "$ROOT/$1" "$2/" && echo "copied   $1"; else echo "MISSING  $1"; MISSING=1; fi
}
cp "$ROOT"/mlops/* mlops/ && echo "copied   mlops/"
cp "$ROOT"/tables/* results/tables/ && echo "copied   tables/"
cp "$ROOT"/figures/* results/figures/ && echo "copied   figures/"
copy split_rsna_20k.csv data
for f in B_final.keras A_classical.joblib C_stage2.keras BL_resnet50.keras; do copy "models/$f" models; done
for f in handcrafted_features.npz images_raw_224.npy images_fixed_224.npy; do copy "$f" data; done
if [ -e "$ROOT/mlflow_export.zip" ]; then cp "$ROOT/mlflow_export.zip" "$HOME/Downloads/" && echo "copied   mlflow_export.zip to Downloads"; else echo "MISSING  mlflow_export.zip"; MISSING=1; fi
if [ $MISSING = 0 ]; then echo "ALL FILES COPIED"; else echo "SOME FILES ARE MISSING, see the lines above"; fi
