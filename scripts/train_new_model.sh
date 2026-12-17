#!/usr/bin/env bash
# TabFM-Logit on the predictions of a foundation model added with
# tabfm_logit/fm/new_model.py: 10 training-bootstrap replicates on all five splits (CPU).
# Cells without predictions are skipped with a note; finished runs are kept.
#   PARALLEL=6 bash scripts/train_new_model.sh tabpfn35
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
M=${1:?model name}
jobs=()
for ds in swissmetro_resp lpmc_hh iot_wearables swissmetro lpmc; do
  tag=xfit5
  for t in gxfit5 xfit5; do
    if [ -f "results/predictions/${M}_${t}_${ds}_train.npz" ]; then tag=$t; break; fi
  done
  if [ ! -f "results/predictions/${M}_${tag}_${ds}_train.npz" ]; then echo "skip $ds (no predictions)"; continue; fi
  for s in 0 1 2 3 4 5 6 7 8 9; do
    [ -f "results/runs/tabfm_logit_${ds}_${M}_${tag}_seed${s}.json" ] && continue
    jobs+=("tabfm_logit.train --dataset $ds --fm $M --fm-tag $tag --seed $s")
  done
done
echo "${#jobs[@]} runs"
[ ${#jobs[@]} -eq 0 ] && exit 0
printf '%s\n' "${jobs[@]}" | xargs -P "${PARALLEL:-4}" -I{} sh -c 'python -m {} > /dev/null || echo "FAILED: {}"'
