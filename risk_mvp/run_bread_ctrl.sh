#!/usr/bin/env bash
# Bread grasp controller check: does the thumb force overshoot its target while the hand closes?
# Two breads (cinnamon roll, sesame ring) x four controller settings, grip 1.5 / 2.5 / 3.5 N (thumb 2x), 2 repeats.
#   bash risk_mvp/run_bread_ctrl.sh            -> outputs/risk_mvp/bread_ctrl/<bread>_<setting>/
set -uo pipefail
OUT=outputs/risk_mvp/bread_ctrl
mkdir -p $OUT
declare -A MAT=([bread_cinnamon_roll]=pastry001 [bread_sesame_ring]=pastry005)
declare -A SET=(
  [A_default]=""
  [B_slow]="--close-speed .1 --close-max-s 6"
  [C_slow_soft]="--close-speed .1 --close-max-s 6 --press-rad .01"
  [D_slow_soft_damped]="--close-speed .1 --close-max-s 6 --press-rad .01 --finger-kv-scale 6"
)
for B in bread_cinnamon_roll bread_sesame_ring; do
  for S in A_default B_slow C_slow_soft D_slow_soft_damped; do
    D=$OUT/${B}_$S
    .venv/bin/python risk_mvp/soft_grasp.py --no-render --shape objaverse:$B --softvt ${MAT[$B]} \
      --force-sweep 1.5 1.5 2.5 2.5 3.5 3.5 --jitter-mm 2 --seed 0 ${SET[$S]} --out $D > $D.log 2>&1
    echo "$B $S exit $? $(grep -c '' $D.log) lines"
  done
done
