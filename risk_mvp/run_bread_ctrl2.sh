#!/usr/bin/env bash
# Bread grasp controller check, round 2: the first pad to touch yields (soft_grasp --yield-gain) until all three
# touch, so the light bread is not pinched into it. Cinnamon roll + sesame ring, grip 1.5 / 2.5 / 3.5 N, 2 repeats.
#   bash risk_mvp/run_bread_ctrl2.sh           -> outputs/risk_mvp/bread_ctrl2/<bread>_<setting>/
set -uo pipefail
OUT=outputs/risk_mvp/bread_ctrl2
mkdir -p $OUT
declare -A MAT=([bread_cinnamon_roll]=pastry001 [bread_sesame_ring]=pastry005)
declare -A SET=(
  [E_yield]="--yield-gain .1 --yield-min -.05"
  [F_yield_slow]="--yield-gain .1 --yield-min -.05 --close-speed .12 --close-max-s 8"
  [G_yield_strong_slow]="--yield-gain .3 --yield-min -.1 --close-speed .12 --close-max-s 8"
)
for B in bread_cinnamon_roll bread_sesame_ring; do
  for S in E_yield F_yield_slow G_yield_strong_slow; do
    D=$OUT/${B}_$S
    .venv/bin/python risk_mvp/soft_grasp.py --no-render --shape objaverse:$B --softvt ${MAT[$B]} \
      --force-sweep 1.5 1.5 2.5 2.5 3.5 3.5 --jitter-mm 2 --seed 0 ${SET[$S]} --out $D > $D.log 2>&1
    echo "$B $S exit $? $(grep -c '' $D.log) lines"
  done
done
