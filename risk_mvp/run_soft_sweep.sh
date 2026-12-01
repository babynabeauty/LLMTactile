#!/usr/bin/env bash
# Soft-ball grasp robustness sweep (GPU). For each grip force, a 3x3 palm-pose grid (9 envs in one batch) on the
# uniform ball; then the weak-cap touch test with a narrower cap. Prints success / lift per pose at the end.
#   bash risk_mvp/run_soft_sweep.sh                         touch-cue runs only (cap x1, x.5, x.3 at 20 deg)
#   FORCES="1.5 2 2.5" bash risk_mvp/run_soft_sweep.sh       also the force x pose grid
#   FACTORS=".3" DEGS="20 35" bash risk_mvp/run_soft_sweep.sh
#   SOFTVT="pastry002 pastry005 pastry010" bash risk_mvp/run_soft_sweep.sh   SoftVTBench materials
#   CALIB="pastry002 pastry005 pastry010" bash risk_mvp/run_soft_sweep.sh    tolerance calibration (force sweep)
set -uo pipefail
OUT=outputs/risk_mvp/soft_sweep
PY=${PY:-.venv/bin/python}
mkdir -p "$OUT"
for F in ${FORCES:-}; do
  D=$OUT/uni_F$F
  [ -f "$D/summary.json" ] && { echo "=== F $F done, skipped"; continue; }
  echo "=== uniform ball, force $F N, 9 poses"
  $PY risk_mvp/soft_grasp.py --force-N "$F" --grid 7.5 --weak-factor 1 --out "$D" > "$D.log" 2>&1 || echo "failed, see $D.log"
done
# touch cue at the default pose and force: cap stiffness factor x cap width (factor 1 = uniform reference)
for W in ${DEGS:-20}; do
  for K in ${FACTORS:-1 .5 .3}; do
    D=$OUT/cue_k${K}_deg$W
    [ -f "$D/summary.json" ] && continue
    echo "=== touch cue: cap x$K, ${W} deg"
    $PY risk_mvp/soft_grasp.py --grid 0 --weak-factor "$K" --weak-deg "$W" --out "$D" > "$D.log" 2>&1 || echo "failed, see $D.log"
  done
done
# SoftVTBench pastry materials (configs/v1/softvtbench_materials.json) on our ball geometry
for M in ${SOFTVT:-}; do
  D=$OUT/softvt_$M
  [ -f "$D/summary.json" ] && continue
  echo "=== SoftVTBench material $M"
  $PY risk_mvp/soft_grasp.py --grid 0 --softvt "$M" --out "$D" > "$D.log" 2>&1 || echo "failed, see $D.log"
done
# tolerance calibration (SoftVTBench protocol): grip-force sweep, one env per force, then tau per material
CAL=()
for M in ${CALIB:-}; do
  D=$OUT/calib_$M
  CAL+=("$D")
  [ -f "$D/summary.json" ] && continue
  echo "=== tolerance calibration $M"
  $PY risk_mvp/soft_grasp.py --softvt "$M" --force-sweep ${CAL_FORCES:-.5 1 1.5 2 2.5 3 3.5 4} --no-render --out "$D" > "$D.log" 2>&1 \
    || echo "failed, see $D.log"
done
[ ${#CAL[@]} -gt 0 ] && $PY risk_mvp/calib_tolerance.py "${CAL[@]}"
$PY - "$OUT" <<'PY'
import json, sys
from pathlib import Path
for f in sorted(Path(sys.argv[1]).glob('*/summary.json')):
    d = json.loads(f.read_text())
    for r in d['runs']:
        print(f'\n{f.parent.name}   ({r.get("s_per_tick", 0):.2f} s/tick, strain weak/rest '
              f'{r.get("max_strain_weak_env0", 0):.3f}/{r.get("max_strain_rest_env0", 0):.3f})')
        for e in r.get('envs', []):
            print(f'  pose mm {e["offset_mm"]}  ok {int(e["success"])}  lift {e["lifted_mm"]:5.1f}  '
                  f'hold N {e["hold_fn_N"]}  N/mm (thumb,index,middle) {e.get("hold_force_per_dent_N_per_mm")}'
                  + (f'  d_peak {e["d_peak_pct"]:.3f}%  R_max {e["R_max"]:.2f}  DSR {int(e["dsr"])}' if e.get('R_max') is not None else ''))
PY
