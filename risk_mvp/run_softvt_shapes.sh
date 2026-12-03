#!/usr/bin/env bash
# Grasp test of SoftVTBench's ten deformable objects on our hand (default palm pose, SoftVTBench materials).
# Sphere / cube / cylinder: our clean primitives at SoftVTBench's sizes; cuboid and the six pastries: the shapes rebuilt
# from their demos (configs/v1/softvt_shapes, risk_mvp/softvt_shapes.py). Pastries take their published material
# (--softvt); the primitives' material is not published: E 100 kPa (a Hertz estimate from their sphere demos: ~47 N
# squeezes the 70 mm ball to ~42 mm), nu 0.35, rho 300 kg/m^3. Each object: one batch, index/middle force 1.5, 2.5,
# 3.5 N (thumb 2x). Ends with a table and writes $OUT/summary.txt.
#   bash risk_mvp/run_softvt_shapes.sh            then   FRAMES=1 bash risk_mvp/share.sh outputs/risk_mvp/softvt_shapes
set -uo pipefail
OUT=${OUT:-outputs/risk_mvp/softvt_shapes}
PY=${PY:-.venv/bin/python}
FORCES=${FORCES:-1.5 2.5 3.5}
mkdir -p "$OUT"
PRIM="--E 100000 --nu .35 --rho 300"
run() {   # name, args...
  local N=$1; shift
  [ -f "$OUT/$N/summary.json" ] && { echo "=== $N: done, skipped"; return; }
  echo "=== $N"
  $PY risk_mvp/soft_grasp.py --grid 0 --force-sweep $FORCES "$@" --out "$OUT/$N" > "$OUT/$N.log" 2>&1 \
    || echo "    failed, see $OUT/$N.log"
}
run stw_sphere   --shape sphere   --radius .0352 $PRIM --tau-pct 9.7
run stw_cube     --shape cube     --radius .035  $PRIM --tau-pct 11.2
run stw_cylinder --shape cylinder --radius .0345 $PRIM --tau-pct 9.8
run stw_cuboid   --shape softvt:soft_stw_cuboid_hq $PRIM --tau-pct 9.8
for P in 001 002 003 005 010 011; do
  run pastry$P --shape softvt:soft_pastry$P --softvt pastry$P
done
$PY - "$OUT" <<'PY' | tee "$OUT/summary.txt"
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
print(f"{'object':14s} {'E kPa':>6s} {'g':>5s}  per force (index/middle N): held, lift mm, hold force thumb/index/middle N, "
      f"d_peak % (R_max vs SoftVTBench tau)")
for d in sorted(p for p in out.iterdir() if (p/'summary.json').exists()):
    S = json.loads((d/'summary.json').read_text())
    cfg = S['config']
    for r in S['runs']:
        if 'error' in r:
            print(f'{d.name:14s} ERROR {r["error"][:100]}')
            continue
        cells = []
        for e in r['envs']:
            rm = f" R {e['R_max']:.2f}" if e.get('R_max') is not None else ''
            cells.append(f"{e['force_N']:.1f}N: {'HELD' if e['success'] else 'drop'} {e['lifted_mm']:4.0f}mm "
                         f"{'/'.join(f'{x:.1f}' for x in e['hold_fn_N'])} d {e['d_peak_pct']:.2f}%{rm}")
        mass = r.get('mass_g')
        print(f"{d.name:14s} {r['E']/1e3:6.0f} {mass if mass else '':>5}  " + ' | '.join(cells))
PY
