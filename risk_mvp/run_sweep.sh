#!/usr/bin/env bash
# Disturbance-strength sweep on the held-out objects: is there a regime where knowing how strong the object
# is (Astra's prior, learning) pays off? With a weak shake a cautious, uninformative belief lost nothing.
# Uses the residual models trained by run_holdout.sh (holdout_<model_tag>/<object>/model). Runs one after
# another; then prints success (all / first / last grasp) per method and shake amplitude, and plots it.
#   bash risk_mvp/run_sweep.sh [model_tag] [amplitudes mm...]      e.g. bash risk_mvp/run_sweep.sh v4 8 16 24
#   METHODS="bayes_novlm bayes_where bayes" OUT_SUFFIX=_where bash risk_mvp/run_sweep.sh v4 8 24
set -euo pipefail
MTAG=${1:-v4}
shift || true
AMPS=${*:-8 16 24}
OUT=outputs/risk_mvp/sweep_$MTAG${OUT_SUFFIX:-}
OBJECTS=(065-a_cups 056_tennis_ball 015_peach 065-d_cups)
METHODS=${METHODS:-"tactile prior bayes_novlm bayes model oracle"}
mkdir -p "$OUT"
for A in $AMPS; do
  for O in "${OBJECTS[@]}"; do
    D=$OUT/mm$A/$O
    mkdir -p "$OUT/mm$A"
    if [ -f "$D/summary.json" ]; then echo "=== shake $A mm, $O: done, skipped"; continue; fi
    echo "=== shake $A mm, $O"
    python risk_mvp/eval_seq.py --objects "$O" --instances 24 --methods $METHODS \
        --model "outputs/risk_mvp/holdout_$MTAG/$O/model/risk_collect.pt" \
        --out "$D" --risk-safety 4 --shake-s 1 --shake-mm "$A" > "$D.log" 2>&1 || { echo "failed, see $D.log"; continue; }
    sed -n '/^method/,/^success per/p' "$D.log"
  done
done
python - "$OUT" <<'EOF'
import json, os, sys
from pathlib import Path
out = Path(sys.argv[1])
order = ['equal', 'tactile', 'prior', 'bayes_novlm', 'bayes_where', 'bayes', 'model_novlm', 'model', 'oracle']
methods = sorted(set(os.environ.get('METHODS', 'tactile prior bayes_novlm bayes model oracle').split()), key=order.index)
amps = sorted(int(d.name[2:]) for d in out.iterdir() if d.is_dir() and d.name.startswith('mm'))
table = {}
for a in amps:
    for m in methods:
        vals = []
        for f in (out/f'mm{a}').glob('*/summary.json'):
            S = json.loads(f.read_text())['methods'].get(m)
            if S:
                vals.append((S['overall']['success'], S['by_grasp']['success'][0], S['by_grasp']['success'][-1],
                             S['overall']['broke'], S['overall']['dropped']))
        if vals:
            table[(a, m)] = [sum(v[i] for v in vals)/len(vals) for i in range(5)] + [len(vals)]
print('\nmean over held-out objects: success all / first / last grasp   (broke, dropped)')
print(f"{'shake':>8s}" + ''.join(f'{m:>24s}' for m in methods))
for a in amps:
    cells = []
    for m in methods:
        t = table.get((a, m))
        cells.append('-' if t is None else f'{t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f} ({t[3]:.2f},{t[4]:.2f})')
    print(f'{a:>5d} mm ' + ''.join(f'{c:>24s}' for c in cells))
print('\nfirst grasp success per condition (mean over held-out objects)')
print(f"{'shake':>8s} {'method':>12s}" + ''.join(f'{c:>9s}' for c in ('plain', 'visible', 'hidden', 'decoy')))
for a in amps:
    for m in methods:
        acc = {}
        for f in (out/f'mm{a}').glob('*/summary.json'):
            S = json.loads(f.read_text())['methods'].get(m)
            for c, v in (S or {}).get('first_grasp_by_condition', {}).items():
                acc.setdefault(c, []).append(v['success'])
        if acc:
            print(f'{a:>5d} mm {m:>12s}' + ''.join(f"{(sum(acc[c])/len(acc[c]) if c in acc else float('nan')):9.2f}"
                                                   for c in ('plain', 'visible', 'hidden', 'decoy')))
(out/'sweep.json').write_text(json.dumps({f'{a}/{m}': v for (a, m), v in table.items()}, indent=1))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, i, lab in zip(axs, (1, 0, 2), ('first grasp', 'all grasps', 'last grasp')):
    for j, m in enumerate(methods):
        ys = [table.get((a, m), [None]*6)[i] for a in amps]
        ax.plot(amps, ys, 'o-', color=f'C{j}', label=m)
    ax.set_xlabel('shake amplitude mm (3 Hz)')
    ax.set_title(f'success, {lab}', fontsize=10)
axs[0].set_ylabel('success rate (mean over held-out objects)')
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(out/'sweep.png', dpi=110)
print('WROTE', out/'sweep.png')
EOF
