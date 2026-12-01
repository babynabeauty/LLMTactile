"""Per-object deformation tolerance from a grip-force sweep, following SoftVTBench's calibration.

Input: summary.json of `soft_grasp.py --force-sweep F1 F2 ...` (one env per grip force at the same palm pose).
A force is *stable* when the ball is lifted and held. With d_peak the peak rigid-aligned RMS node displacement
(% of the rest bbox diagonal) of each stable grasp:
  tau_code = 0.5 * max stable d_peak          (SoftVTBench released evaluator, configs/safety_thresholds.json)
  tau_p90  = 90th percentile of stable d_peak  (SoftVTBench paper, Table 9)
  envelope = [smallest stable force, largest stable force with d_peak <= tau]
    python risk_mvp/calib_tolerance.py outputs/risk_mvp/soft_sweep/calib_pastry005 [more dirs...]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np


METRICS = ('d_peak_pct', 'd_hold_pct', 'strain_peak', 'strain_hold')


def calibrate(d):
    S = json.loads((Path(d)/'summary.json').read_text())
    envs = [e for r in S['runs'] for e in r.get('envs', [])]
    cfg = S['config']
    F = np.array([e['force_N'] for e in envs])
    o = np.argsort(F)
    ok = np.array([e['success'] for e in envs])[o]
    res = dict(name=cfg.get('softvt') or f"E{cfg['E'][0]:.0e}", E=cfg['E'][0], force_N=F[o].tolist(), stable=ok.tolist(),
               n_stable=int(ok.sum()), f_min_stable=float(F[o][ok].min()) if ok.any() else None, metrics={})
    for m in METRICS:
        if m not in envs[0]:
            continue
        v = np.array([e[m] for e in envs])[o]
        r = dict(values=v.round(5).tolist())
        if ok.any():
            tau = .5*v[ok].max()
            r.update(tau_code=round(float(tau), 5), tau_p90=round(float(np.percentile(v[ok], 90)), 5),
                     f_max_safe_code=float(F[o][ok & (v <= tau)].max()) if (ok & (v <= tau)).any() else None,
                     slope_per_N=round(float(np.polyfit(F[o], v, 1)[0]), 5))
        res['metrics'][m] = r
    return res


def main():
    rows = [calibrate(d) for d in sys.argv[1:]]
    for r in rows:
        print(f"{r['name']:>12s}  E {r['E']:.0f} Pa  stable {r['n_stable']}/{len(r['force_N'])}  min stable force {r['f_min_stable']} N")
        print('      F (N)  held  ' + ''.join(f'{m:>13s}' for m in r['metrics']))
        for k, (f, s_) in enumerate(zip(r['force_N'], r['stable'])):
            print(f'      {f:5.2f}  {"yes " if s_ else " -  "}  ' + ''.join(f"{M['values'][k]:13.4f}" for M in r['metrics'].values()))
        for m, M in r['metrics'].items():
            print(f"      {m:>12s}: slope {M.get('slope_per_N')} /N   tau(0.5 max stable) {M.get('tau_code')}   "
                  f"p90 {M.get('tau_p90')}   max safe force {M.get('f_max_safe_code')} N")
    out = Path(sys.argv[1]).parent
    (out/'calibration.json').write_text(json.dumps(rows, indent=1)+'\n')
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ms = [m for m in METRICS if any(m in r['metrics'] for r in rows)]
    fig, axs = plt.subplots(1, len(ms), figsize=(4.6*len(ms), 4))
    axs = np.atleast_1d(axs)
    for ax, m in zip(axs, ms):
        for j, r in enumerate(rows):
            if m not in r['metrics']:
                continue
            F, v, ok = np.asarray(r['force_N']), np.asarray(r['metrics'][m]['values']), np.asarray(r['stable'])
            ax.plot(F, v, '-', color=f'C{j}', alpha=.5)
            ax.scatter(F[ok], v[ok], color=f'C{j}', label=f"{r['name']} (E {r['E']/1e3:.0f} kPa)")
            ax.scatter(F[~ok], v[~ok], facecolors='none', edgecolors=f'C{j}')
            if r['metrics'][m].get('tau_code') is not None:
                ax.axhline(r['metrics'][m]['tau_code'], color=f'C{j}', ls=':', lw=1)
        ax.set(xlabel='index/middle grip force (N, thumb 2x)', title=m)
    axs[0].set_ylabel('deformation / damage measure')
    axs[0].legend(fontsize=7)
    fig.suptitle('tolerance calibration: filled = held, hollow = dropped, dotted = 0.5 x max over held', fontsize=10)
    fig.tight_layout()
    fig.savefig(out/'calibration.png', dpi=110)
    print('WROTE', out/'calibration.json', out/'calibration.png')


if __name__ == '__main__':
    main()
