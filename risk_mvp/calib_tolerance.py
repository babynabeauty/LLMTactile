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


def calibrate(d):
    S = json.loads((Path(d)/'summary.json').read_text())
    envs = [e for r in S['runs'] for e in r.get('envs', [])]
    cfg = S['config']
    F = np.array([e['force_N'] for e in envs])
    dp = np.array([e['d_peak_pct'] for e in envs])
    ok = np.array([e['success'] for e in envs])
    o = np.argsort(F)
    F, dp, ok = F[o], dp[o], ok[o]
    res = dict(name=cfg.get('softvt') or f"E{cfg['E'][0]:.0e}", E=cfg['E'][0], force_N=F.tolist(), d_peak_pct=dp.round(4).tolist(),
               stable=ok.tolist(), n_stable=int(ok.sum()))
    if ok.any():
        tau_code, tau_p90 = .5*dp[ok].max(), float(np.percentile(dp[ok], 90))
        res.update(tau_code_pct=round(float(tau_code), 4), tau_p90_pct=round(tau_p90, 4), f_min_stable=float(F[ok].min()),
                   f_max_safe_code=float(F[ok & (dp <= tau_code)].max()) if (ok & (dp <= tau_code)).any() else None,
                   f_max_safe_p90=float(F[ok & (dp <= tau_p90)].max()) if (ok & (dp <= tau_p90)).any() else None)
    return res


def main():
    rows = [calibrate(d) for d in sys.argv[1:]]
    for r in rows:
        print(f"{r['name']:>12s}  E {r['E']:.0f} Pa  stable {r['n_stable']}/{len(r['force_N'])}  "
              f"tau code {r.get('tau_code_pct')} %  p90 {r.get('tau_p90_pct')} %  "
              f"envelope [{r.get('f_min_stable')}, {r.get('f_max_safe_code')}] N")
        for f, d, s in zip(r['force_N'], r['d_peak_pct'], r['stable']):
            print(f'      F {f:4.2f} N  d_peak {d:6.3f} %  {"held" if s else "-"}')
    out = Path(sys.argv[1]).parent
    (out/'calibration.json').write_text(json.dumps(rows, indent=1)+'\n')
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for j, r in enumerate(rows):
        F, dp, ok = map(np.asarray, (r['force_N'], r['d_peak_pct'], r['stable']))
        ax.plot(F, dp, '-', color=f'C{j}', alpha=.5)
        ax.scatter(F[ok], dp[ok], color=f'C{j}', label=f"{r['name']} (E {r['E']/1e3:.0f} kPa)")
        ax.scatter(F[~ok], dp[~ok], facecolors='none', edgecolors=f'C{j}')
        if r.get('tau_code_pct'):
            ax.axhline(r['tau_code_pct'], color=f'C{j}', ls=':', lw=1)
    ax.set(xlabel='index/middle grip force (N, thumb 2x)', ylabel='peak deformation d (% bbox diagonal)',
           title='tolerance calibration: filled = held, hollow = dropped, dotted = tau (0.5 x max stable)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'calibration.png', dpi=110)
    print('WROTE', out/'calibration.json', out/'calibration.png')


if __name__ == '__main__':
    main()
