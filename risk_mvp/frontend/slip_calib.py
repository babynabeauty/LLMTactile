"""Calibrate the slip detector of the closed-loop force module on recorded grasps (task grasp-K). No simulation.

Reads runs written by eval_stages.py run --trace (results.json + traces/<object>.pkl). Every layout whose pressing
fingers all touch at the start of the lift is labelled from its outcome:
  slip    lost_lift, lost_hold, no_lift (the object came loose); its failure tick = the first tick, from the lift on,
          where the object has moved > FAIL_MM in the hand or a pressing finger has lost contact
  stable  held or broke (broke is a force failure; the object did not come loose)
Candidate detectors, all from signals a robot could measure (object pose in the hand frame, fingertip forces):
  disp    distance the object moved in the hand since the lift started > d mm
  speed   that distance over the last w ticks / (w dt) > v mm/s
  rot     rotation of the object in the hand since the lift started > a deg
  ratio   max over pressing fingers of tangential / normal force > r for n ticks in a row (fingers above 0.05 N)
For each: share of slip layouts alarmed no later than their failure tick (caught), share of stable layouts alarmed at
any tick of the lift and hold (false alarms), median lead (ticks between alarm and failure). Ranked by caught among
detectors with false alarms <= --max-false.

  python risk_mvp/frontend/slip_calib.py outputs/risk_mvp/frontend_K/trace_truth_train_seed7 \\
      outputs/risk_mvp/frontend_K/trace_truth_holdout --out outputs/risk_mvp/frontend_K/calib
Writes calib.json, calib.txt, traces.png (object displacement in the hand vs time, per object, slip vs stable).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np

DT = 1/60
FAIL_MM = 3.
SLIP = ('lost_lift', 'lost_hold', 'no_lift')
STABLE = ('held', 'broke')
GRID = dict(disp=[(d,) for d in (.3, .5, .75, 1., 1.5, 2., 3.)],
            speed=[(w, v) for w in (3, 10, 20) for v in (1., 2., 3., 5., 10., 20.)],
            rot=[(a,) for a in (1., 2., 3., 5.)],
            ratio=[(r, n) for r in (.3, .4, .5, .6, .7, .8, .9) for n in (1, 5, 10)])


def load(dirs):
    """-> list of dict(object, layout, label, outcome, tr) for the layouts that touched with every finger at lift."""
    out = []
    for d in dirs:
        d = Path(d)
        res = json.loads((d/'results.json').read_text())
        last = {(x['object'], x['layout']): x['attempts'][-1] for x in res['records']}
        for pk in sorted((d/'traces').glob('*.pkl')):
            with open(pk, 'rb') as f:
                trs = pickle.load(f)
            oid = pk.stem
            for lay, tr in trs.items():
                if tr is None or 'lift' not in list(tr['phase']):
                    continue
                oc = last[(oid, lay)]['outcome']
                t_l = list(tr['phase']).index('lift')
                if not np.all(tr['has'][t_l] > .5):
                    continue
                label = 'slip' if oc in SLIP else 'stable' if oc in STABLE else None
                if label:
                    out.append(dict(object=oid, layout=lay, run=d.name, label=label, outcome=oc, tr=tr, t_l=t_l))
    return out


def signals(x):
    tr, t_l = x['tr'], x['t_l']
    pos = tr['rel_pos'][t_l:].astype(float)
    disp = np.linalg.norm(pos-pos[0], axis=1)*1000
    R = tr['rel_R'][t_l:].astype(float)
    rot = np.degrees(np.arccos(np.clip((np.einsum('tij,ij->t', R, R[0])-1)/2, -1, 1)))
    fn, ft = tr['fn'][t_l:].astype(float), tr['ft'][t_l:].astype(float)
    ratio = np.where(fn > .05, ft/np.maximum(fn, 1e-6), 0.).max(1)
    lost = ~np.all(tr['has'][t_l:] > .5, 1)
    fail = np.flatnonzero((disp > FAIL_MM) | lost)
    return dict(pos=pos, disp=disp, rot=rot, ratio=ratio, t_fail=int(fail[0]) if len(fail) else len(disp)-1)


def alarm(kind, p, s):
    """First tick (from the lift) the detector fires, or None."""
    if kind == 'disp':
        hit = s['disp'] > p[0]
    elif kind == 'rot':
        hit = s['rot'] > p[0]
    elif kind == 'speed':
        w, v = p
        pos = s['pos']
        sp = np.zeros(len(pos))
        sp[w:] = np.linalg.norm(pos[w:]-pos[:-w], axis=1)/(w*DT)*1000
        hit = sp > v
    else:
        r, n = p
        h = s['ratio'] > r
        run = np.convolve(h.astype(int), np.ones(n, int), 'full')[:len(h)]
        hit = run >= n
    i = np.flatnonzero(hit)
    return int(i[0]) if len(i) else None


def evaluate(items, max_false):
    S = [signals(x) for x in items]
    rows = []
    for kind, grid in GRID.items():
        for p in grid:
            caught, false, lead, per_obj = [], [], [], {}
            for x, s in zip(items, S):
                a = alarm(kind, p, s)
                po = per_obj.setdefault(x['object'], dict(slip=0, caught=0, stable=0, false=0))
                if x['label'] == 'slip':
                    ok = a is not None and a <= s['t_fail']
                    caught.append(ok)
                    po['slip'] += 1
                    po['caught'] += ok
                    if ok:
                        lead.append(s['t_fail']-a)
                else:
                    false.append(a is not None)
                    po['stable'] += 1
                    po['false'] += a is not None
            rows.append(dict(kind=kind, params=list(p), caught=float(np.mean(caught)) if caught else float('nan'),
                             false_alarm=float(np.mean(false)) if false else float('nan'),
                             lead_ticks_median=float(np.median(lead)) if lead else None, per_object=per_obj))
    ok = [r for r in rows if r['false_alarm'] <= max_false]
    ok.sort(key=lambda r: (-r['caught'], r['false_alarm']))
    return rows, ok, S


def plot(items, S, out):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    objs = list(dict.fromkeys(x['object'] for x in items))
    n = len(objs)
    cols = 4
    fig, axes = plt.subplots((n+cols-1)//cols, cols, figsize=(3.4*cols, 2.5*((n+cols-1)//cols)), squeeze=False)
    for ax, o in zip(axes.flat, objs):
        for x, s in zip(items, S):
            if x['object'] != o:
                continue
            t = np.arange(len(s['disp']))*DT
            ax.plot(t, s['disp'], lw=.8, alpha=.6, color='#d03b3b' if x['label'] == 'slip' else '#257de0')
        ax.axhline(FAIL_MM, color='#6b6b6b', lw=.6, ls='--')
        ax.axvline(1., color='#6b6b6b', lw=.6, ls=':')
        ax.set_ylim(0, 8)
        ax.set_title(o, fontsize=8, loc='left')
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis('off')
    fig.suptitle('object displacement in the hand since the lift started (mm) vs time (s); red: came loose, '
                 'blue: held or broke; dotted: end of lift', fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor='white')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-false', type=float, default=.1)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = load(a.runs)
    rows, ok, S = evaluate(items, a.max_false)
    n_slip = sum(x['label'] == 'slip' for x in items)
    lines = [f'{len(items)} layouts touched with every finger at lift: {n_slip} came loose, {len(items)-n_slip} '
             f'held or broke', f'best detectors with false alarms <= {a.max_false:.0%} (caught = alarmed no later '
             f'than the failure):']
    for r in ok[:15]:
        lines.append(f'  {r["kind"]:6s} {str(r["params"]):12s} caught {r["caught"]:4.0%}  false alarm '
                     f'{r["false_alarm"]:4.0%}  lead {r["lead_ticks_median"]} ticks')
    lines.append('all detectors:')
    for r in rows:
        lines.append(f'  {r["kind"]:6s} {str(r["params"]):12s} caught {r["caught"]:4.0%}  false alarm '
                     f'{r["false_alarm"]:4.0%}  lead {r["lead_ticks_median"]}')
    if ok:
        lines.append(f'per object for the best ({ok[0]["kind"]} {ok[0]["params"]}): caught / came loose, '
                     f'false alarms / held or broke')
        for o, v in ok[0]['per_object'].items():
            lines.append(f'  {o:28s} caught {v["caught"]}/{v["slip"]}  false {v["false"]}/{v["stable"]}')
    text = '\n'.join(lines)
    print(text)
    (out/'calib.txt').write_text(text+'\n')
    (out/'calib.json').write_text(json.dumps(dict(n=len(items), n_slip=n_slip, max_false=a.max_false, rows=rows,
                                                  best=ok[:15]), indent=1)+'\n')
    plot(items, S, out/'traces.png')
    print('WROTE', out)


if __name__ == '__main__':
    main()
