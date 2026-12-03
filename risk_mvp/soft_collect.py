"""Soft-object grasp data: random materials, a random soft/fragile cap, ground-truth damage thresholds.

Each *instance* is one FEM ball (one soft_grasp.py batch run): Young's modulus log-uniform in the SoftVTBench pastry
range, a cap around where the index lands with its own stiffness factor and width, and a damage threshold per region
(max compressive strain held during the hold phase). The batch's envs are grip forces x repeats, with a small random
palm offset per env, so every instance gives a force -> (held, region strain, touch cue) curve.

Conditions (the cap's stiffness is what touch feels; its threshold is what breaks):
  plain   cap as stiff as the rest, same threshold
  felt    cap softer and more fragile                    (touch reveals the risk)
  hidden  cap as stiff as the rest, but more fragile     (touch cannot reveal it)
  decoy   cap softer but not more fragile                (touch suggests a risk that is not there)
Thresholds are latent labels drawn independently of the outcome, so they can be redrawn later from the stored strains.
The rest-of-ball threshold range follows the strain_hold calibration (pastry005: 0.30-0.48 at held forces, pastry010:
0.13-0.27), interpolated in log E, so some but not all forces that hold the ball are safe.

    python risk_mvp/soft_collect.py --n 40 --out outputs/risk_mvp/soft_collect      (resumes; skips finished instances)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

CONDITIONS = ('plain', 'felt', 'hidden', 'decoy')
E_RANGE = (60e3, 220e3)                       # SoftVTBench pastry001..pastry010 (pastry002, 25 kPa, cannot be held safely)


F_REST = (4., 7.5)        # thumb force (N) at which the rest of the ball fails
F_CAP_FRAGILE = (.6, 1.8)  # index force (N) at which a fragile cap fails: only an index pressing less than the
                           # others keeps it; the thumb and middle still have to hold the ball
F_CAP_STURDY = (2.8, 5.)   # index force at which a non-fragile cap fails


def rest_threshold_range(E):
    """strain_hold range that a held grasp spans at stiffness E (calibration points at 110 and 220 kPa)."""
    s = np.log(220e3/E)/np.log(2)               # 0 at 220 kPa, 1 at 110 kPa
    lo, hi = .13+s*(.30-.13), .27+s*(.48-.27)
    return float(np.clip(lo, .05, .8)), float(np.clip(hi, .1, .9))


def sample_instance(i, rng):
    E = float(np.exp(rng.uniform(*np.log(E_RANGE))))
    cond = CONDITIONS[i % len(CONDITIONS)]
    soft = cond in ('felt', 'decoy')
    fragile = cond in ('felt', 'hidden')
    lo, hi = rest_threshold_range(E)
    thr_rest = float(rng.uniform(lo, hi))
    return dict(instance=i, condition=cond, E=E, nu=float(rng.uniform(.33, .38)), rho=float(rng.uniform(240, 380)),
                weak_factor=float(rng.uniform(.3, .6)) if soft else 1., weak_deg=float(rng.uniform(15, 30)),
                F_thr_rest=float(rng.uniform(*F_REST)),
                F_thr_cap=float(rng.uniform(*(F_CAP_FRAGILE if fragile else F_CAP_STURDY))),
                # fallback strain limits, used only when a region's strain-vs-force fit fails
                thr_rest_fallback=thr_rest, thr_weak_fallback=thr_rest*float(rng.uniform(.4, .75)) if fragile else thr_rest,
                thr_range_rest=[lo, hi])


def strain_limits(inst, envs):
    """The latent thresholds are drawn as forces (F_thr_rest on the thumb, F_thr_cap on the index); each becomes
    the region's strain limit through this instance's own held-strain vs force line, so damage is still judged on
    the simulated strain, and a region fails near (not exactly at) its force threshold."""
    held = np.array([e['success'] for e in envs])
    out = {}
    for key, finger, F_thr, fb in (('thr_rest', 0, inst['F_thr_rest'], 'thr_rest_fallback'),
                                   ('thr_weak', 1, inst['F_thr_cap'], 'thr_weak_fallback')):
        F = np.array([e['hold_fn_N'][finger] for e in envs])[held]
        s = np.array([e['strain_hold_rest' if finger == 0 else 'strain_hold_weak'] for e in envs])[held]
        lim = None
        if len(F) >= 3 and np.ptp(F) > .3:
            b, a = np.polyfit(F, s, 1)
            if b > 1e-4:
                # plus the scatter about the line: a region whose strain hardly grows with force (a stiff cap) must
                # not 'break' from contact noise alone at forces well below its threshold
                lim = float(a+b*F_thr+np.std(s-(a+b*F)))
        out[key] = lim if lim is not None and lim > 0 else inst[fb]
        out[key+'_from'] = 'force_fit' if lim is not None and lim > 0 else 'fallback'
    return out


def run_instance(inst, a, d: Path):
    forces = [f for f in a.forces for _ in range(a.repeats)]
    # first repeat of every force with the index at the same force; the others with the index pressing less
    rng = np.random.default_rng([a.seed, inst['instance'], 1])
    factors = [1. if r == 0 else float(rng.uniform(.25, .75)) for f in a.forces for r in range(a.repeats)]
    cmd = [sys.executable, str(Path(__file__).with_name('soft_grasp.py')), '--backend', a.backend, '--no-render',
           '--E', str(inst['E']), '--nu', str(inst['nu']), '--rho', str(inst['rho']),
           '--weak-factor', str(inst['weak_factor']), '--weak-deg', str(inst['weak_deg']),
           '--force-sweep', *map(str, forces), '--index-factors', *map(str, factors), '--jitter-mm', str(a.jitter_mm), '--seed', str(inst['instance']),
           '--out', str(d), *a.grasp_args.split()]
    with open(d.with_suffix('.log'), 'w') as log:
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode


def records(inst, d: Path):
    S = json.loads((d/'summary.json').read_text())
    rows = []
    for r in S['runs']:
        for e in r.get('envs', []):
            k = e.get('hold_force_per_dent_N_per_mm') or [None]*3
            ratio = k[1]/k[2] if k[1] and k[2] else None
            held = bool(e['success'])
            bw, br = e['strain_hold_weak'] > inst['thr_weak'], e['strain_hold_rest'] > inst['thr_rest']
            rows.append(dict(**{x: inst.get(x) for x in ('instance', 'condition', 'E', 'nu', 'rho', 'weak_factor', 'weak_deg',
                                                     'F_thr_rest', 'F_thr_cap', 'thr_rest', 'thr_weak')},
                             env=e['env'], force_N=e['force_N'], index_factor=e.get('index_factor', 1.),
                             offset_mm=e['offset_mm'], held=held,
                             lifted_mm=e['lifted_mm'], hold_fn_N=e['hold_fn_N'],
                             stiffness_N_per_mm=k, cue_index_over_middle=ratio,
                             strain_hold_weak=e['strain_hold_weak'], strain_hold_rest=e['strain_hold_rest'],
                             strain_peak_weak=e['strain_peak_weak'], strain_peak_rest=e['strain_peak_rest'],
                             d_hold_pct=e['d_hold_pct'], d_peak_pct=e['d_peak_pct'],
                             broke_weak=held and bw, broke_rest=held and br,
                             safe_success=held and not (bw or br)))
    return rows


def summarise(rows, out: Path, forces):
    import os
    print(f'\n{len(rows)} grasps, {len({r["instance"] for r in rows})} instances')
    print(f"{'condition':>8s} {'n':>4s} {'cue i/m':>8s}  " + ''.join(f'{f:>14.1f}N' for f in forces))
    print(' '*24 + ''.join(f'{"held/broke/ok":>15s}' for _ in forces))
    for c in CONDITIONS:
        R = [r for r in rows if r['condition'] == c]
        if not R:
            continue
        cue = [r['cue_index_over_middle'] for r in R if r['held'] and r['cue_index_over_middle']]
        cells = []
        for f in forces:
            F = [r for r in R if abs(r['force_N']-f) < 1e-6]
            n = max(len(F), 1)
            cells.append(f"{sum(r['held'] for r in F)/n:.2f}/{sum(r['broke_weak'] or r['broke_rest'] for r in F)/n:.2f}/"
                         f"{sum(r['safe_success'] for r in F)/n:.2f}")
        print(f'{c:>8s} {len(R):4d} {np.median(cue) if cue else float("nan"):8.2f}  ' + ''.join(f'{x:>15s}' for x in cells))
    print('\nindex at the same force as the middle (factor 1) vs pressing less (factor < 1):  held / cap broke / '
          'rest broke / safe success')
    for c in CONDITIONS:
        cells = []
        for lab, sel in (('index = middle', lambda r: r['index_factor'] >= .99), ('index lighter', lambda r: r['index_factor'] < .99)):
            F = [r for r in rows if r['condition'] == c and sel(r)]
            n = max(len(F), 1)
            cells.append(f"{lab}: {sum(r['held'] for r in F)/n:.2f} / {sum(r['broke_weak'] for r in F)/n:.2f} / "
                         f"{sum(r['broke_rest'] for r in F)/n:.2f} / {sum(r['safe_success'] for r in F)/n:.2f}  (n {len(F)})")
        print(f'{c:>8s}   ' + '    '.join(cells))
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
    for j, c in enumerate(CONDITIONS):
        R = [r for r in rows if r['condition'] == c]
        if not R:
            continue
        x = [np.mean([r['safe_success'] for r in R if abs(r['force_N']-f) < 1e-6] or [np.nan]) for f in forces]
        axs[0].plot(forces, x, 'o-', color=f'C{j}', label=c)
        H = [r for r in R if r['held'] and r['cue_index_over_middle']]
        axs[1].scatter([r['weak_factor'] for r in H], [r['cue_index_over_middle'] for r in H], s=10, color=f'C{j}', label=c)
        axs[2].scatter([r['strain_hold_rest'] for r in H], [r['strain_hold_weak'] for r in H], s=10, color=f'C{j}', label=c)
    axs[0].set(xlabel='index/middle grip force (N, thumb 2x)', ylabel='held and nothing broke', title='safe success vs force')
    axs[1].set(xlabel='cap stiffness factor (truth)', ylabel='index / middle felt stiffness', title='touch cue (held grasps)')
    axs[2].plot([0, 1], [0, 1], ':', color='gray')
    axs[2].set(xlabel='strain held, rest of ball', ylabel='strain held, cap', title='region strains (held grasps)')
    for ax in axs:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'soft_collect.png', dpi=110)
    print('WROTE', out/'records.jsonl', out/'soft_collect.png')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=Path('outputs/risk_mvp/soft_collect'))
    ap.add_argument('--n', type=int, default=40, help='instances (conditions cycle plain/felt/hidden/decoy)')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--forces', type=float, nargs='+', default=[1.5, 2, 2.5, 3, 3.5, 4])
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--jitter-mm', type=float, default=3.)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--backend', default='gpu')
    ap.add_argument('--grasp-args', default='', help='extra soft_grasp.py arguments, e.g. "--hold-s 1.5"')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(a.start, a.start+a.n):
        inst = sample_instance(i, np.random.default_rng([a.seed, i]))
        d = a.out/f'inst{i:04d}'
        if not (d/'summary.json').exists():
            print(f"=== instance {i} {inst['condition']:>6s}  E {inst['E']/1e3:5.0f} kPa  cap x{inst['weak_factor']:.2f} "
                  f"{inst['weak_deg']:.0f} deg  force thresholds: thumb {inst['F_thr_rest']:.1f} N, index {inst['F_thr_cap']:.1f} N",
                  flush=True)
            if run_instance(inst, a, d) != 0 or not (d/'summary.json').exists():
                print(f'    failed, see {d}.log', flush=True)
                continue
        S = json.loads((d/'summary.json').read_text())
        inst.update(strain_limits(inst, [e for r in S['runs'] for e in r.get('envs', [])]))
        (d/'instance.json').write_text(json.dumps(inst, indent=1)+'\n')
        rows += records(inst, d)
    # all finished instances in the folder, including earlier calls with other --start
    rows = []
    for d in sorted(a.out.glob('inst*/instance.json')):
        rows += records(json.loads(d.read_text()), d.parent)
    with open(a.out/'records.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r)+'\n')
    if rows:
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            summarise(rows, a.out, a.forces)
        print(buf.getvalue(), end='')
        (a.out/'summary.txt').write_text(buf.getvalue())       # the printed tables, for risk_mvp/share.sh


if __name__ == '__main__':
    main()
