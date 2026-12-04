"""Deformable-object grasp data (the 'deformable soft object' category): SoftVTBench's ten soft objects with a
latent damage threshold.

Objects (risk_mvp/run_softvt_shapes.sh, all lift at 2.5 N): sphere / cube / cylinder as clean primitives at
SoftVTBench's sizes, the cuboid and six pastries rebuilt from SoftVTBench's demos. Each *instance* is one object with
  material   pastries: SoftVTBench's published E, nu, rho; primitives: E 100 kPa (estimate), nu 0.35, rho 300;
             E scaled by a log-uniform factor in [0.7, 1.4] and rho by [0.9, 1.1] per instance
  threshold  the force at which the object fails, on the hardest-pressing finger (the thumb): F_thr = 7 N x
             (E / 100 kPa)^0.4 x lognormal(0.25), clipped to [3.5, 11] N. Stiffer objects tend to take more force, so
             touch (felt stiffness) and the object's identity (what a VLM sees) are informative, not decisive.
  damage     as on the rigid objects (damage.DamageJudge): the thumb's normal force, sustained over 3 ticks, exceeds
             F_thr at any time of the grasp. (A strain limit fitted per instance was tried first: its labels agreed
             with 'thumb force > F_thr' in only 70 % of held grasps, so earlier grasps misled even an exact Bayes
             update, 0.21 -> 0.31 median log error with 10 of them, against 0.21 -> 0.05 with force labels.) The
             strain-limit outcome is still recorded as broke_strain, with the strains and SoftVTBench's d.
One batch per instance: grip forces (index/middle; thumb 2x) x repeats, each with a random palm offset (+-3 mm).
Held-out objects (never in training): stw_cylinder, pastry011.

    python risk_mvp/soft_collect.py --n 40 --out outputs/risk_mvp/soft_collect     (resumes; skips finished instances)
Writes records.jsonl (one row per grasp), summary.txt and soft_collect.png.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIM = dict(E=100e3, nu=.35, rho=300.)
OBJECTS = {     # name: (soft_grasp.py shape arguments, nominal material)
    'stw_sphere': (['--shape', 'sphere', '--radius', '.0352'], PRIM),
    'stw_cube': (['--shape', 'cube', '--radius', '.035'], PRIM),
    'stw_cylinder': (['--shape', 'cylinder', '--radius', '.0345'], PRIM),
    'stw_cuboid': (['--shape', 'softvt:soft_stw_cuboid_hq'], PRIM),
    **{f'pastry{p}': (['--shape', f'softvt:soft_pastry{p}'], None) for p in ('001', '002', '003', '005', '010', '011')},
    # real bread shapes (Objaverse, risk_mvp/objaverse_assets.py), each with the material of a SoftVTBench pastry
    'bread_cinnamon_roll': (['--shape', 'objaverse:bread_cinnamon_roll'], 'pastry001'),
    'bread_braid': (['--shape', 'objaverse:bread_braid'], 'pastry003'),
    'bread_kaiser': (['--shape', 'objaverse:bread_kaiser'], 'pastry011'),
    'bread_semmel': (['--shape', 'objaverse:bread_semmel'], 'pastry010'),
    'bread_sesame_ring': (['--shape', 'objaverse:bread_sesame_ring'], 'pastry005'),
}
BREADS = ('bread_cinnamon_roll', 'bread_braid', 'bread_kaiser', 'bread_sesame_ring')   # bread_semmel unused (3 train + 1 test per group)
HELD_OUT = ('stw_cylinder', 'pastry011', 'bread_sesame_ring')
# median 7 N (5.5 N before): the thumb's sustained peak overshoots its target by 1.26x (median, 1.75x at p90),
# so 5.5 N left only 29 % of grasps safe and 60 % of instances with a force safe in every repeat
F_THR_MED, F_THR_EXP, F_THR_SIG, F_THR_CLIP = 7., .4, .25, (3.5, 11.)


def material(name):
    src = OBJECTS[name][1]
    if isinstance(src, dict):
        return dict(src)
    m = json.loads((ROOT/'configs/v1/softvtbench_materials.json').read_text())['materials'][src or name]
    return dict(E=m['E'], nu=m['nu'], rho=m['rho'])


def sample_instance(i, rng, names=None):
    names = list(names or OBJECTS)
    name = names[i % len(names)]
    m = material(name)
    E = m['E']*float(np.exp(rng.uniform(np.log(.7), np.log(1.4))))
    F_thr = float(np.clip(F_THR_MED*(E/1e5)**F_THR_EXP*np.exp(rng.normal(0, F_THR_SIG)), *F_THR_CLIP))
    return dict(instance=i, object=name, split='heldout' if name in HELD_OUT else 'train', E=E, nu=m['nu'],
                rho=m['rho']*float(rng.uniform(.9, 1.1)), F_thr=F_thr)


def strain_limit(inst, envs):
    """Strain limit = the held-strain vs thumb-force line at F_thr, plus the scatter about the line."""
    held = np.array([e['success'] for e in envs])
    F = np.array([e['hold_fn_N'][0] for e in envs])[held]
    s = np.array([e['strain_hold'] for e in envs])[held]
    if len(F) >= 3 and np.ptp(F) > .3:
        b, a = np.polyfit(F, s, 1)
        if b > 1e-4:
            return dict(strain_limit=float(a+b*inst['F_thr']+np.std(s-(a+b*F))), strain_limit_from='force_fit',
                        strain_per_N=float(b))
    # too few held grasps to fit: above every held strain if F_thr is above every held thumb force, else below all
    if len(F) and inst['F_thr'] >= F.max():
        return dict(strain_limit=float(s.max()*1.2), strain_limit_from='fallback_high')
    return dict(strain_limit=float(s.min()*.8) if len(s) else 1., strain_limit_from='fallback_low')


POP_PRIOR = dict(median_N=F_THR_MED, sigma=.4)   # population prior of F_thr (what is known without seeing the object)


def sustained_damage(f, F_thr, hold=3):
    """DamageJudge on one force trace: s_t = min of the last `hold` samples; broke at the first s_t > F_thr.
    Returns (broke, lower, upper, max_sustained): survived -> threshold >= lower; broke -> in (lower, upper]."""
    f = np.asarray(f, float)
    s = np.array([f[max(0, t-hold+1):t+1].min() for t in range(len(f))]) if len(f) else np.zeros(1)
    hit = np.flatnonzero(s > F_thr)
    if len(hit):
        t = hit[0]
        return True, float(s[:t].max()) if t else 0., float(s[t]), float(s.max())
    return False, float(s.max()), float('inf'), float(s.max())


def run_instance(inst, a, d: Path):
    forces = [f for f in a.forces for _ in range(a.repeats)]
    cmd = [sys.executable, str(Path(__file__).with_name('soft_grasp.py')), '--backend', a.backend, '--no-render',
           *OBJECTS[inst['object']][0], '--E', str(inst['E']), '--nu', str(inst['nu']), '--rho', str(inst['rho']),
           '--force-sweep', *map(str, forces), '--jitter-mm', str(a.jitter_mm), '--seed', str(inst['instance']),
           '--out', str(d), *a.grasp_args.split()]
    with open(d.with_suffix('.log'), 'w') as log:
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode


def records(inst, d: Path):
    S = json.loads((d/'summary.json').read_text())
    npz = sorted(d.glob('grasp_E*.npz'))
    fn = np.load(npz[0])['fn'] if npz else None                  # (T, envs, 3) normal force per finger
    rows = []
    for r in S['runs']:
        for e in r.get('envs', []):
            k = [x for x in (e.get('hold_force_per_dent_N_per_mm') or []) if x]
            held = bool(e['success'])
            dmg, lo, up, fmax = sustained_damage(fn[:, e['env'], 0], inst['F_thr']) if fn is not None else (None,)*4
            broke = bool(dmg)
            rows.append(dict(**{x: inst.get(x) for x in ('instance', 'object', 'split', 'E', 'nu', 'rho', 'F_thr',
                                                         'strain_limit', 'strain_limit_from')},
                             mass_g=r.get('mass_g'), env=e['env'], force_N=e['force_N'], offset_mm=e['offset_mm'],
                             held=held, lifted_mm=e['lifted_mm'], hold_fn_N=e['hold_fn_N'],
                             felt_stiffness_N_per_mm=float(np.mean(k)) if k else None,
                             strain_hold=e['strain_hold'], strain_peak=e['strain_peak'],
                             d_hold_pct=e['d_hold_pct'], d_peak_pct=e['d_peak_pct'],
                             max_sustained_thumb_N=fmax, damage_lower_N=lo, damage_upper_N=up,
                             broke_strain=held and e['strain_hold'] > inst['strain_limit'],
                             broke=broke, dropped=not held, safe_success=held and not broke))
    return rows


def summarise(rows, out: Path, forces):
    import os
    objs = list(OBJECTS)
    print(f'\n{len(rows)} grasps, {len({r["instance"] for r in rows})} instances')
    print(f"{'object':>13s} {'n':>3s} {'E kPa':>6s} {'F_thr':>6s} {'stiff':>6s}   " +
          ''.join(f'{f:>15.1f}N' for f in forces))
    print(' '*41 + ''.join(f'{"held/brk/ok":>16s}' for _ in forces))
    for o in objs + ['ALL']:
        R = rows if o == 'ALL' else [r for r in rows if r['object'] == o]
        if not R:
            continue
        cells = []
        for f in forces:
            F = [r for r in R if abs(r['force_N']-f) < 1e-6]
            n = max(len(F), 1)
            cells.append(f"{sum(r['held'] for r in F)/n:.2f}/{sum(r['broke'] for r in F)/n:.2f}/"
                         f"{sum(r['safe_success'] for r in F)/n:.2f}")
        st = [r['felt_stiffness_N_per_mm'] for r in R if r['held'] and r['felt_stiffness_N_per_mm']]
        tag = '*' if o in HELD_OUT else ' '
        print(f"{o+tag:>13s} {len({r['instance'] for r in R}):3d} {np.median([r['E'] for r in R])/1e3:6.0f} "
              f"{np.median([r['F_thr'] for r in R]):6.1f} {np.median(st) if st else float('nan'):6.2f}   " +
              ''.join(f'{x:>16s}' for x in cells))
    print('(* held out; n = instances; E, F_thr (thumb N), felt stiffness (N/mm, held grasps): medians)')
    ok = [r for r in rows if r['safe_success']]
    best = {}
    for i in {r['instance'] for r in rows}:
        R = [r for r in rows if r['instance'] == i]
        fs = sorted({r['force_N'] for r in R})
        rate = [np.mean([r['safe_success'] for r in R if r['force_N'] == f]) for f in fs]
        best[i] = max(rate)
    print(f'instances with a force that held safely in every repeat: {np.mean([b >= 1 for b in best.values()]):.2f}; '
          f'with at least one safe grasp: {np.mean([b > 0 for b in best.values()]):.2f}; safe grasps overall '
          f'{len(ok)/max(len(rows), 1):.2f}')
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
    for k, (lab, key) in enumerate((('held', 'held'), ('broke', 'broke'), ('safe success', 'safe_success'))):
        axs[0].plot(forces, [np.mean([r[key] for r in rows if abs(r['force_N']-f) < 1e-6] or [np.nan]) for f in forces],
                    'o-', color=f'C{k}', label=lab)
    axs[0].set(xlabel='index/middle grip force (N, thumb 2x)', ylabel='rate over all instances', title='outcome vs force')
    H = [r for r in rows if r['held'] and r['felt_stiffness_N_per_mm']]
    for j, o in enumerate(objs):
        h = [r for r in H if r['object'] == o]
        if h:
            axs[1].scatter([r['E']/1e3 for r in h], [r['felt_stiffness_N_per_mm'] for r in h], s=10, color=f'C{j % 10}',
                           marker='^' if o in HELD_OUT else 'o', label=o)
    axs[1].set(xscale='log', yscale='log', xlabel='E (kPa, truth)', ylabel='felt stiffness force/dent (N/mm)',
               title='touch cue (held grasps; triangles held out)')
    axs[1].legend(fontsize=6, ncol=2)
    for r in H:
        axs[2].scatter(r['max_sustained_thumb_N']/r['F_thr'], r['strain_hold']/r['strain_limit'], s=8,
                       color='C3' if r['broke'] else 'C2')
    axs[2].axhline(1, color='gray', ls=':')
    axs[2].axvline(1, color='gray', ls=':')
    axs[2].set(xlabel='max sustained thumb force / force threshold (damage: > 1)',
               ylabel='held strain / fitted strain limit', title='damage by force (red) vs strain (held grasps)')
    fig.tight_layout()
    fig.savefig(out/'soft_collect.png', dpi=110)
    print('WROTE', out/'records.jsonl', out/'soft_collect.png')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=Path('outputs/risk_mvp/soft_collect'))
    ap.add_argument('--n', type=int, default=40, help='instances (objects cycle through the ten)')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--objects', nargs='*', default=None,
                    help='cycle only through these objects (e.g. the four pastries); use a --start past the earlier '
                         'instances of the folder so the instance numbers do not repeat')
    ap.add_argument('--forces', type=float, nargs='+', default=[1.5, 2, 2.5, 3, 3.5, 4])
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--jitter-mm', type=float, default=3.)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--backend', default='gpu')
    ap.add_argument('--grasp-args', default='', help='extra soft_grasp.py arguments, e.g. "--hold-s 1.5"')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for i in range(a.start, a.start+a.n):
        inst = sample_instance(i, np.random.default_rng([a.seed, i]), a.objects)
        d = a.out/f'inst{i:04d}'
        if not (d/'summary.json').exists():
            print(f"=== instance {i}  {inst['object']:12s} E {inst['E']/1e3:5.0f} kPa  rho {inst['rho']:4.0f}  "
                  f"force threshold (thumb) {inst['F_thr']:.1f} N", flush=True)
            if run_instance(inst, a, d) != 0 or not (d/'summary.json').exists():
                print(f'    failed, see {d}.log', flush=True)
                continue
        S = json.loads((d/'summary.json').read_text())
        inst.update(strain_limit(inst, [e for r in S['runs'] for e in r.get('envs', [])]))
        (d/'instance.json').write_text(json.dumps(inst, indent=1)+'\n')
    rows = []                         # every finished instance in the folder, including earlier calls
    for f in sorted(a.out.glob('inst*/instance.json')):
        rows += records(json.loads(f.read_text()), f.parent)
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
