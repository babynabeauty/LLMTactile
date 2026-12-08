"""Run a frontend policy on a split and score it by stage; compare runs (5090, Genesis). Locked.

  # the agent's loop (training objects; any --seed for a fresh set of layouts)
  python risk_mvp/frontend/eval_stages.py run --policy risk_mvp/frontend/policy.py --split train \\
      --out outputs/risk_mvp/frontend/dev/run01
  python risk_mvp/frontend/eval_stages.py run --policy ... --split train --objects teacup --layouts 8 --out ...
  # held-out objects (and the extra lying egg): only the task script runs these (FRONTEND_HOLDOUT=1)
  FRONTEND_HOLDOUT=1 python risk_mvp/frontend/eval_stages.py run --policy ... --split holdout --out ...
  # hold force: by default every finger gets at least the force that holds the object (--hold sufficient, safety
  # factor --hold-k or $FRONTEND_HOLD_K); --hold plan uses the plan's own forces (tasks D-F)
  # end-to-end (task grasp-H): judge damage against each layout's hidden threshold (--damage); force from the plan
  # (--hold plan) or from the force module (--hold moduleB --astra outputs/risk_mvp/frontend/astra_props.json)
  # first-attempt observations of the training layouts, no grasp (to check which objects trigger a policy branch)
  python risk_mvp/frontend/eval_stages.py obs --out outputs/risk_mvp/frontend/obs_train_seed0.pkl
  # figure and table of several runs (label=dir)
  python risk_mvp/frontend/eval_stages.py compare template=DIR frequent=DIR agent=DIR --out DIR

run writes results.json (layouts, every attempt with its plan and named outcome, summary, md5 of the locked files
and of the policy, the policy's source) and summary.txt, and prints the summary: per stage the share of layouts
whose last attempt got that far, the share held at the first attempt, attempts per layout, last outcomes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.frontend import harness as H  # noqa: E402

COLORS = dict(agent='#257de0', template='#f47230', frequent='#00b894')
EXTRA = ('#f2a600', '#008a17', '#8e44ad')
INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def cmd_run(a):
    if a.split in H.SCORED_BY_TASK and os.environ.get('FRONTEND_HOLDOUT') != '1':
        sys.exit('the held-out objects are scored only by the task script (set FRONTEND_HOLDOUT=1 there)')
    objects = a.objects or list(H.SPLITS[a.split])
    if a.objects and not set(a.objects) <= set(H.SPLITS[a.split]):
        sys.exit(f'--objects must be from the {a.split} split: {H.SPLITS[a.split]}')
    seed = H.SPLIT_SEED[a.split] if a.seed is None else a.seed
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    policy = H.load_policy(a.policy)
    astra = None
    if a.hold.startswith('moduleB'):
        if not a.astra:
            sys.exit('--hold moduleB(_loop) needs --astra <astra_props.json>')
        astra = json.loads(Path(a.astra).read_text())
        missing = [o for o in objects if o not in astra]
        if missing:
            sys.exit(f'no Astra estimate for {missing} in {a.astra}')
    t0 = time.time()
    records, timing = [], {}
    for oid in objects:
        t1 = time.time()
        lays = H.layouts(oid, a.layouts, seed)
        runner = H.SimRunner(oid, lays, backend=a.backend, hold=a.hold, hold_k=a.hold_k,
                             damage=a.damage, astra=astra[oid] if astra else None, trace=a.trace)
        recs = H.evaluate_object(oid, policy, lays, runner, seed)
        if a.trace:                                    # last attempt of every layout, ticks of close / lift / hold
            import pickle
            (out/'traces').mkdir(exist_ok=True)
            with open(out/'traces'/f'{oid}.pkl', 'wb') as f:
                pickle.dump({l['layout']: runner.traces.get(l['layout']) for l in lays}, f)
        records += recs
        timing[oid] = round(time.time()-t1, 1)
        b = H.summarize(recs)['all']
        print(f'  {oid}: held {b["held"]:.0%} of {b["n"]}, {timing[oid]:.0f} s', flush=True)
        del runner
    s = H.summarize(records)
    text = H.format_summary(s)
    print(text)
    res = dict(split=a.split, seed=seed, layouts_per_object=a.layouts, objects=objects, policy=str(a.policy),
               hold=a.hold, hold_k=a.hold_k, damage=a.damage, astra=a.astra,
                   astra_props={o: astra[o] for o in objects} if astra else None,
               policy_md5=H.file_md5(a.policy), policy_source=Path(a.policy).read_text(),
               locked_md5={p: H.file_md5(ROOT/p) for p in H.LOCKED}, wall_s=round(time.time()-t0, 1),
               seconds_per_object=timing, summary=s, records=records)
    (out/'results.json').write_text(json.dumps(res, indent=1, default=lambda o: np.asarray(o).tolist())+'\n')
    (out/'summary.txt').write_text(f'{a.policy} on {a.split} (seed {seed}, {a.layouts} layouts per object, '
                                   f'hold force {a.hold}' + (f' k={a.hold_k:g}' if a.hold == 'sufficient' else '')
                                   + (', damage judged' if a.damage else '') + ')\n'
                                   + text+'\n')
    print('WROTE', out/'results.json')


def cmd_obs(a):
    """First-attempt observations of every training layout (no grasp; one scene build per object), for checking
    offline which training objects trigger which branch of a policy."""
    import pickle
    seed = H.SPLIT_SEED['train'] if a.seed is None else a.seed
    out = {}
    for oid in H.SPLITS['train']:
        lays = H.layouts(oid, a.layouts, seed)
        runner = H.SimRunner(oid, lays, backend=a.backend)
        out[oid] = H.first_observations(oid, lays, runner, seed)
        del runner
        print(f'  {oid}: {len(out[oid])} observations', flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'wb') as f:
        pickle.dump(dict(seed=seed, layouts_per_object=a.layouts, obs=out), f)
    print('WROTE', a.out)


def load_runs(specs):
    runs = []
    for s in specs:
        label, _, d = s.partition('=')
        runs.append((label, json.loads((Path(d)/'results.json').read_text())))
    return runs


def cmd_compare(a):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    runs = load_runs(a.runs)
    splits = [s for s in ('train', 'holdout') if any(r['split'] == s for _, r in runs)]
    labels = list(dict.fromkeys(l for l, _ in runs))
    extra = iter(EXTRA)
    col = {l: COLORS.get(l) or next(extra) for l in labels}
    fig, axes = plt.subplots(1, len(splits), figsize=(5.2*len(splits), 3.8), squeeze=False)
    rows = []
    for ax, sp in zip(axes[0], splits):
        mine = [(l, r) for l, r in runs if r['split'] == sp]
        w = .8/len(mine)
        for i, (l, r) in enumerate(mine):
            b = r['summary']['all']
            vals = [b[s] for s in H.STAGES]
            xs = np.arange(len(H.STAGES))+(i-(len(mine)-1)/2)*w
            ax.bar(xs, vals, w*.92, color=col[l], label=l)
            for x, v in zip(xs, vals):
                ax.text(x, v+.02, f'{v:.0%}', ha='center', fontsize=7.5, color=INK)
            rows.append((sp, l, b['n'], *vals, b['first_held'], b['mean_attempts']))
        ax.set_xticks(range(len(H.STAGES)), ['reached the object', 'all pressing fingers\ntouched', 'held after lift'])
        ax.set_ylim(0, 1.1)
        ax.set_yticks([0, .25, .5, .75, 1], ['0', '25%', '50%', '75%', '100%'])
        ax.grid(axis='y', color=GRID, lw=.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        objs = ', '.join(mine[0][1]['objects'])
        ax.set_title(f'{sp}: {objs}\n({mine[0][1]["layouts_per_object"]} random layouts each)', loc='left',
                     fontsize=9, color=INK)
        ax.legend(frameon=False, fontsize=8, loc='upper right')
    axes[0][0].set_ylabel('share of layouts (last attempt)')
    fig.tight_layout()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/'compare.png', dpi=150, facecolor='white')
    md = ['| split | policy | layouts | reach | touch | held | held at 1st attempt | attempts |', '|'+'---|'*8]
    md += [f'| {sp} | {l} | {n} | {r:.0%} | {t:.0%} | {h:.0%} | {f:.0%} | {m:.2f} |'
           for sp, l, n, r, t, h, f, m in rows]
    # held rate per object: a policy can win on average and still break one object
    md += ['', '| split | object | '+' | '.join(labels)+' |', '|'+'---|'*(2+len(labels))]
    for sp in splits:
        mine = {l: r for l, r in runs if r['split'] == sp}
        objs = list(dict.fromkeys(o for r in mine.values() for o in r['objects']))
        for o in objs:
            cells = [f"{mine[l]['summary']['per_object'][o]['held']:.0%}"
                     if l in mine and o in mine[l]['summary'].get('per_object', {}) else '' for l in labels]
            md.append(f'| {sp} | {o} | '+' | '.join(cells)+' |')
    (out/'compare.md').write_text('\n'.join(md)+'\n')
    print('\n'.join(md))
    print('WROTE', out/'compare.png', out/'compare.md')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--policy', default=str(ROOT/'risk_mvp/frontend/policy.py'))
    r.add_argument('--split', choices=list(H.SPLITS), default='train')
    r.add_argument('--objects', nargs='*')
    r.add_argument('--layouts', type=int, default=24)
    r.add_argument('--seed', type=int, default=None, help='default: the split\'s fixed seed')
    r.add_argument('--out', required=True)
    r.add_argument('--backend', default='gpu')
    r.add_argument('--hold', choices=H.HOLD_MODES, default='sufficient',
                   help="sufficient: every finger at least the force that holds the object (true mass and friction); "
                        "plan: the plan's forces (tasks D-F)")
    r.add_argument('--hold-k', type=float, default=float(os.environ.get('FRONTEND_HOLD_K', H.HOLD_K)),
                   help='safety factor of the sufficient hold force (default: $FRONTEND_HOLD_K, else harness.HOLD_K)')
    r.add_argument('--damage', action='store_true',
                   help="judge damage against each layout's hidden threshold (outcome 'broke')")
    r.add_argument('--trace', action='store_true',
                   help='record per tick (close, lift, hold) of each layout\'s last attempt: object pose in the wrist '
                        'frame, finger normal / tangential force, contact (traces/<object>.pkl)')
    r.add_argument('--astra', default=None, help='astra_props.json (needed by --hold moduleB)')
    o = sub.add_parser('obs', help='first-attempt observations of the training layouts (pickle), no grasp')
    o.add_argument('--layouts', type=int, default=24)
    o.add_argument('--seed', type=int, default=None)
    o.add_argument('--out', required=True)
    o.add_argument('--backend', default='gpu')
    c = sub.add_parser('compare')
    c.add_argument('runs', nargs='+', help='label=results_dir')
    c.add_argument('--out', required=True)
    a = ap.parse_args()
    dict(run=cmd_run, obs=cmd_obs, compare=cmd_compare)[a.cmd](a)


if __name__ == '__main__':
    main()
