"""How well do Astra and the baselines choose grasps? (CPU: reads the sweep's gt.json and vlm_select's choices.json)

Per case (object, placement) the ground truth of a primitive is its success rate over the jitter points, under
--criterion held (default since task 2026-12-05-B: lifted with every pressing finger kept, library.held) or strict
(the pregrasp_search success, drift < 3 mm and < 10 deg). Rates are recomputed from the per-grasp rows
(<oid>.json in the sweep dir) when they are there, so older sweeps can be scored under either criterion. Every
method gives a ranking of primitives (several, one per repeat, for Astra); scores per case, averaged over repeats:
  top1     success rate of the first choice                      (main number)
  top3     the first three contain a primitive with rate >= 0.8 ("works with two retries")
  regret   best rate of the case - top1
Methods:
  fixed      the current template (tripod_y0_t0_M)
  random     uniform over the library (expected values, exact)
  frequent   primitives ranked by mean rate over the TRAIN objects' cases (leaving the case's own object out)
  geometry   library.heuristic_rank: narrowest horizontal width, finger set by width, no tilt, middle height
  astra_<v>  vlm_select answers per prompt variant v (plain, dims, exp = dims + the training objects' results,
             exp2 = exp + rate per direction letter and the five best grasps on the training objects);
             astra_<v>_vote: Borda count over the repeats
  oracle     the best primitive of the case
Cases with no primitive at rate >= 0.8 are reported, and the top1 numbers are also given over the cases where at
least one primitive works ("feasible cases").

  python risk_mvp/grasp/eval.py --gt outputs/risk_mvp/grasp_gt --vlm outputs/risk_mvp/grasp_vlm --out outputs/risk_mvp/grasp_eval
      [--criterion strict]
Writes metrics.json, gt_map.png, topk_bar.png, regret_by_object.png, width_vs_success.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.grasp import library as L  # noqa: E402

GOOD = .8
# the four-group split of risk_mvp/multi_data.SPLIT (rigid groups) + the hen egg as an extra test object
TRAIN = ['012_strawberry', '015_peach', '014_lemon', 'paper_cup', 'glass_cup', 'teacup',
         '056_tennis_ball', '061_foam_brick', '005_tomato_soup_can']
TEST = ['018_plum', 'lightbulb', 'goose_egg_lying', 'egg_lying']
GROUP_ORDER = ('local', 'fragile', 'hard')
FIXED = 'tripod_y0_t0_M'


def load_gt(gt_dir: Path, criterion: str = 'held') -> dict:
    """gt.json with case['rates'] = the success rates under `criterion`: recomputed from the rows files where they
    are there (every primitive that has rows), else the sweep's stored rates ('rates' strict, 'rates_held' held)."""
    gt = json.loads((gt_dir/'gt.json').read_text())
    stored = 'rates_held' if criterion == 'held' else 'rates'
    for c in gt.values():
        c['rates'] = dict(c.get(stored) or {})
    fn = L.held if criterion == 'held' else (lambda r: bool(r['success']))
    for f in gt_dir.glob('*.json'):
        if f.name in ('gt.json', 'summary.json', 'regress.json'):
            continue
        d = json.loads(f.read_text())
        acc = {}
        for r in d.get('rows', []):
            acc.setdefault(f"{d['object']}@{r['placement']}", {}).setdefault(r['prim'], []).append(fn(r))
        for c, by in acc.items():
            if c in gt:
                gt[c]['rates'].update({k: float(np.mean(v)) for k, v in by.items()})
    missing = [c for c, v in gt.items() if not v['rates']]
    if missing:
        raise ValueError(f'no {criterion} rates for {missing[:3]}... (no rows files and no stored {stored})')
    return gt


def prim_order(pids):
    sets = list(L.FINGER_SETS)
    return sorted(pids, key=lambda k: (sets.index(L.parse_pid(k).finger_set), L.parse_pid(k).yaw,
                                       L.parse_pid(k).tilt, L.HEIGHTS.index(L.parse_pid(k).height)))


def borda(rankings, pids):
    score = {k: 0. for k in pids}
    for r in rankings:
        for i, k in enumerate(r):
            if k in score:
                score[k] += len(pids)-i
    return [k for k, _ in sorted(score.items(), key=lambda kv: -kv[1]) if _ > 0]


def rankings(gt, choices):
    """{method: {case: [ranking, ...]}}"""
    pids = prim_order(next(iter(gt.values()))['rates'])
    prims = [L.parse_pid(k) for k in pids]
    out = {'fixed': {}, 'frequent': {}, 'geometry': {}, 'oracle': {}}
    for c, case in gt.items():
        out['fixed'][c] = [[FIXED]] if FIXED in case['rates'] else [[]]
        out['geometry'][c] = [L.heuristic_rank(case['features'], prims)]
        others = [o for o in gt.values() if o['object'] in TRAIN and o['object'] != case['object']]
        mean = {k: np.mean([o['rates'].get(k, 0.) for o in others]) if others else 0. for k in pids}
        out['frequent'][c] = [sorted(pids, key=lambda k: -mean[k])]
        out['oracle'][c] = [sorted(pids, key=lambda k: -case['rates'][k])]
    for c, by_variant in (choices or {}).items():
        if c not in gt:
            continue
        for v, reps in by_variant.items():
            out.setdefault(f'astra_{v}', {})[c] = [r for r in reps]
            out.setdefault(f'astra_{v}_vote', {})[c] = [borda(reps, pids)]
    return out, pids


def score_case(rates, ranks):
    best = max(rates.values())
    t1 = [rates.get(r[0], 0.) if r else 0. for r in ranks]
    t3 = [float(any(rates.get(k, 0.) >= GOOD for k in r[:3])) for r in ranks]
    return dict(top1=float(np.mean(t1)), top3=float(np.mean(t3)), regret=float(best-np.mean(t1)),
                empty=int(sum(not r for r in ranks)))


def random_case(rates):
    v = np.array(list(rates.values()))
    n, g = len(v), int((v >= GOOD).sum())
    return dict(top1=float(v.mean()), top3=1-comb(n-g, 3)/comb(n, 3) if n >= 3 else float(g > 0),
                regret=float(v.max()-v.mean()), empty=0)


def evaluate(gt, choices):
    ranks, pids = rankings(gt, choices)
    per = {m: {c: score_case(gt[c]['rates'], r) for c, r in rk.items()} for m, rk in ranks.items()}
    per['random'] = {c: random_case(case['rates']) for c, case in gt.items()}
    subsets = dict(all=list(gt), feasible=[c for c in gt if max(gt[c]['rates'].values()) >= GOOD],
                   train=[c for c in gt if gt[c]['object'] in TRAIN], test=[c for c in gt if gt[c]['object'] in TEST])
    for g in GROUP_ORDER:
        subsets[g] = [c for c in gt if gt[c].get('group') == g and gt[c]['object'] != 'egg_lying']
    subsets['egg_lying'] = [c for c in gt if gt[c]['object'] == 'egg_lying']
    agg = {}
    for m, pc in per.items():
        agg[m] = {}
        for s, cs in subsets.items():
            cs = [c for c in cs if c in pc]
            if cs:
                agg[m][s] = {k: float(np.mean([pc[c][k] for c in cs])) for k in ('top1', 'top3', 'regret')}
                agg[m][s]['n_cases'] = len(cs)
                agg[m][s]['empty_answers'] = int(sum(pc[c]['empty'] for c in cs))
    infeasible = [c for c in gt if max(gt[c]['rates'].values()) < GOOD]
    return dict(per_case=per, aggregate=agg, infeasible_cases=infeasible, library=pids,
                n_good={c: int(sum(v >= GOOD for v in gt[c]['rates'].values())) for c in gt}), ranks


METHOD_ORDER = ['fixed', 'random', 'frequent', 'geometry', 'astra_plain', 'astra_plain_vote', 'astra_dims',
                'astra_dims_vote', 'astra_exp', 'astra_exp_vote', 'astra_exp2', 'astra_exp2_vote', 'oracle']
COLORS = dict(fixed='#888888', random='#bbbbbb', frequent='#9467bd', geometry='#1f77b4', astra_plain='#ff9f6b',
              astra_plain_vote='#e8590c', astra_dims='#f07c9a', astra_dims_vote='#c2185b', astra_exp='#8fd3e8',
              astra_exp_vote='#00838f', astra_exp2='#b39ddb', astra_exp2_vote='#4527a0', oracle='#2ca02c')


def case_order(gt):
    gi = {g: i for i, g in enumerate(GROUP_ORDER)}
    return sorted(gt, key=lambda c: (gt[c]['object'] == 'egg_lying', gi.get(gt[c].get('group'), 9),
                                     gt[c]['object'] in TEST, gt[c]['object'], gt[c]['placement']))


def plot_gt_map(gt, ranks, pids, path, criterion='held'):
    from risk_mvp.viz import _plt
    plt = _plt()
    cases = case_order(gt)
    M = np.array([[gt[c]['rates'][k] for k in pids] for c in cases])
    fig, ax = plt.subplots(figsize=(max(10, .14*len(pids)+3), .32*len(cases)+2.4))
    ax.imshow(M, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1, interpolation='nearest')
    col = {k: i for i, k in enumerate(pids)}
    marks = [('fixed', 'x', 'k'), ('geometry', 'o', 'tab:blue'), ('astra_dims_vote', '*', 'magenta'),
             ('astra_plain_vote', '^', 'tab:orange'), ('astra_exp_vote', 'D', 'cyan'), ('astra_exp2_vote', 'P', 'purple')]
    for m, mk, cl in marks:
        if m not in ranks:
            continue
        xs, ys = [], []
        for i, c in enumerate(cases):
            r = ranks[m].get(c, [[]])[0]
            if r and r[0] in col:
                xs.append(col[r[0]])
                ys.append(i)
        style = dict(facecolors='none', edgecolors=cl) if mk == 'o' else dict(color=cl)
        ax.scatter(xs, ys, marker=mk, s=40, label=f'{m} 1st choice', **style)
    sets = [L.parse_pid(k).finger_set for k in pids]
    for i in range(1, len(pids)):
        if sets[i] != sets[i-1]:
            ax.axvline(i-.5, color='k', lw=1.5)
        elif L.parse_pid(pids[i]).yaw != L.parse_pid(pids[i-1]).yaw:
            ax.axvline(i-.5, color='k', lw=.3)
    ax.set_xticks(range(len(pids)), [k.split('_', 1)[1].replace('_', ' ') for k in pids], rotation=90, fontsize=5)
    for s in dict.fromkeys(sets):
        idx = [i for i, x in enumerate(sets) if x == s]
        ax.text(np.mean(idx), -1, s, ha='center', va='bottom', fontsize=9, weight='bold')
    ax.set_yticks(range(len(cases)), [f"{c}{'  [test]' if gt[c]['object'] in TEST else ''}" for c in cases], fontsize=7)
    ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(.5, -.22), ncol=4)
    fig.suptitle(f'Ground truth: success rate of every primitive (columns: yaw, tilt, height) on every case '
                 f'(object @ placement yaw), criterion: {criterion}; green = success at every jitter point', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_topk(agg, path):
    from risk_mvp.viz import _plt
    plt = _plt()
    subsets = [s for s in ('all', 'feasible', 'local', 'fragile', 'hard', 'test', 'egg_lying')
               if any(s in agg[m] for m in agg)]
    methods = [m for m in METHOD_ORDER if m in agg]
    fig, axs = plt.subplots(2, 1, figsize=(max(8, 1.5*len(subsets)), 6.5), sharex=True)
    w = .8/len(methods)
    for ax, key, lab in zip(axs, ('top1', 'top3'), ('first choice: mean success rate',
                                                     f'top 3 contains a primitive with rate >= {GOOD}')):
        for j, m in enumerate(methods):
            ys = [agg[m].get(s, {}).get(key, np.nan) for s in subsets]
            xs = np.arange(len(subsets))+(j-(len(methods)-1)/2)*w
            ax.bar(xs, ys, w, color=COLORS.get(m), label=m)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(lab, fontsize=8)
        ax.grid(axis='y', alpha=.3)
    n = {s: next((agg[m][s]['n_cases'] for m in methods if s in agg[m]), 0) for s in subsets}
    axs[1].set_xticks(range(len(subsets)), [f'{s}\n({n[s]} cases)' for s in subsets])
    axs[0].legend(fontsize=7, ncol=5, loc='upper center', bbox_to_anchor=(.5, 1.28))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_regret(gt, per, path):
    from risk_mvp.viz import _plt
    plt = _plt()
    cases = case_order(gt)
    methods = [m for m in ('fixed', 'geometry', 'frequent', 'astra_plain_vote', 'astra_dims_vote', 'astra_exp_vote',
                                   'astra_exp2_vote')
               if m in per]
    fig, ax = plt.subplots(figsize=(max(8, .38*len(cases)), 4))
    w = .8/max(len(methods), 1)
    for j, m in enumerate(methods):
        ax.bar(np.arange(len(cases))+(j-(len(methods)-1)/2)*w, [per[m].get(c, {}).get('regret', np.nan) for c in cases],
               w, color=COLORS.get(m), label=m)
    ax.set_xticks(range(len(cases)), cases, rotation=90, fontsize=7)
    ax.set_ylabel('regret = best rate - first-choice rate')
    ax.legend(fontsize=7, ncol=3)
    ax.grid(axis='y', alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_width(gt, path):
    """Success of the untilted middle-height primitives against the width along their grasp axis, per finger set:
    the hand's measured capability."""
    from risk_mvp.viz import _plt
    plt = _plt()
    sets = [s for s in L.FINGER_SETS if any(k.startswith(s+'_') for k in next(iter(gt.values()))['rates'])]
    fig, axs = plt.subplots(1, len(sets), figsize=(4*len(sets), 3.4), sharey=True, squeeze=False)
    for ax, s in zip(axs[0], sets):
        for c in gt.values():
            for k, r in c['rates'].items():
                p = L.parse_pid(k)
                if p.finger_set == s and p.tilt == 0 and p.height == 'M':
                    ax.scatter(c['features']['width_m'][str(p.yaw)]*1000, r, s=14, alpha=.6,
                               color='tab:red' if c['object'] == 'egg_lying' else 'tab:blue')
        ax.set_title(s)
        ax.set_xlabel('width along the grasp axis (mm)')
        ax.grid(alpha=.3)
    axs[0, 0].set_ylabel('success rate (tilt 0, height M)')
    fig.suptitle('What each finger set holds, by width (red: hen egg)', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gt', type=Path, required=True, help='sweep output dir (gt.json)')
    ap.add_argument('--vlm', type=Path, default=None, help='vlm_select output dir (choices.json)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--criterion', default='held', choices=list(L.CRITERIA))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    gt = load_gt(a.gt, a.criterion)
    choices = None
    if a.vlm and (a.vlm/'choices.json').exists():
        choices = json.loads((a.vlm/'choices.json').read_text())
    res, ranks = evaluate(gt, choices)
    res['criterion'] = a.criterion
    (a.out/'metrics.json').write_text(json.dumps(res, indent=1)+'\n')
    plot_gt_map(gt, ranks, res['library'], a.out/'gt_map.png', a.criterion)
    plot_topk(res['aggregate'], a.out/'topk_bar.png')
    plot_regret(gt, res['per_case'], a.out/'regret_by_object.png')
    plot_width(gt, a.out/'width_vs_success.png')
    for m in METHOD_ORDER:
        if m in res['aggregate']:
            s = res['aggregate'][m]
            print(f"{m:18s} " + '  '.join(f"{k}: top1 {v['top1']:.2f} top3 {v['top3']:.2f}" for k, v in s.items()
                                          if k in ('all', 'feasible', 'test')))
    print(f"infeasible cases (no primitive >= {GOOD}): {res['infeasible_cases']}")
    print('WROTE', a.out)


if __name__ == '__main__':
    main()
