"""Figures of the grasp-selection line (tasks 2026-12-05-grasp-A, -B, -C): docs/grasp_selection.md.

  python docs_figs/grasp_selection.py --extract   # re-score the three tasks' uploads from git history -> JSON
  python docs_figs/grasp_selection.py             # figures from docs_figs/grasp_selection_data.json

--extract reads the result commits of the three tasks (tmp_results/ is replaced by every upload, so the data are
taken from git history), scores every method with risk_mvp/grasp/eval.py under both criteria and writes
grasp_selection_data.json, so the figures never depend on what tmp_results holds now.
  A  commit 05ac618: ground truth grasp_gt (wrap as first implemented), Astra plain / dims
  B  commit 36b2eda: ground truth grasp_gt_v2 (wrap fixed), Astra plain / dims / exp
  C  commit e0b7777: Astra exp2, scored on B's ground truth
Writes grasp_selection_progress.png and grasp_selection_cases.png.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
DATA = OUT/'grasp_selection_data.json'
COMMITS = dict(A='05ac618', B='36b2eda', C='e0b7777')
METHODS = ['fixed', 'random', 'frequent', 'geometry', 'astra_plain', 'astra_dims', 'astra_exp', 'astra_exp2', 'oracle']


def git_dir(commit, path, dst):
    """Extract tmp_results/<path> of a commit into dst."""
    arc = subprocess.run(['git', 'archive', commit, f'tmp_results/{path}'], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(['tar', '-x', '-C', str(dst)], input=arc, check=True)
    return Path(dst)/'tmp_results'/path


def extract():
    from risk_mvp.grasp.eval import evaluate, load_gt
    out = {}
    with tempfile.TemporaryDirectory() as td:
        gt_a = git_dir(COMMITS['A'], 'grasp_gt', td)
        ch_a = json.loads(git_dir(COMMITS['A'], 'grasp_vlm/choices.json', td).read_text())
        gt_b = git_dir(COMMITS['B'], 'grasp_gt_v2', td)
        ch_b = json.loads(git_dir(COMMITS['B'], 'grasp_vlm/choices.json', td).read_text())
        ch_c = json.loads(git_dir(COMMITS['C'], 'grasp_vlm/choices.json', td).read_text())
        for crit in ('held', 'strict'):
            ga, gb = load_gt(gt_a, crit), load_gt(gt_b, crit)
            ra, _ = evaluate(ga, {c: {v: r for v, r in by.items() if v in ('plain', 'dims')} for c, by in ch_a.items()})
            rb, _ = evaluate(gb, {c: {v: r for v, r in by.items() if v in ('plain', 'dims', 'exp')} for c, by in ch_b.items()})
            rc, _ = evaluate(gb, {c: {v: r for v, r in by.items() if v == 'exp2'} for c, by in ch_c.items()})
            test = [c for c in rb['per_case']['oracle'] if c in rc['per_case'].get('astra_exp2', {})]
            pick = lambda res, m, s: res['aggregate'].get(m, {}).get(s)          # noqa: E731
            out[crit] = dict(
                A={m: dict(all=pick(ra, m, 'all'), test=pick(ra, m, 'test')) for m in METHODS if m in ra['aggregate']},
                B={m: dict(all=pick(rb, m, 'all'), test=pick(rb, m, 'test')) for m in METHODS if m in rb['aggregate']},
                C={m: dict(test=pick(rc, m, 'test')) for m in ('astra_exp2',)},
                test_cases=sorted(test),
                per_case={m: {c: (rc if m == 'astra_exp2' else rb)['per_case'][m][c]['top1'] for c in test}
                          for m in ('fixed', 'frequent', 'geometry', 'astra_dims', 'astra_exp', 'astra_exp2', 'oracle')},
                feasible_cases=dict(A=26-len(ra['infeasible_cases']), B=26-len(rb['infeasible_cases'])))
        out['choices_exp2'] = {c: ch_c[c]['exp2'] for c in ch_c if 'exp2' in ch_c[c]}
    out['commits'] = COMMITS
    DATA.write_text(json.dumps(out, indent=1)+'\n')
    print('WROTE', DATA)


# ---------------------------------------------------------------- figures
INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
ASTRA = '#257de0'
BASE = dict(oracle=('#008a17', 'best primitive (oracle)', (0, (1, 1.5))),
            frequent=('#00b894', 'train-frequent', (0, (6, 2))),
            fixed=('#f47230', 'fixed template', '-'),
            geometry=('#f2a600', 'geometry heuristic', (0, (3, 1.5, 1, 1.5))))


def _plt():
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
    return plt


def _refs(ax, vals, x1):
    """Baselines as horizontal reference lines, each labelled at the right end (label nudged apart if close)."""
    placed = []
    for m, v in sorted(vals.items(), key=lambda kv: -kv[1]):
        col, lab, ls = BASE[m]
        ax.hlines(v, -.3, x1-.1, color=col, lw=1.6, ls=ls, zorder=1, label=f'{lab}')
        y = v
        while any(abs(y-p) < .04 for p in placed):
            y -= .04
        placed.append(y)
        ax.text(x1, y, f'{lab} {v:.2f}', color=INK, fontsize=8, va='center', ha='left')


def fig_progress(d, path):
    plt = _plt()
    h = d['held']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.45]))
    # left: all 26 cases, Astra without experience, before / after the wrap fix
    xs = [0, 1]
    ys = [h['A']['astra_dims']['all']['top1'], h['B']['astra_dims']['all']['top1']]
    _refs(a1, {m: h['B'][m]['all']['top1'] for m in BASE}, 1.35)
    a1.plot(xs, ys, color=ASTRA, lw=2, marker='o', ms=8, mec='white', mew=2, zorder=3, label='Astra')
    for x, y in zip(xs, ys):
        a1.text(x, y-.06, f'{y:.2f}', ha='center', color=INK, fontsize=9, weight='bold')
    a1.set_xticks(xs, ['A: wrap as first\nimplemented', 'B: wrap fixed'])
    a1.set_xlim(-.3, 2.45)
    a1.set_title('All 26 cases: Astra choosing from the image', loc='left', color=INK, fontsize=10)
    a1.set_ylabel('first choice: mean success rate ("held")')
    # right: 8 test cases, adding the hand's experience
    stages = [('A', 'astra_dims', 'A: image + sizes\n(wrap bug)'), ('B', 'astra_dims', 'B: image + sizes'),
              ('B', 'astra_exp', 'B: + experience\n(partial)'), ('C', 'astra_exp2', 'C: + experience\n(full)')]
    ys = [h[s][m]['test']['top1'] for s, m, _ in stages]
    xs = list(range(len(stages)))
    _refs(a2, {m: h['B'][m]['test']['top1'] for m in BASE}, len(stages)-.55)
    a2.plot(xs, ys, color=ASTRA, lw=2, marker='o', ms=8, mec='white', mew=2, zorder=3)
    for x, y in zip(xs, ys):
        a2.text(x, y-.06, f'{y:.2f}', ha='center', color=INK, fontsize=9, weight='bold')
    a2.text(xs[-1]-.05, ys[-1]+.04, 'Astra', color=ASTRA, fontsize=9, weight='bold', ha='right')
    a2.set_xticks(xs, [s[2] for s in stages])
    a2.set_xlim(-.3, len(stages)+.9)
    a2.set_title('8 held-out test cases: adding this hand\'s experience', loc='left', color=INK, fontsize=10)
    for ax in (a1, a2):
        ax.set_ylim(0, 1)
        ax.grid(axis='y', color=GRID, lw=.8)
        ax.set_axisbelow(True)
    h1, l1 = a1.get_legend_handles_labels()
    fig.legend(h1, l1, loc='lower center', ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(.5, -.01))
    fig.suptitle('Astra picking a grasp: success of its first choice (horizontal lines: the same cases\' baselines, '
                 'on the fixed-wrap ground truth)', x=.01, ha='left', color=INK, fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, .97))
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def fig_cases(d, path):
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    h = d['held']
    cases = h['test_cases']
    rows = [('fixed', 'fixed template'), ('geometry', 'geometry heuristic'), ('frequent', 'train-frequent'),
            ('astra_dims', 'Astra: image + sizes'), ('astra_exp', 'Astra: + experience (partial)'),
            ('astra_exp2', 'Astra: + experience (full)'), ('oracle', 'best primitive (oracle)')]
    M = np.array([[h['per_case'][m][c] for c in cases] for m, _ in rows])
    cmap = LinearSegmentedColormap.from_list('blue', ['#f3f8fe', '#9cc4f2', '#257de0', '#0d3f80'])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=8,
                    color='white' if M[i, j] > .55 else INK)
    ax.set_xticks(range(len(cases)), [c.replace('_lying', ' (lying)').replace('018_', '').replace('@', '\n@') + '°'
                                      for c in cases], fontsize=8)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(cases)), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which='minor', color='white', lw=2)
    ax.tick_params(which='both', length=0)
    ax.set_title('Per test case: success rate of the first choice ("held"; Astra rows averaged over 3 asks)',
                 loc='left', color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--extract', action='store_true')
    a = ap.parse_args()
    if a.extract:
        extract()
    d = json.loads(DATA.read_text())
    fig_progress(d, OUT/'grasp_selection_progress.png')
    fig_cases(d, OUT/'grasp_selection_cases.png')
    print('WROTE', OUT/'grasp_selection_progress.png', OUT/'grasp_selection_cases.png')


if __name__ == '__main__':
    main()
