"""Ground-truth sweep (5090): every grasp primitive of the library on every object and placement, with jitter.

For each object one GraspScene with E = (primitives per finger set) x (jitter points) envs; for each placement yaw
and each finger set the episode of grasp/episode.py runs once on all envs (the same phases and success criterion
as pregrasp_search). The ground truth of a primitive on one case (object, placement) is its success rate over the
jitter points, under two criteria: `rates` = the strict pregrasp_search success (drift < 3 mm, < 10 deg; the
risk pipeline's snapshot criterion) and `rates_held` = library.held (lifted with every pressing finger kept; the
grasp-selection criterion from task 2026-12-05-B); every grasp also gets one named outcome (library.outcome), its contact points in the object frame
and the region each contact falls in (mesh-only partition, K regions, seed 0: independent of the grasp).

  python risk_mvp/grasp/sweep.py --out outputs/risk_mvp/grasp_gt                       # default objects, 0/90 deg
  python risk_mvp/grasp/sweep.py --objects 056_tennis_ball --placements 0 --sets tripod   # quick look
  # regression against pregrasp_search (template pose, its 45-point world grid):
  python risk_mvp/grasp/sweep.py --objects 056_tennis_ball --sets tripod --yaws 0 --tilts 0 --heights M \\
      --jitter old --placements 0 --out outputs/risk_mvp/grasp_regress/new
Writes <oid>.json (every grasp), gt.json (per case: success rate and outcome counts per primitive, geometry
features), summary.json, stage_failures.png, and with --replay <oid>_best_frames.png and overview.png.
Earlier results in the same --out are kept and merged per primitive (gt.json) and per finger set and placement
(<oid>.json), so objects or finger sets can be (re)run in several calls: e.g. only `--sets wrap` again.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.grasp import library as L  # noqa: E402

# 12 rigid objects of the four-group split (multi_data.SPLIT) + the hen egg lying on the bare table
DEFAULT_OBJECTS = ['012_strawberry', '015_peach', '014_lemon', '018_plum',
                   'paper_cup', 'glass_cup', 'teacup', 'lightbulb',
                   '056_tennis_ball', '061_foam_brick', '005_tomato_soup_can', 'goose_egg_lying',
                   'egg_lying']
K_REGIONS = 5


def case_key(oid, placement):
    return f'{oid}@{int(placement)}'


def jitter_set(name):
    if name == 'default':
        return L.JITTER
    if name == 'none':
        return ((0., 0.),)
    if name == 'old':
        return 'old'
    raise ValueError(name)


def plan(prims, verts, jit):
    """Per env: primitive id, jitter index, wrist offset relative to the object centre, quaternion."""
    rows = []
    for p in prims:
        pose = L.palm_pose(p, verts)
        if jit == 'old':           # pregrasp_search's default grid, world offsets
            from risk_mvp.pregrasp_search import grid
            J = grid()
        else:
            J = L.jitter_world(p, jit)
        for j, d in enumerate(J):
            rows.append((p.id, j, pose['offset']+d, pose['quat'], d))
    return rows


def run_object(oid, a, prims_by_set, out):
    from risk_mvp import objects as O
    from risk_mvp.scene import GraspScene
    from risk_mvp.grasp.episode import run_grasp_episode
    from risk_mvp.regions import object_mesh, partition
    info = O.load(oid)
    mesh_v = np.asarray(info['mesh'].convex_hull.vertices)
    hull = object_mesh(O.region_spec(oid))
    part = partition(hull, K_REGIONS, seed=0)
    jit = jitter_set(a.jitter)
    n_env = {fs: len(plan(ps, L.world_verts(mesh_v, 0), jit)) for fs, ps in prims_by_set.items()}
    E = max(n_env.values())
    t0 = time.time()
    sc = GraspScene(oid, E, backend=a.backend)
    build_s = time.time()-t0
    cases, all_rows = {}, []
    for yaw_o in a.placements:
        verts = L.world_verts(mesh_v, yaw_o)
        feats = L.geometry_features(verts, sorted({p.yaw for ps in prims_by_set.values() for p in ps}))
        case = dict(object=oid, placement=int(yaw_o), group=O.CATALOG[oid].get('group'), features=feats,
                    rates={}, rates_held={}, outcomes={}, n_jitter={})
        for fs, prims in prims_by_set.items():
            t1 = time.time()
            pl = plan(prims, verts, jit)
            pad = E-len(pl)                                 # a smaller set fills the scene with copies (ignored)
            pl_full = pl+[pl[-1]]*pad
            spec = L.template(fs)
            rows, _ = run_grasp_episode(sc, spec, np.array([r[2] for r in pl_full]), np.array([r[3] for r in pl_full]),
                                        fingers=L.FINGER_SETS[fs]['fingers'], targets=L.FINGER_SETS[fs]['targets'],
                                        placement_yaw_deg=yaw_o)
            for (p_id, j, off, q, d), r in zip(pl, rows[:len(pl)]):
                r.update(prim=p_id, finger_set=fs, placement=int(yaw_o), jitter=j, jitter_m=np.round(d, 4).tolist(),
                         outcome=L.outcome(r), held=L.held(r),
                         contact_region={f: int(part.region_of(np.array(pt))) for f, pt in r['contact_obj_m'].items()})
                all_rows.append(r)
            for p in prims:
                mine = [r for r in rows[:len(pl)] if r['prim'] == p.id]
                case['rates'][p.id] = float(np.mean([r['success'] for r in mine]))
                case['rates_held'][p.id] = float(np.mean([r['held'] for r in mine]))
                case['outcomes'][p.id] = dict(Counter(r['outcome'] for r in mine))
                case['n_jitter'][p.id] = len(mine)
            print(f'  {oid} @{yaw_o} {fs}: {sum(r["success"] for r in rows[:len(pl)])}/{len(pl)} strict successes, '
                  f'{sum(L.held(r) for r in rows[:len(pl)])} held, '
                  f'{time.time()-t1:.0f} s', flush=True)
        cases[case_key(oid, yaw_o)] = case
    rows_path = out/f'{oid}.json'
    if rows_path.exists():                      # keep the rows of finger sets / placements not rerun now
        rerun = {(fs, int(y)) for fs in prims_by_set for y in a.placements}
        old = [r for r in json.loads(rows_path.read_text())['rows'] if (r['finger_set'], r['placement']) not in rerun]
        all_rows = old+all_rows
    rows_path.write_text(json.dumps(dict(object=oid, rows=all_rows), indent=0)+'\n')
    return cases, dict(build_s=build_s, wall_s=time.time()-t0, envs=E, k_regions=K_REGIONS,
                       n_success=int(sum(r['success'] for r in all_rows)), of=len(all_rows))


def merge_cases(gt, cases):
    """Put new cases into gt; for a case already there, the new primitives replace the old ones and the others stay."""
    for k, c in cases.items():
        if k not in gt:
            gt[k] = c
            continue
        g = gt[k]
        g['features'] = c['features']
        for f in ('rates', 'rates_held', 'outcomes', 'n_jitter'):
            g.setdefault(f, {}).update(c.get(f, {}))


def replay(oid, case, out, backend):
    """Best primitive of the case (highest held rate, then strict rate; ties: closest to the template) in a one-env
    scene with cameras."""
    from risk_mvp import objects as O, viz
    from risk_mvp.scene import GraspScene
    from risk_mvp.pregrasp_search import CAMERAS
    from risk_mvp.grasp.episode import run_grasp_episode
    rates = {k: case.get('rates_held', {}).get(k, 0.)+1e-3*v for k, v in case['rates'].items()}
    best = max(rates, key=lambda k: (rates[k], -abs(L.parse_pid(k).yaw), -abs(L.parse_pid(k).tilt)))
    p = L.parse_pid(best)
    info = O.load(oid)
    verts = L.world_verts(np.asarray(info['mesh'].convex_hull.vertices), case['placement'])
    pose = L.palm_pose(p, verts)
    rs = GraspScene(oid, 1, backend=backend, cameras=CAMERAS)
    frames, labels = [], []

    def snap(phase):
        for v, img in enumerate(rs.render()):
            frames.append(img)
            labels.append(f'{phase} (view {v})')
    rs.reset(yaw=np.full(1, np.deg2rad(case['placement'])))
    snap('start')
    run_grasp_episode(rs, L.template(p.finger_set), pose['offset'][None], pose['quat'][None],
                      fingers=L.FINGER_SETS[p.finger_set]['fingers'], targets=L.FINGER_SETS[p.finger_set]['targets'],
                      placement_yaw_deg=case['placement'], on_phase_end=snap)
    order = list(range(0, len(frames), 2))+list(range(1, len(frames), 2))
    viz.keyframes([frames[i] for i in order], [labels[i] for i in order], out/f'{oid}_best_frames.png',
                  cols=len(frames)//2)
    return frames[-2], f'{oid} @{case["placement"]}: {best} (held {rates[best]:.0%})'


def plot_stage_failures(gt, path):
    """Outcome shares per finger set, over every grasp of every case."""
    from risk_mvp.viz import _plt
    plt = _plt()
    sets = [s for s in L.FINGER_SETS if any(k.startswith(s+'_') for c in gt.values() for k in c['outcomes'])]
    counts = {s: Counter() for s in sets}
    for c in gt.values():
        for k, oc in c['outcomes'].items():
            counts[k.split('_')[0]].update(oc)
    fig, ax = plt.subplots(figsize=(8, 3.2+.3*len(sets)))
    cmap = plt.get_cmap('tab20')
    for i, s in enumerate(sets):
        tot = max(sum(counts[s].values()), 1)
        left = 0.
        for j, o in enumerate(L.OUTCOMES):
            v = counts[s][o]/tot
            if v:
                ax.barh(i, v, left=left, color='tab:green' if o == 'success' else cmap(j), label=o)
                if v > .04:
                    ax.text(left+v/2, i, f'{v:.0%}', ha='center', va='center', fontsize=7)
                left += v
    h, lab = ax.get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    ax.legend(uniq.values(), uniq.keys(), fontsize=7, ncol=4, loc='upper center', bbox_to_anchor=(.5, -.18))
    ax.set_yticks(range(len(sets)), sets)
    ax.set_xlim(0, 1)
    ax.set_title(f'Outcome of every grasp, by finger set ({len(gt)} cases); first named reason in execution order')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/grasp_gt')
    ap.add_argument('--objects', nargs='*', default=None)
    ap.add_argument('--placements', type=float, nargs='+', default=[0, 90], help='object yaw on the table, deg')
    ap.add_argument('--sets', nargs='+', default=list(L.FINGER_SETS), choices=list(L.FINGER_SETS))
    ap.add_argument('--yaws', type=int, nargs='+', default=list(L.YAWS))
    ap.add_argument('--tilts', type=int, nargs='+', default=list(L.TILTS))
    ap.add_argument('--heights', nargs='+', default=list(L.HEIGHTS), choices=list(L.HEIGHTS))
    ap.add_argument('--jitter', default='default', choices=['default', 'none', 'old'],
                    help="default: centre and +-5 mm along the grasp axis and vertical; old: pregrasp_search's grid")
    ap.add_argument('--replay', action='store_true', help='keyframes of the best primitive per object (placement 0)')
    ap.add_argument('--backend', default='gpu')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from risk_mvp import objects as O
    ids = a.objects or DEFAULT_OBJECTS
    O.download(ids)
    prims_by_set = {fs: L.library([fs], a.yaws, a.tilts, a.heights) for fs in a.sets}
    gt_path, sum_path = a.out/'gt.json', a.out/'summary.json'
    gt = json.loads(gt_path.read_text()) if gt_path.exists() else {}
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    summary.setdefault('_runs', []).append(dict(commit=commit, argv=sys.argv[1:], objects=ids,
                                                time=time.strftime('%Y-%m-%d %H:%M:%S')))
    summary['_library'] = dict(sets=a.sets, yaws=a.yaws, tilts=a.tilts, heights=a.heights, jitter=a.jitter,
                               height_frac=L.HEIGHT_FRAC, jitter_m=L.JITTER if a.jitter == 'default' else a.jitter)
    print(f'grasp sweep {commit}: {len(ids)} objects x {len(a.placements)} placements x '
          f'{sum(len(v) for v in prims_by_set.values())} primitives -> {a.out}', flush=True)
    held = []
    for oid in ids:
        try:
            cases, info = run_object(oid, a, prims_by_set, a.out)
            merge_cases(gt, cases)
            cases = {k: gt[k] for k in cases}
            summary[oid] = dict(info, **{
                f'{name}_{crit}': {k: fn(c.get(key, {})) for k, c in cases.items()}
                for crit, key in (('strict', 'rates'), ('held', 'rates_held'))
                for name, fn in (('best_rate', lambda r: max(r.values(), default=None)),
                                 ('n_primitives_ok', lambda r: sum(v >= .8 for v in r.values())),
                                 ('template_rate', lambda r: r.get('tripod_y0_t0_M')))})
            if a.replay:
                held.append(replay(oid, cases[case_key(oid, a.placements[0])], a.out, a.backend))
        except Exception as exc:                       # noqa: BLE001
            import traceback
            summary[oid] = dict(error=f'{type(exc).__name__}: {exc}', trace=traceback.format_exc()[-3000:])
            print(summary[oid]['trace'], flush=True)
        print(oid, json.dumps({k: v for k, v in summary[oid].items() if k != 'trace'}), flush=True)
        gt_path.write_text(json.dumps(gt, indent=1)+'\n')
        sum_path.write_text(json.dumps(summary, indent=1)+'\n')
    if gt:
        plot_stage_failures(gt, a.out/'stage_failures.png')
    if held:
        from risk_mvp import viz
        viz.keyframes([h[0] for h in held], [h[1] for h in held], a.out/'overview.png', cols=4)
    print('WROTE', gt_path, sum_path)


if __name__ == '__main__':
    main()
