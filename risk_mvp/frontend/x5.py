"""Task 2026-12-11-grasp-X5: PoseCoder (policies/agent_G.py, unchanged) on all 48 objects, privileged centre vs the
centre located from two wrist-camera images (stereo_loc.py, views H), as task X4 on the 16.

The 32 new objects (docs/dataset_48_readiness.json, kind "new") become rigid objects of the grasp line:
  mesh   their prepared visual model (risk_mvp/assets/expansion_48/visual_v1/NN/visual.glb, z up, bottom at z = 0)
         written as <assets>/new_NN/google_16k/textured.obj (the path objects.load reads); physics uses its convex
         hull (GraspScene: convexify), as for the old objects.
  mass   mass_g.value of docs/dataset_48_nominal_parameter_review_v8.json (5090). The old 16 keep their catalogue
         mass, so they run exactly as in X4 (the review's value is listed next to it in prepare.json).
  other  friction and mass factor random per layout as every object (harness.layouts); category only names a damage
         range, unused here (no damage judged).
  soft   the deformable new objects are rigid here, like the breads (bread_*_rigid).
Splits: docs/dataset_48_split.json (8 train + 4 test per group), installed as harness.SPLITS['train'] / ['holdout']
for this process only (harness.py is not edited); the old breads are their _rigid stand-ins. The stereo carve box is
widened to +-13 cm, 22 cm high (the new objects are up to 23 cm long and 20 cm tall).

  python risk_mvp/frontend/x5.py prepare --out $X/prepare            # convert + check the 32 new objects
  python risk_mvp/frontend/x5.py stereo -- locate --views H --split train --seed 7 --layouts 24 --out $X/est_train
  python risk_mvp/frontend/x5.py eval -- run --policy $POL --split train --seed 7 --out $X/privileged_train
  python risk_mvp/frontend/x5.py stereo -- grasp --estimates $X/est_train -- run --policy $POL ...
  python risk_mvp/frontend/x5.py report --dir $X
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

READINESS = ROOT/'docs/dataset_48_readiness.json'
SPLIT48 = ROOT/'docs/dataset_48_split.json'
REVIEW = ROOT/'docs/dataset_48_nominal_parameter_review_v8.json'
GROUP_CATEGORY = {'局部易损': 'soft_fruit', '薄壁与脆弱结构': 'paper_cup', '坚固物体': 'sturdy', '柔软可压缩': 'bread'}
OLD_DEFORMABLE = ('bread_cinnamon_roll', 'bread_braid', 'bread_kaiser', 'bread_sesame_ring')
CARVE_XY_M, CARVE_TOP_M = .13, .22
SIZE_TOL_MM = 3.
SETTLE_STEPS = 100                  # GraspScene.step control ticks with the hand at home (stereo_loc settles 60)
UNSTABLE_TILT_DEG, UNSTABLE_DRIFT_MM = 10., 10.


# ---------------------------------------------------------------- objects and splits
def readiness(path: Path = READINESS) -> dict:
    return {o['id']: o for o in json.loads(Path(path).read_text())['objects']}


def sim_id(oid: str) -> str:
    """Grasp-line id of a dataset id: the old deformable breads are their rigid stand-ins."""
    return oid+'_rigid' if oid in OLD_DEFORMABLE else oid


def splits48(path: Path = SPLIT48) -> dict:
    """{'train': [sim ids], 'holdout': [sim ids]} in group order."""
    groups = json.loads(Path(path).read_text())['groups']
    return dict(train=[sim_id(e['id']) for g in groups.values() for e in g['train']],
                holdout=[sim_id(e['id']) for g in groups.values() for e in g['test']])


def review_masses(path: Path = REVIEW) -> dict:
    """{id: mass in g} from the parameter review: a list of objects (or {'objects': [...]}, or {id: entry}), each with
    mass_g as {'value': g} or a number."""
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict) and 'objects' in d:
        d = d['objects']
    items = d.items() if isinstance(d, dict) else ((e.get('id'), e) for e in d)
    out = {}
    for oid, e in items:
        if not isinstance(e, dict) or oid is None:
            continue
        m = e.get('mass_g')
        v = m.get('value') if isinstance(m, dict) else m
        if v is not None:
            out[oid] = float(v)
    return out


def new_ids(ready: dict) -> list:
    return [o for o, e in ready.items() if e['kind'] == 'new']


def register(masses: dict, ready: dict = None):
    """Add the 32 new objects to objects.CATALOG (this process only). Raises if a mass is missing."""
    from risk_mvp import objects as O
    import risk_mvp.grasp  # noqa: F401  (the _rigid breads)
    ready = ready or readiness()
    missing = [o for o in new_ids(ready) if o not in masses]
    if missing:
        raise SystemExit(f'no mass_g.value in the review for {missing}')
    O.CATEGORIES.setdefault('bread', (3., 15.))
    for oid in new_ids(ready):
        e = ready[oid]
        O.CATALOG[oid] = dict(category=GROUP_CATEGORY[e['group']], mass_kg=masses[oid]/1000., cue='crease',
                              group=e['group'], conditions=('plain',), mass_mode='catalog')


def install(review: Path = REVIEW):
    """Register the new objects, put the 48-object split in harness.SPLITS and widen the stereo carve box."""
    from risk_mvp.frontend import harness as H, stereo_loc as S
    register(review_masses(review))
    sp = splits48()
    H.SPLITS['train'], H.SPLITS['holdout'] = tuple(sp['train']), tuple(sp['holdout'])
    S.OBJECTS = H.SPLITS['train']+H.SPLITS['holdout']+H.SPLITS['extra']
    S.CARVE_XY_M, S.CARVE_TOP_M = CARVE_XY_M, CARVE_TOP_M
    return sp


# ---------------------------------------------------------------- assets
def convert(oid: str, glb: Path, assets: Path = None) -> Path:
    """<assets>/<oid>/google_16k/textured.obj (+ mtl, texture) from the GLB, in the file's own frame (z up)."""
    import trimesh
    from risk_mvp import objects as O
    out = Path(assets or O.ASSETS)/oid/'google_16k'
    out.mkdir(parents=True, exist_ok=True)
    m = trimesh.load(str(glb), force='mesh')
    text, files = trimesh.exchange.obj.export_obj(m, include_texture=True, mtl_name='textured.mtl', return_texture=True)
    (out/'textured.obj').write_text(text)
    for name, data in files.items():
        if name.endswith('.mtl'):                      # full-strength texture (trimesh writes Kd 0.4), as objects.py
            data = b'\n'.join(l for l in data.split(b'\n') if not l.startswith((b'Ka', b'Kd', b'Ks')))
            data = data.replace(b'newmtl material_0', b'newmtl material_0\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0')
        (out/name).write_bytes(data)
    return out/'textured.obj'


def size_error_mm(extent_m, dims_mm) -> float:
    return float(np.max(np.abs(np.sort(np.asarray(extent_m, float)*1000)-np.sort(np.asarray(dims_mm, float)))))


def cmd_prepare(a):
    """Convert the 32 GLBs, check size against the readiness list, settle each on the table in the grasp scene
    (drift, tilt). Unstable objects are listed, not fixed."""
    from risk_mvp import objects as O
    ready = readiness()
    masses = review_masses(a.review)
    register(masses, ready)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for oid in a.objects or new_ids(ready):
        e = ready[oid]
        path = convert(oid, ROOT/e['geometry_path'])
        info = O.load(oid)
        rows[oid] = dict(name=e['name'], group=e['group'], mass_g=masses[oid], obj=str(path),
                         extent_mm=np.round(np.asarray(info['extent_m'])*1000, 1).tolist(),
                         size_err_mm=round(size_error_mm(info['extent_m'], e['dimensions_mm']), 2))
    if not a.no_settle:
        from risk_mvp.scene import GraspScene
        for oid in rows:
            sc = GraspScene(oid, 1, backend=a.backend)
            sc.reset()
            sc.step(sc.target, SETTLE_STEPS)
            p, R = sc.object_pose()
            rows[oid].update(drift_mm=round(float(np.linalg.norm(p[0, :2]-sc.center0[:2])*1000), 2),
                             dz_mm=round(float((p[0, 2]-sc.center0[2])*1000), 2),
                             tilt_deg=round(float(np.degrees(np.arccos(np.clip(R[0, 2, 2], -1, 1)))), 2))
            try:
                sc.scene.destroy()
            except Exception:                           # noqa: BLE001
                pass
    for oid, r in rows.items():
        r['size_ok'] = r['size_err_mm'] <= SIZE_TOL_MM
        r['stable'] = None if 'tilt_deg' not in r else bool(r['tilt_deg'] <= UNSTABLE_TILT_DEG
                                                            and r['drift_mm'] <= UNSTABLE_DRIFT_MM)
    old = {o: dict(catalog_g=round(O.CATALOG[o]['mass_kg']*1000, 1), review_g=masses.get(o.removesuffix('_rigid')))
           for sp in splits48().values() for o in sp if o in O.CATALOG and not o.startswith('new_')}
    (a.out/'prepare.json').write_text(json.dumps(dict(new=rows, old_masses=old), indent=1, ensure_ascii=False)+'\n')
    lines = [f'{"id":7s} {"name":8s} {"mass g":>7s} {"extent mm":>22s} {"size err":>8s} {"drift":>6s} {"tilt":>6s}']
    for oid, r in rows.items():
        lines.append(f"{oid:7s} {r['name']:8s} {r['mass_g']:7.0f} {'x'.join(f'{x:.0f}' for x in r['extent_mm']):>22s} "
                     f"{r['size_err_mm']:8.1f} {r.get('drift_mm', float('nan')):6.1f} {r.get('tilt_deg', float('nan')):6.1f}"
                     + ('' if r['size_ok'] else '  SIZE') + ('  UNSTABLE' if r['stable'] is False else ''))
    bad_size = [o for o, r in rows.items() if not r['size_ok']]
    unstable = [o for o, r in rows.items() if r['stable'] is False]
    lines.append(f'size check failed: {bad_size or "none"}; unstable on the table: {unstable or "none"}')
    (a.out/'prepare.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


# ---------------------------------------------------------------- runs
def cmd_eval(a):
    install(a.review)
    from risk_mvp.frontend import eval_stages
    sys.argv = ['eval_stages.py']+a.rest
    eval_stages.main()


def cmd_stereo(a):
    install(a.review)
    from risk_mvp.frontend import stereo_loc
    stereo_loc.main(a.rest)


def held_rate(records) -> tuple:
    n = len(records)
    return (sum(r['held'] for r in records)/n if n else float('nan')), n


def report(d: Path) -> dict:
    """Held rate by split x (old 16 / new 32 / all) x (privileged / located), per object, and the located error."""
    out = dict(table=[], objects={})
    for sp, tag in (('train', 'train'), ('holdout', 'test')):
        runs = {}
        for pol in ('privileged', 'located'):
            f = d/f'{pol}_{sp}'/'results.json'
            if f.exists():
                runs[pol] = json.loads(f.read_text())['records']
        if not runs:
            continue
        est = {}
        ef = d/f'est_{sp}'/'estimates.json'
        if ef.exists():
            for oid, e in json.loads(ef.read_text()).items():
                errs = [r['err_mm'] for r in e['layouts'].values() if r['err_mm'] is not None]
                est[oid] = (float(np.mean(errs)) if errs else None, len(e['layouts'])-len(errs))
        for part, keep in (('old 16', lambda o: not o.startswith('new_')), ('new 32', lambda o: o.startswith('new_')),
                           ('all 48', lambda o: True)):
            row = dict(split=tag, objects=part)
            for pol, recs in runs.items():
                rate, n = held_rate([r for r in recs if keep(r['object'])])
                row[pol], row['n'] = rate, n
            out['table'].append(row)
        for pol, recs in runs.items():
            for r in recs:
                o = out['objects'].setdefault(r['object'], dict(split=tag, outcomes={}))
                o.setdefault(pol, [])
                o[pol].append(r['held'])
                if pol == 'located':
                    o['outcomes'][r['final']] = o['outcomes'].get(r['final'], 0)+1
        for oid, o in out['objects'].items():
            if oid in est:
                o['loc_err_mm'], o['not_located'] = est[oid]
    for o in out['objects'].values():
        for pol in ('privileged', 'located'):
            if pol in o:
                o[pol] = float(np.mean(o[pol]))
    return out


def cmd_report(a):
    ready = readiness()
    names = {sim_id(o): e['name'] for o, e in ready.items()}
    r = report(a.dir)
    pct = lambda x: '-' if x is None or x != x else f'{x:.0%}'
    md = ['| split | objects | layouts | privileged | located |', '|---|---|---|---|---|']
    md += [f"| {t['split']} | {t['objects']} | {t['n']} | {pct(t.get('privileged'))} | {pct(t.get('located'))} |"
           for t in r['table']]
    md += ['', '| split | id | object | privileged | located | located error mm | located outcomes |',
           '|---|---|---|---|---|---|---|']
    for oid, o in r['objects'].items():
        err = o.get('loc_err_mm')
        md.append(f"| {o['split']} | {oid} | {names.get(oid, oid)} | {pct(o.get('privileged'))} | {pct(o.get('located'))} | "
                  f"{'-' if err is None else f'{err:.1f}'} | "
                  f"{', '.join(f'{k} {v}' for k, v in sorted(o['outcomes'].items(), key=lambda kv: -kv[1]))} |")
    (a.dir/'report.json').write_text(json.dumps(r, indent=1)+'\n')
    (a.dir/'report.md').write_text('\n'.join(md)+'\n')
    print('\n'.join(md))


def table(runs) -> dict:
    """Held rate per run (label, results dir) and split, for the old 16 / new 32 / all, and per object."""
    out = dict(table=[], objects={})
    for label, d in runs:
        res = json.loads((Path(d)/'results.json').read_text())
        recs, sp = res['records'], res['split']
        for part, keep in (('old 16', lambda o: not o.startswith('new_')), ('new 32', lambda o: o.startswith('new_')),
                           ('all 48', lambda o: True)):
            rate, n = held_rate([r for r in recs if keep(r['object'])])
            out['table'].append(dict(policy=label, split=sp, seed=res['seed'], hold_k=res.get('hold_k'), objects=part,
                                     n=n, held=rate))
        for o in res['objects']:
            mine = [r for r in recs if r['object'] == o]
            row = out['objects'].setdefault(o, dict(split=sp))
            row[label] = held_rate(mine)[0]
            row[label+'_outcomes'] = dict(sorted(((k, sum(r['final'] == k for r in mine)) for k in
                                                 {r['final'] for r in mine}), key=lambda kv: -kv[1]))
    return out


def cmd_table(a):
    runs = [tuple(x.split('=', 1)) for x in a.runs]
    labels = list(dict.fromkeys(l for l, _ in runs))
    names = {sim_id(o): e['name'] for o, e in readiness().items()}
    t = table(runs)
    pct = lambda x: '-' if x is None or x != x else f'{x:.0%}'
    md = ['| split | objects | '+' | '.join(labels)+' |', '|'+'---|'*(2+len(labels))]
    for sp in dict.fromkeys(r['split'] for r in t['table']):
        for part in ('old 16', 'new 32', 'all 48'):
            cells = {r['policy']: r for r in t['table'] if r['split'] == sp and r['objects'] == part}
            md.append(f'| {sp} | {part} | '+' | '.join(f"{pct(cells[l]['held'])} ({cells[l]['n']})" if l in cells
                                                        else '-' for l in labels)+' |')
    md += ['', '| split | id | object | '+' | '.join(labels)+f' | {labels[-1]} outcomes |', '|'+'---|'*(4+len(labels))]
    for o, r in t['objects'].items():
        oc = r.get(labels[-1]+'_outcomes', {})
        md.append(f"| {r['split']} | {o} | {names.get(o, o)} | "+' | '.join(pct(r.get(l)) for l in labels)
                  + f" | {', '.join(f'{k} {v}' for k, v in oc.items())} |")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'table.json').write_text(json.dumps(t, indent=1)+'\n')
    (a.out/'table.md').write_text('\n'.join(md)+'\n')
    print('\n'.join(md))


def cmd_aperture(a):
    """Task grasp-Z: how far apart the fingertips are in the open hand for each finger set and aperture (thumb-index,
    thumb-middle, index-middle distances between the fingertip links, mm), the arm at home, nothing touched."""
    from risk_mvp.grasp import library as L
    from risk_mvp.scene import GraspScene, cpu
    import risk_mvp.grasp  # noqa: F401
    sc = GraspScene('056_tennis_ball', 1, backend=a.backend)
    rows = []
    for fs in L.FINGER_SETS:
        for ap in a.apertures:
            sc.reset()
            q = sc.home.copy()
            q[6:] = L.open_posture(fs, ap)
            sc.robot.set_dofs_position(q[None], sc.idx, zero_velocity=True)
            sc.step(q[None], 30)
            tip = {f: cpu(sc.finger_link[f].get_pos()).reshape(3) for f in ('thumb', 'index', 'middle')}
            d = lambda x, y: round(float(np.linalg.norm(tip[x]-tip[y])*1000), 1)
            rows.append(dict(finger_set=fs, aperture=ap, thumb_index_mm=d('thumb', 'index'),
                             thumb_middle_mm=d('thumb', 'middle'), index_middle_mm=d('index', 'middle'),
                             q_hand=np.round(sc.q()[0, 6:], 3).tolist()))
            print(f"{fs:6s} aperture {ap:.2f}: thumb-index {rows[-1]['thumb_index_mm']:6.1f} mm  thumb-middle "
                  f"{rows[-1]['thumb_middle_mm']:6.1f} mm", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'aperture.json').write_text(json.dumps(rows, indent=1)+'\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--review', type=Path, default=REVIEW)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--objects', nargs='*')
    p.add_argument('--no-settle', action='store_true')
    p.add_argument('--backend', default='gpu')
    for name in ('eval', 'stereo'):
        s = sub.add_parser(name)
        s.add_argument('rest', nargs=argparse.REMAINDER)
    r = sub.add_parser('report')
    r.add_argument('--dir', type=Path, required=True)
    ap_ = sub.add_parser('aperture', help='task grasp-Z: fingertip distances of the open hand per aperture')
    ap_.add_argument('--out', type=Path, required=True)
    ap_.add_argument('--apertures', type=float, nargs='+', default=[0., .25, .5, .75, 1.])
    ap_.add_argument('--backend', default='gpu')
    t = sub.add_parser('table', help='held rate of several runs (label=results_dir), old 16 / new 32 / all, per object')
    t.add_argument('runs', nargs='+')
    t.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd in ('eval', 'stereo') and a.rest[:1] == ['--']:
        a.rest = a.rest[1:]
    dict(prepare=cmd_prepare, eval=cmd_eval, stereo=cmd_stereo, report=cmd_report, table=cmd_table, aperture=cmd_aperture)[a.cmd](a)


if __name__ == '__main__':
    main()
