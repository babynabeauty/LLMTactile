"""Task W1 (5090): PoseCoder (module A, policies/agent_G.py) on SoftVTBench's soft pastries, judged as SoftVTBench does.

The soft-object grasp test risk_mvp/soft_grasp.py (FEM pastry, SoftVTBench material, force-controlled close -> lift
5 cm -> hold) is used unchanged except for the hand pose: instead of its fixed tripod template pose, PoseCoder plans
the grasp from the pastry's noisy surface points (api.observe, as in the rigid runs), and that finger set's template
(open / closed hand, grip gain) and wrist pose are used. Patched here at run time, soft_grasp.py is not edited.
The hand is placed at the wrist target with the hand open (no approach motion, as soft_grasp does).

Per pastry one batch, one env per grip force (index / middle N, thumb = index + middle): the same pose each time.
Damage is SoftVTBench's: d = 100 RMS(rigid-aligned node displacement) / rest bbox diagonal (%), against the shape
settled on the table; R_max = max d over the grasp / tau (tau: SoftVTBench paper, Table 9); broken if d_max > tau.
Success = all three fingers touching at the end of the hold, lifted > 70 % of 5 cm, no touch before the close, and
d_max <= tau.

  python risk_mvp/frontend/soft_e2e.py run --out outputs/risk_mvp/soft_W1            # 6 pastries, then the table
  python risk_mvp/frontend/soft_e2e.py table --out outputs/risk_mvp/soft_W1          # table only
Writes <out>/pastryXXX/{summary.json, posecoder_plan.json, frames_*.png, *.log} and <out>/W1.txt, <out>/W1.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PASTRIES = ('001', '002', '003', '005', '010', '011')      # the SoftVTBench pastries with a published tau
FORCES = (1., 2., 3., 4.)                                    # index / middle N; 1 = the rigid runs' fixed force
POLICY = ROOT/'risk_mvp/frontend/policies/agent_G.py'
FINGERS = ('thumb', 'index', 'middle')


def posecoder_plan(mesh, seed: int = 0, policy_path=POLICY) -> dict:
    """PoseCoder's plan for a mesh centred at its bbox centre (world orientation). offset is relative to the TRUE
    centre (the measured centre's noise is folded in), so wrist target = object centre + offset."""
    from risk_mvp.frontend import api, harness as H
    hull = np.asarray(mesh.convex_hull.vertices, float)
    obs = api.observe(np.zeros(3), hull, np.random.default_rng(seed), attempt=0)
    p, err = api.validate(H.load_policy(policy_path).plan(obs))
    if p is None:
        raise ValueError(f'PoseCoder plan rejected: {err}')
    return dict(finger_set=p['finger_set'], offset=(obs['center']+p['offset']).tolist(), quat=p['quat'].tolist(),
                height_mm=round(1000*obs['height'], 1), extent_mm=(1000*mesh.extents).round(1).tolist())


def install_posecoder(seed: int = 0):
    """soft_grasp.SoftScene with PoseCoder's finger-set template and wrist pose."""
    from risk_mvp import soft_grasp as SG
    from risk_mvp.grasp import library as L
    base = SG.SoftScene

    class PoseCoderScene(base):
        def __init__(self, a, E, offsets):
            m, _ = SG.object_mesh(a)
            plan = posecoder_plan(m, seed)
            fs = plan['finger_set']
            if tuple(L.FINGER_SETS[fs]['fingers']) != FINGERS:
                raise ValueError(f'PoseCoder chose {fs}: soft_grasp needs thumb, index and middle')
            SG.TEMPLATE = L.TEMPLATE_DIR/L.FINGER_SETS[fs]['template']
            super().__init__(a, E, offsets)
            self.align = self.center0+np.asarray(plan['offset'])+np.asarray(offsets)
            self.quat = np.tile(np.asarray(plan['quat'], float), (self.N, 1))
            (Path(a.out)/'posecoder_plan.json').write_text(json.dumps(dict(plan, template=SG.TEMPLATE.name), indent=1)+'\n')
            print('PoseCoder plan', json.dumps(plan), flush=True)

    SG.SoftScene = PoseCoderScene
    return SG


def cmd_one(rest):
    """soft_grasp.main with PoseCoder's pose; rest = soft_grasp's arguments."""
    SG = install_posecoder()
    sys.argv = ['soft_grasp.py', *rest]
    SG.main()


def cmd_run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    for P in a.pastries:
        d = a.out/f'pastry{P}'
        if (d/'summary.json').exists():
            print(f'=== pastry{P}: done, skipped', flush=True)
            continue
        print(f'=== pastry{P}', flush=True)
        d.mkdir(parents=True, exist_ok=True)
        args = ['--shape', f'softvt:soft_pastry{P}', '--softvt', f'pastry{P}', '--grid', '0',
                '--force-sweep', *[str(f) for f in a.forces], '--out', str(d)]
        with open(a.out/f'pastry{P}.log', 'w') as log:
            r = subprocess.run([sys.executable, __file__, 'one', *args], stdout=log, stderr=subprocess.STDOUT)
        if r.returncode:
            print(f'    failed ({r.returncode}), see {a.out}/pastry{P}.log', flush=True)
    cmd_table(a)


def cmd_table(a):
    rows, lines = [], []
    lines.append(f"{'pastry':10s} {'fs':6s} {'force':>5s}  {'touch':>5s} {'lift mm':>7s} {'d_max %':>7s} {'tau %':>5s} "
                 f"{'R_max':>5s}  outcome")
    for P in a.pastries:
        d = a.out/f'pastry{P}'
        if not (d/'summary.json').exists():
            lines.append(f'pastry{P:4s} no result')
            continue
        S = json.loads((d/'summary.json').read_text())
        plan = json.loads((d/'posecoder_plan.json').read_text()) if (d/'posecoder_plan.json').exists() else {}
        tau = S['config'].get('tau_pct')
        for r in S['runs']:
            if 'error' in r:
                lines.append(f'pastry{P:4s} ERROR {r["error"][:100]}')
                continue
            for e in r['envs']:
                touch = all(x > .5 for x in e['hold_touch_frac'])
                held = e['success']
                broke = e['d_peak_pct'] > tau
                outcome = 'pre-touch' if e['pre_touch'] else 'broke' if broke else 'ok' if held else 'dropped'
                rows.append(dict(pastry=P, finger_set=plan.get('finger_set'), force_N=e['force_N'], held=held,
                                 touch=touch, lifted_mm=round(e['lifted_mm'], 1), d_max_pct=round(e['d_peak_pct'], 3),
                                 tau_pct=tau, R_max=round(e['R_max'], 3), broke=broke, outcome=outcome,
                                 hold_fn_N=e['hold_fn_N'], mass_g=r['mass_g']))
                lines.append(f"pastry{P:4s} {str(plan.get('finger_set')):6s} {e['force_N']:5.1f}  {int(touch):5d} "
                             f"{e['lifted_mm']:7.1f} {e['d_peak_pct']:7.3f} {tau:5.1f} {e['R_max']:5.3f}  {outcome}")
    n = len(rows)
    if n:
        ok = sum(r['outcome'] == 'ok' for r in rows)
        lines.append(f'\n{n} grasps: ok {ok}, broke {sum(r["broke"] for r in rows)}, '
                     f'dropped {sum(r["outcome"] == "dropped" for r in rows)}, pre-touch {sum(r["outcome"] == "pre-touch" for r in rows)}')
    txt = '\n'.join(lines)
    print(txt)
    (a.out/'W1.txt').write_text(txt+'\n')
    (a.out/'W1.json').write_text(json.dumps(rows, indent=1)+'\n')


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'one':
        return cmd_one(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'table'):
        s = sub.add_parser(name)
        s.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/soft_W1')
        s.add_argument('--pastries', nargs='*', default=list(PASTRIES))
        s.add_argument('--forces', type=float, nargs='*', default=list(FORCES))
    a = ap.parse_args()
    dict(run=cmd_run, table=cmd_table)[a.cmd](a)


if __name__ == '__main__':
    main()
