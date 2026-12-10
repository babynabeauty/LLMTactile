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

Task W2: the force modules on the pastries, same pose and judge. Per pastry, 4 instances (palm jitter +-3 mm; the
material is one per FEM batch, so instances differ only in where the hand lands) x the methods (default: fixed,
handprior_update, forcebelief_update; the no-update variants via --methods), grasped 6 times in a row, one batch per
round:
  fixed                index / middle 1 N, thumb 2 N (the rigid runs' fixed force)
  handprior(_update)   the handwritten log-normal belief of the thumb threshold (soft_data.soft_object: Astra's
                       answer if outputs/risk_mvp/vlm_soft/labels.json has the pastry, else the population prior)
  forcebelief(_update) CensorBayes (task Q model) on the card multi_data builds for a deformable sample; touch =
                       a probe grasp at 1 N before the first round (soft_data.grasp_features)
  thumb target = the force the belief breaks with probability 5 % (clipped to 0.4-8 N); index = middle = thumb / 2.
  _update: every earlier grasp of the env is an exactly censored row, damage judged by d > tau (none: no update).
Dent depth is recorded, not judged.
  python risk_mvp/frontend/soft_e2e.py w2 --out outputs/risk_mvp/soft_W2       (resumes; then W2.txt / W2.json)
Two processes may share --out with different --pastries (per-pastry state); w2-table then writes the joint table.

Task W3: --flow rigid on run / w2: the grasp follows two steps of the rigid episode PoseCoder was written against
(descend from 12 cm above; the wrap's ring and little finger close only after thumb, index and middle touch).
  python risk_mvp/frontend/soft_e2e.py run --flow rigid --out outputs/risk_mvp/soft_W3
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


def wrist_targets(center0, plan_offset, offsets, base_offset):
    """(N, 3) wrist targets: object centre + PoseCoder's offset + each env's jitter. soft_grasp hands every env
    its --offset (default: the tennis ball's template offset) plus the jitter; that default belongs to its own
    template pose, so it is taken off here (W1 left it on: the hand sat 15 / 5 / 7.5 mm off PoseCoder's pose)."""
    jitter = np.asarray(offsets, float)-np.asarray(base_offset, float)
    return np.asarray(center0, float)+np.asarray(plan_offset, float)+jitter


FLOWS = ('soft', 'rigid')    # soft: soft_grasp's own flow (W1, W2); rigid: two steps of the rigid episode (W3)
APPROACH_M, DESCEND_TICKS = .12, 60


def smoothstep(i: int, n: int) -> float:
    x = i/n
    return x*x*(3-2*x)


def aux_step(cur, goal, go, speed_rad_s=None):
    """grasp/episode.py's ring and little finger: they stay where they are until `go` (every force-controlled finger
    touches), then move toward the closed posture at AUX_SPEED_RAD_S."""
    from risk_mvp.grasp.episode import AUX_SPEED_RAD_S
    step_ = (AUX_SPEED_RAD_S if speed_rad_s is None else speed_rad_s)/60
    moved = cur+np.clip(goal-cur, -step_, step_)
    return np.where(np.asarray(go, bool)[:, None], moved, cur)


def install_posecoder(seed: int = 0, flow: str = 'soft'):
    """soft_grasp.SoftScene with PoseCoder's finger-set template and wrist pose. flow 'rigid' (task W3) adds the two
    steps of the rigid episode PoseCoder was written against (risk_mvp/grasp/episode.py): the open hand starts
    APPROACH_M above the wrist target and descends to it over DESCEND_TICKS (soft_grasp places it there directly), and
    the wrap's ring and little finger wait open until thumb, index and middle all touch the object, then close at
    AUX_SPEED_RAD_S (soft_grasp closes them at the start of the close)."""
    from risk_mvp import soft_grasp as SG
    from risk_mvp.grasp import library as L
    from risk_mvp.grasp.episode import split_others
    assert flow in FLOWS, flow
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
            self.align = wrist_targets(self.center0, plan['offset'], offsets, a.offset)
            self.quat = np.tile(np.asarray(plan['quat'], float), (self.N, 1))
            (Path(a.out)/'posecoder_plan.json').write_text(json.dumps(dict(plan, template=SG.TEMPLATE.name, flow=flow),
                                                                  indent=1)+'\n')
            print('PoseCoder plan', json.dumps(plan), 'flow', flow, flush=True)
            flex = [c for f in FINGERS for c in self.cols[f]]
            others = [k for k in range(6, 18) if k not in flex]
            self.aux = split_others(self.names, others, self.open_h, self.closed_h)[0] if flow == 'rigid' else []
            self.aux_goal = self.closed_h[[k-6 for k in self.aux]]
            self.closing = False
            self.go = np.zeros(self.N, bool)

        def place(self):
            super().place()                                   # arm at the wrist target, hand open
            if flow != 'rigid':
                return
            q_al = self.target[:, :6].copy()
            q_pre = self.ik(self.align+np.array([0, 0, APPROACH_M]))
            q = self.target.copy()
            q[:, :6] = q_pre
            self.robot.set_dofs_position(self.io(q), self.idx, zero_velocity=True)
            self.target = q.copy()
            for i in range(1, DESCEND_TICKS+1):               # descend, as grasp/episode.py
                t = self.target.copy()
                t[:, :6] = q_pre+smoothstep(i, DESCEND_TICKS)*(q_al-q_pre)
                self.step(t)

        def step(self, target):
            if self.aux:
                target = np.array(target, float)
                if not self.closing and not np.allclose(target[:, self.aux], self.open_h[[k-6 for k in self.aux]]):
                    self.closing = True                       # soft_grasp just set the closed posture: the close began
                if self.closing:
                    self.go |= (self.pair_n > 0).all(1) if hasattr(self, 'pair_n') else False
                    cur = getattr(self, 'aux_cur', None)
                    cur = np.tile(self.open_h[[k-6 for k in self.aux]], (self.N, 1)) if cur is None else cur
                    self.aux_cur = aux_step(cur, self.aux_goal, self.go)
                    target[:, self.aux] = self.aux_cur
            return super().step(target)

    SG.SoftScene = PoseCoderScene
    return SG


def cmd_one(rest):
    """soft_grasp.main with PoseCoder's pose; rest = [--flow F] + soft_grasp's arguments."""
    flow = 'soft'
    if rest[:1] == ['--flow']:
        flow, rest = rest[1], rest[2:]
    SG = install_posecoder(flow=flow)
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
            r = subprocess.run([sys.executable, __file__, 'one', '--flow', a.flow, *args], stdout=log,
                               stderr=subprocess.STDOUT)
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
                                 hold_fn_N=e['hold_fn_N'], mass_g=r['mass_g'], dent_mm=round(max(e['hold_dent_mm']), 3)))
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


# ---------------------------------------------------------------- task W2: HandPrior / ForceBelief on the pastries
METHODS = ('fixed', 'handprior', 'handprior_update', 'forcebelief', 'forcebelief_update')
W2_METHODS = ('fixed', 'handprior_update', 'forcebelief_update')     # the run: with the update only
N_INST, N_GRASPS, JITTER_MM = 4, 6, 3.
RISK = .05                      # thumb target = the force the belief breaks with probability RISK
FIXED_N = 1.                    # index / middle with no force module (thumb 2 N): the rigid runs' fixed force
PROBE_N = 1.                    # the touch probe before the first grasp (index / middle)
THUMB_MIN_N, THUMB_MAX_N = .4, 8.
CB_MODEL = ROOT/'outputs/risk_mvp/frontend_Q/censorbayes.pt'


def tau_of(P: str) -> float:
    m = json.loads((ROOT/'configs/v1/softvtbench_materials.json').read_text())['materials']
    return float(m[f'pastry{P}']['tau_pct'])


def instance_offsets(P: str, n: int = N_INST, jitter_mm: float = JITTER_MM):
    """Per instance: soft_grasp's base offset (taken off again in wrist_targets) + a palm jitter of +-jitter_mm."""
    from risk_mvp.soft_grasp import TENNIS_OFFSET
    rng = np.random.default_rng(1000+int(P))
    return [(np.asarray(TENNIS_OFFSET)+rng.uniform(-1, 1, 3)*jitter_mm/1000).tolist() for _ in range(n)]


def thumb_quantile(H, risk: float = RISK) -> float:
    """The force on the grid where the cumulative hazard reaches -log(1 - risk) (linear between grid points)."""
    from risk_mvp.allocator import GRID_N
    H = np.maximum.accumulate(np.asarray(H, float))
    t = -np.log(1-risk)
    j = int(np.searchsorted(H, t))
    if j >= len(H):
        return float(GRID_N[-1])
    if j == 0 or H[j] == H[j-1]:
        return float(GRID_N[j])
    return float(GRID_N[j-1]+(t-H[j-1])/(H[j]-H[j-1])*(GRID_N[j]-GRID_N[j-1]))


def _soft_obj(P: str):
    """soft_data's object for a pastry (Astra's answer when vlm_soft/labels.json has it, else the population prior)."""
    from risk_mvp import multi_data as MD, soft_data as SD
    cfg = MD.multi_config()
    obj, vlm_part = SD.soft_object(dict(instance=0, object=f'pastry{P}', E=float('nan'), F_thr=float('nan')), cfg)
    obj['group'] = 'deformable'
    return obj, vlm_part, cfg


def handprior_hazard(P: str, rows) -> np.ndarray:
    """HandPrior: the handwritten log-normal prior of the pastry's thumb threshold, exactly updated with rows."""
    from risk_mvp import bayes_prior as BP
    obj, _, _ = _soft_obj(P)
    return BP.hazard(obj['vlm'], obj['vlm_object'], 1, list(rows), **obj['bayes_kw'])[0]


def load_forcebelief(path=CB_MODEL):
    import torch
    from risk_mvp.frontend import e2e
    ck = torch.load(path, map_location='cpu', weights_only=False)
    ens = ck['ensemble']
    if ens.gpri.get(e2e.HW_BASE):
        e2e.install_hw_base()
    ens.device = 'cpu'
    ens.nets = [n.to('cpu').eval() for n in ens.nets]
    ens.F, ens.loo = ens.F.to('cpu'), ens.loo.to('cpu')
    return ens


def forcebelief_sample(P: str, tact, rows) -> dict:
    """The card as multi_data builds a deformable training sample (soft_data.build, geometry dropped as in train-cb):
    [Astra part, geometry 0, touch (probe), prior features with the group one-hot, archive summary]."""
    from risk_mvp import collect_data as CD, multi_data as MD
    from risk_mvp.frontend.e2e import CB_SIGMA
    from risk_mvp.risk_model import GEOM_DIM
    obj, vlm_part, cfg = _soft_obj(P)
    onehot = np.eye(len(MD.GROUPS))[MD.GROUPS.index('deformable')]
    extra = CD._prefix(CD.prior_features(obj, 1, CB_SIGMA) if cfg.extra_dim else np.zeros((1, 0)), onehot)
    base = np.concatenate([vlm_part, np.zeros((1, GEOM_DIM)), np.asarray(tact, float).reshape(1, -1), extra], 1)
    base = base.astype(np.float32)
    return dict(obj=obj, cards=CD.with_summary(base, list(rows), cfg), rows=[], arc_rows=list(rows))


def forcebelief_hazard(ens, P: str, tact, rows) -> np.ndarray:
    import torch
    from risk_mvp.frontend.e2e import convex_hazard
    with torch.device('cpu'):
        H = ens.hazard([forcebelief_sample(P, tact, rows)], 1).cpu().numpy()
    return convex_hazard(H)[0, 0]


def _sustained(f, hold=3):
    f = np.asarray(f, float)
    return np.array([f[max(0, t-hold+1):t+1].min() for t in range(len(f))]) if len(f) else np.zeros(1)


def grasp_row(fn_thumb, d_pct, tau: float):
    """The censored row of one grasp, damage judged as SoftVTBench does (d > tau): survived -> threshold >= the
    thumb's max sustained force; broke -> in (sustained max before d first passed tau, sustained force then].
    None if the thumb never touched."""
    from risk_mvp.risk_model import HIST_LEN
    s = _sustained(fn_thumb)
    fmax = float(s.max())
    if fmax <= .05:
        return None
    hit = np.flatnonzero(np.asarray(d_pct, float) > tau)
    if len(hit):
        t = int(hit[0])
        lo = float(s[:t].max()) if t else 0.
        up = max(float(s[t]), lo*1.001, 1e-3)
        row = dict(region=0, broke=True, lower=max(lo, 1e-3), upper=up)
    else:
        row = dict(region=0, broke=False, lower=max(fmax, 1e-3), upper=float('inf'))
    return dict(row, max_force=fmax, hist=np.zeros(HIST_LEN).tolist())


def _rows_np(rows):
    return [dict(r, hist=np.asarray(r['hist'], float)) for r in rows]


def decide(method, P, tact, rows, ens):
    """Thumb target (N) of one env for its next grasp."""
    if method == 'fixed':
        return 2*FIXED_N
    rows = _rows_np(rows) if method.endswith('_update') else []
    H = handprior_hazard(P, rows) if method.startswith('handprior') else forcebelief_hazard(ens, P, tact, rows)
    return float(np.clip(thumb_quantile(H), THUMB_MIN_N, THUMB_MAX_N))


def run_batch(d: Path, P: str, index_N, offsets, render: bool, log: Path, flow: str = 'soft'):
    """One soft_grasp batch (one env per entry) at PoseCoder's pose; returns (summary run, npz)."""
    d.mkdir(parents=True, exist_ok=True)
    spec = dict(offsets=[list(map(float, o)) for o in offsets], flow=flow,
                args=['--shape', f'softvt:soft_pastry{P}', '--softvt', f'pastry{P}', '--grid', '0',
                      '--force-sweep', *[f'{f:.4f}' for f in index_N], '--out', str(d)]+([] if render else ['--no-render']))
    (d/'spec.json').write_text(json.dumps(spec, indent=1)+'\n')
    if not (d/'summary.json').exists():
        with open(log, 'a') as fh:
            subprocess.run([sys.executable, __file__, 'batch', str(d/'spec.json')], stdout=fh, stderr=subprocess.STDOUT)
    S = json.loads((d/'summary.json').read_text())
    r = S['runs'][0]
    if 'error' in r:
        raise RuntimeError(f'{d}: {r["error"]}')
    npz = dict(np.load(next(d.glob('grasp_E*.npz')), allow_pickle=True))
    return r, npz


def cmd_batch(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    SG = install_posecoder(flow=spec.get('flow', 'soft'))
    real = SG.run
    SG.run = lambda a, E, offsets: real(a, E, [np.asarray(o, float) for o in spec['offsets']])
    sys.argv = ['soft_grasp.py', *spec['args']]
    SG.main()


def run_pastry_w2(a, P: str, ens):
    from risk_mvp import soft_data as SD
    d = a.out/f'pastry{P}'
    d.mkdir(parents=True, exist_ok=True)
    log = a.out/f'pastry{P}.log'
    tau = tau_of(P)
    offs = instance_offsets(P, a.instances)
    state_p = d/'w2_state.json'
    st = json.loads(state_p.read_text()) if state_p.exists() else dict(tact=None, rows={}, grasps=[])
    if st['tact'] is None:                      # touch probe: every instance once at PROBE_N, before any grasp
        r, npz = run_batch(d/'probe', P, [PROBE_N]*a.instances, offs, True, log, a.flow)
        st['tact'] = [SD.grasp_features({k: npz[k] for k in ('has', 'fn', 'dent')}, e)[0][0].tolist()
                      for e in range(a.instances)]
        st['probe_touch_s'] = [e['all_touch_s'] for e in r['envs']]
        state_p.write_text(json.dumps(st, indent=1)+'\n')
    envs = [(i, m) for i in range(a.instances) for m in a.methods]
    for g in range(a.grasps):
        if any(x['grasp'] == g for x in st['grasps']):
            continue
        thumb = [decide(m, P, st['tact'][i], st['rows'].get(f'{i}:{m}', []), ens) for i, m in envs]
        r, npz = run_batch(d/f'grasp{g}', P, [t/2 for t in thumb], [offs[i] for i, _ in envs], g == 0, log, a.flow)
        for j, ((i, m), e) in enumerate(zip(envs, r['envs'])):
            row = grasp_row(npz['fn'][:, j, 0], npz['d_pct'][:, j], tau)
            if row is not None:
                st['rows'].setdefault(f'{i}:{m}', []).append(row)
            broke = e['d_peak_pct'] > tau
            held = bool(e['success'])
            st['grasps'].append(dict(pastry=P, grasp=g, instance=i, method=m, thumb_target_N=round(thumb[j], 3),
                                     thumb_max_N=round(row['max_force'], 3) if row else 0., held=held, broke=broke,
                                     outcome='broke' if broke else 'ok' if held else 'dropped',
                                     d_max_pct=round(e['d_peak_pct'], 3), tau_pct=tau,
                                     dent_mm=round(max(e['hold_dent_mm']), 3), lifted_mm=round(e['lifted_mm'], 1),
                                     pre_touch=bool(e['pre_touch'])))
        state_p.write_text(json.dumps(st, indent=1)+'\n')
        print(f'  pastry{P} grasp {g}: ' + ', '.join(
            f'{m} {np.mean([x["outcome"] == "ok" for x in st["grasps"] if x["grasp"] == g and x["method"] == m]):.2f}'
            for m in a.methods), flush=True)


def cmd_w2(a):
    a.out.mkdir(parents=True, exist_ok=True)
    ens = load_forcebelief(a.model) if any(m.startswith('forcebelief') for m in a.methods) else None
    for P in a.pastries:
        print(f'=== pastry{P}', flush=True)
        try:
            run_pastry_w2(a, P, ens)
        except Exception as exc:                          # noqa: BLE001
            import traceback
            print(f'    pastry{P} failed: {exc}', flush=True)
            (a.out/f'pastry{P}_error.txt').write_text(traceback.format_exc())
    cmd_w2_table(a)


def cmd_w2_table(a):
    G = []
    for P in a.pastries:
        p = a.out/f'pastry{P}'/'w2_state.json'
        if p.exists():
            G += json.loads(p.read_text())['grasps']
    pct = lambda xs: f'{100*np.mean(xs):3.0f}%' if xs else '   -'     # noqa: E731
    lines = [f'W2: {len(G)} grasps; damage = SoftVTBench d > tau; success = held and not broken',
             f"{'method':20s} {'ok':>5s} {'broke':>6s} {'drop':>5s}  {'grasp 1..6 ok':28s} {'thumb N':>8s} {'dent mm':>8s}"]
    for m in a.methods:
        x = [g for g in G if g['method'] == m]
        by = ' '.join(pct([g['outcome'] == 'ok' for g in x if g['grasp'] == k]) for k in range(a.grasps))
        lines.append(f"{m:20s} {pct([g['outcome'] == 'ok' for g in x])} {pct([g['broke'] for g in x]):>6s} "
                     f"{pct([g['outcome'] == 'dropped' for g in x])}  {by:28s} "
                     f"{np.mean([g['thumb_target_N'] for g in x]) if x else 0:8.2f} {np.mean([g['dent_mm'] for g in x]) if x else 0:8.2f}")
    lines.append('\nper pastry (ok %, all grasps):')
    for P in a.pastries:
        x = [g for g in G if g['pastry'] == P]
        if x:
            lines.append(f'pastry{P}  ' + '  '.join(f"{m} {pct([g['outcome'] == 'ok' for g in x if g['method'] == m])}"
                                                    for m in a.methods))
    txt = '\n'.join(lines)
    print(txt)
    (a.out/'W2.txt').write_text(txt+'\n')
    (a.out/'W2.json').write_text(json.dumps(G, indent=1)+'\n')


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'one':
        return cmd_one(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == 'batch':
        return cmd_batch(sys.argv[2])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'table'):
        s = sub.add_parser(name)
        s.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/soft_W1')
        s.add_argument('--pastries', nargs='*', default=list(PASTRIES))
        s.add_argument('--forces', type=float, nargs='*', default=list(FORCES))
        s.add_argument('--flow', choices=FLOWS, default='soft', help="'rigid': task W3's grasp flow (install_posecoder)")
    for name in ('w2', 'w2-table'):
        s = sub.add_parser(name)
        s.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/soft_W2')
        s.add_argument('--pastries', nargs='*', default=list(PASTRIES))
        s.add_argument('--methods', nargs='*', default=list(W2_METHODS), choices=METHODS)
        s.add_argument('--instances', type=int, default=N_INST)
        s.add_argument('--grasps', type=int, default=N_GRASPS)
        s.add_argument('--model', type=Path, default=CB_MODEL, help='ForceBelief (CensorBayes) ensemble, task Q')
        s.add_argument('--flow', choices=FLOWS, default='soft', help="'rigid': task W3's grasp flow (install_posecoder)")
    a = ap.parse_args()
    dict(run=cmd_run, table=cmd_table, w2=cmd_w2, **{'w2-table': cmd_w2_table})[a.cmd](a)


if __name__ == '__main__':
    main()
