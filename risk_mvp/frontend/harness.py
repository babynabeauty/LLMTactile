"""Staged evaluation of a frontend policy (locked: the agent edits only risk_mvp/frontend/policy.py).

Layouts: every object is placed N times with a random yaw (0-360 deg), a shift of up to 1 cm in x and y, contact
friction 0.6-1.0 and mass 0.8-1.2 x the catalogue mass, drawn from (seed, object, layout), so a split and seed always
give the same layouts. The policy never sees which object it is, the yaw, the friction or the mass: only a noisy
measurement (api.observe), new for every attempt.

Attempts: plan() gives the first attempt. A failed attempt that left the object where it was (outcome in RETRYABLE,
object moved less than 3 mm before and during the close) can be retried: retry(obs, report) gives the next plan,
up to MAX_ATTEMPTS in all. On a real robot these are failures the arm can back off from; the simulator restarts the
layout, which is the same thing when the object did not move.

Outcome of one attempt (first that applies, in execution order):
  invalid_plan, policy_error           the plan broke a limit of api.validate / the policy raised
  ik_unreachable, table                the arm could not reach the wrist target / pressed on the table
  pre_touch                            the hand touched the object before closing
  never_touched, lost_close            a pressing finger never touched / lost the object while closing
  lost_lift, lost_hold, no_lift        a pressing finger let go while lifting / holding; the object rose < 3.5 cm
  held                                 lifted > 3.5 cm, every pressing finger in contact > 95 % of the hold
                                       (library.held, the criterion of the grasp-selection line)
Stages of a layout's last attempt: reach (not invalid / unreachable / table), touch (reach, and none of pre_touch,
never_touched, lost_close), held.
"""
from __future__ import annotations

import hashlib
import importlib.util
import traceback
import zlib
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

import risk_mvp.grasp  # noqa: F401  (registers egg_lying)
from risk_mvp.frontend import api
from risk_mvp.grasp import library as L

ROOT = Path(__file__).resolve().parents[2]
# objects with room above the template in the grasp-selection sweep (task B: template held rate < best)
# from task 2026-12-06-grasp-F: the 12 rigid objects of the risk line's three rigid groups (multi_data.SPLIT, the same
# train / test split as the grasp-selection line, risk_mvp/grasp/eval.py) + the small hen egg lying on the table.
# Tasks D and E used train=(strawberry, glass_cup, teacup, paper_cup), holdout=(lightbulb, egg_lying).
# the risk line's four groups, 3 training + 1 held-out object each; the breads as rigid stand-ins (grasp/__init__.py).
# extra: the lying hen egg, held out in task F, kept as a hard extra case outside the four groups.
# Task H: the held-out bread is the semmel (31.6 mm high, like the training breads); the sesame ring (21 mm, task G)
# was below what the hand reaches on the bare table (no finger touched it in 47 of 48 layouts).
SPLITS = dict(train=('012_strawberry', '015_peach', '014_lemon',              # soft fruit (local damage)
                     'paper_cup', 'glass_cup', 'teacup',                       # fragile
                     '056_tennis_ball', '061_foam_brick', '005_tomato_soup_can',  # hard
                     'bread_cinnamon_roll_rigid', 'bread_braid_rigid', 'bread_kaiser_rigid'),  # bread (rigid)
              holdout=('018_plum', 'lightbulb', 'goose_egg_lying', 'bread_semmel_rigid'),
              extra=('egg_lying',))
SPLIT_SEED = dict(train=0, holdout=1000, extra=2000)
SCORED_BY_TASK = ('holdout', 'extra')     # splits only the task script runs (FRONTEND_HOLDOUT=1)
# Hold force. 'sufficient' (default since task G): every pressing finger gets at least the force that holds this
# layout's object, from its true mass and friction, so a failure is the grasp's placement, not too little force;
# how much force is safe is the force pipeline's job, not the grasp program's. thumb >= HOLD_K m g / (2 mu) (the
# thumb opposes the other fingers: two friction contacts of mu F each), the other fingers in the finger set's
# default ratio (tripod / wrap 2:1:1, pinch 1:1); a larger force in the plan is kept. 'plan': the plan's forces.
# 'moduleB' (end to end): the force module (moduleb.py, version 2 since task I: Astra's mass and strength estimate
# -> belief -> forces in the finger set's ratio, set for the whole episode); no true mass, friction or threshold.
# 'moduleB_loop' (task J): the same start forces, raised while the object slips in the hand (moduleb.SlipLoop).
# 'moduleB_grip' (task L): the same start forces, raised while the fingertips' friction use is high (moduleb.GripLoop).
# 'moduleB_grip2' (task M): start at k = moduleb.K_START, raised on the whole grasp's friction use (moduleb.GripLoop2).
# Damage (damage=True in SimRunner, end-to-end runs): every layout gets a hidden damage threshold under one fingertip,
# log-uniform in its category's range (objects.CATEGORIES, as the risk line's uniform objects); a finger whose normal
# force stays above it for 3 ticks (damage.DamageJudge) breaks the object: outcome 'broke', not held.
HOLD_MODES = ('sufficient', 'plan', 'moduleB', 'moduleB_loop', 'moduleB_grip', 'moduleB_grip2')
HOLD_K = 4.
TRACE_PRE = 30                   # close ticks kept before the lift in a trace (task K)
G = 9.81
MAX_ATTEMPTS = 3
RETRYABLE = ('ik_unreachable', 'table', 'pre_touch', 'never_touched')
SHIFT_OK_MM = 3.
YAW_DEG, XY_SHIFT_M, MU, MASS_FACTOR = (0., 360.), .01, (.6, 1.), (.8, 1.2)
OUTCOMES = ('held', 'invalid_plan', 'policy_error', 'ik_unreachable', 'table', 'pre_touch', 'never_touched',
            'lost_close', 'lost_lift', 'lost_hold', 'no_lift', 'broke')
STAGES = ('reach', 'touch', 'held')
LOCKED = ('risk_mvp/frontend/api.py', 'risk_mvp/frontend/harness.py', 'risk_mvp/frontend/eval_stages.py',
          'risk_mvp/grasp/episode.py', 'risk_mvp/grasp/library.py')


def rng_for(seed: int, oid: str, layout: int, *tags) -> np.random.Generator:
    return np.random.default_rng([int(seed), zlib.crc32(oid.encode()), int(layout),
                                  *[zlib.crc32(str(t).encode()) for t in tags]])


def threshold_range(oid: str):
    from risk_mvp import objects as O
    return O.CATEGORIES[O.CATALOG[oid]['category']]


def layouts(oid: str, n: int, seed: int) -> List[dict]:
    out = []
    lo, hi = threshold_range(oid)
    for i in range(n):
        r = rng_for(seed, oid, i, 'layout')
        lay = dict(layout=i, yaw_deg=float(r.uniform(*YAW_DEG)), shift_xy=r.uniform(-XY_SHIFT_M, XY_SHIFT_M, 2),
                   mu=float(r.uniform(*MU)), mass_factor=float(r.uniform(*MASS_FACTOR)))
        lay['threshold_N'] = float(np.exp(rng_for(seed, oid, i, 'threshold').uniform(np.log(lo), np.log(hi))))
        out.append(lay)
    return out


def load_policy(path):
    path = Path(path).resolve()
    name = 'frontend_policy_'+hashlib.md5(str(path).encode()).hexdigest()[:8]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, 'plan', None)):
        raise ValueError(f'{path}: no plan(obs)')
    if not callable(getattr(mod, 'retry', None)):
        mod.retry = lambda obs, report: None
    return mod


def file_md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def outcome_of(row: dict) -> str:
    if row.get('broke'):
        return 'broke'
    if L.held(row):
        return 'held'
    o = L.outcome(row)
    return 'lost_hold' if o in ('success', 'slip', 'rotate') else o


def stages_of(outcome: str) -> Dict[str, bool]:
    reach = outcome not in ('invalid_plan', 'policy_error', 'ik_unreachable', 'table')
    touch = reach and outcome not in ('pre_touch', 'never_touched', 'lost_close')
    return dict(reach=reach, touch=touch, held=outcome == 'held')


def retryable(outcome: str, row: Optional[dict]) -> bool:
    return bool(outcome in RETRYABLE and row is not None and row.get('approach_shift_mm', 0.) < SHIFT_OK_MM
                and row.get('close_shift_mm', 0.) < SHIFT_OK_MM)


def plan_json(p: dict) -> dict:
    return dict(finger_set=p['finger_set'], offset=np.round(p['offset'], 4).tolist(),
                quat=np.round(p['quat'], 4).tolist(), approach=np.round(p['approach'], 4).tolist(), forces=p['forces'],
                aperture=round(float(p.get('aperture', 0.)), 3))


def attempt_report(attempt: int, plan: dict, outcome: str, row: dict) -> dict:
    """What retry() is told about the failed attempt (all measurable on a real robot)."""
    return dict(attempt=attempt, outcome=outcome, plan=plan_json(plan),
                ik_err_m=max(row.get('ik_err_pre', 0.), row.get('ik_err_align', 0.)),
                table_N_before_close=row.get('table_N_before_close', 0.), pre_touch=row.get('pre_touch', False),
                first_loss=row.get('first_loss'), approach_shift_mm=row.get('approach_shift_mm', 0.),
                close_shift_mm=row.get('close_shift_mm', 0.), all_touch_s=row.get('all_touch_s'))


class SimRunner:
    """One GraspScene per object, E = number of layouts; one episode per finger set used in an attempt."""

    def __init__(self, oid: str, lays: Sequence[dict], backend: str = 'gpu', hold: str = 'sufficient',
                 hold_k: float = HOLD_K, damage: bool = False, astra: Optional[dict] = None, trace: bool = False):
        """damage: judge damage against each layout's hidden threshold. astra: this object's Astra estimate
        {'mass_kg', 'safe_force_N'} (hold='moduleB'). trace (task K): record every force-controlled tick of each
        env's last attempt in self.traces (env -> dict, see _tick_hook)."""
        from risk_mvp import objects as O
        from risk_mvp.scene import GraspScene
        assert hold in HOLD_MODES, hold
        assert not hold.startswith('moduleB') or astra is not None, 'moduleB needs the Astra estimate'
        self.hold, self.hold_k, self.damage, self.astra = hold, float(hold_k), bool(damage), astra
        self.trace, self.traces = bool(trace), {}
        O.download([oid])                          # installs a generated / repository object (rigid breads) once
        self.sc = GraspScene(oid, len(lays), backend=backend)
        self.hull = np.asarray(self.sc.info['mesh'].convex_hull.vertices, float)
        self.lays = list(lays)
        self.centers = np.array([self.sc.center0+np.array([*l['shift_xy'], 0.]) for l in lays])

    def run(self, plans: Dict[int, dict], on_phase_end: Optional[Callable] = None) -> Dict[int, dict]:
        """plans: env -> validated plan with 'center_meas'. Returns env -> episode row. on_phase_end(finger_set, envs,
        phase): called at the end of each phase of each finger set's episode (e2e.py takes its snapshots there)."""
        from risk_mvp.grasp.episode import run_grasp_episode
        sc, E = self.sc, len(self.lays)
        mu = np.array([l['mu'] for l in self.lays])
        mass = np.array([l['mass_factor'] for l in self.lays])*sc.mass_kg

        def after_reset(s):
            s.set_friction(mu)
            s.set_mass(mass)
        out = {}
        for fs in L.FINGER_SETS:
            envs = [e for e, p in plans.items() if p['finger_set'] == fs]
            if not envs:
                continue
            fill = plans[envs[0]]
            full = [plans[e] if e in envs else fill for e in range(E)]
            rel = np.array([p['center_meas']+p['offset']-self.centers[e] if e in envs else fill['offset']
                            for e, p in enumerate(full)])
            fingers = L.FINGER_SETS[fs]['fingers']
            fm = None
            if self.hold.startswith('moduleB'):
                from risk_mvp.frontend.moduleb import finger_forces
                from risk_mvp.frontend.moduleb import K_START, K_SLIP
                fm = finger_forces(L.FINGER_SETS[fs]['targets'], self.astra,
                                   k=K_START if self.hold == 'moduleB_grip2' else K_SLIP)
            used = [hold_forces(p['forces'], fs, mass[e], mu[e], self.hold_k) if self.hold == 'sufficient'
                    else dict(fm['forces']) if fm is not None else dict(p['forces']) for e, p in enumerate(full)]
            targets = {f: np.array([u[f] for u in used], float) for f in fingers}
            loop = None
            if self.hold in ('moduleB_loop', 'moduleB_grip', 'moduleB_grip2'):
                from risk_mvp.frontend.moduleb import GripLoop, GripLoop2, SlipLoop, belief_cap_hi
                loop = dict(moduleB_loop=SlipLoop, moduleB_grip=GripLoop, moduleB_grip2=GripLoop2)[self.hold](
                    fingers, targets, envs, fm['forces'], belief_cap_hi(self.astra['safe_force_N']))
            on_tick, judge, rec = None, None, None
            if self.damage or loop is not None or self.trace:
                on_tick, judge, rec = self._tick_hook(fingers, loop)
            rows, _ = run_grasp_episode(sc, L.template(fs), rel, np.array([p['quat'] for p in full]),
                                        fingers=fingers, targets=targets,
                                        placement_yaw_deg=np.array([l['yaw_deg'] for l in self.lays]),
                                        centers=self.centers, approach=np.array([p['approach'] for p in full]),
                                        after_reset=after_reset, on_tick=on_tick,
                                        apertures=np.array([float(p.get('aperture', 0.)) for p in full]),
                                        on_phase_end=(lambda ph, fs=fs, envs=envs: on_phase_end(fs, envs, ph))
                                        if on_phase_end else None)
            for e in envs:
                row = dict(rows[e], forces_used=used[e])
                if judge is not None:
                    row.update(broke=bool(judge.broken[e]), damage_event=judge.event[e], threshold_N=float(self.thr[e]),
                               max_finger_N={f: round(float(judge.max_raw[e, i]), 3) for i, f in enumerate(fingers)})
                if fm is not None:
                    row['force_module'] = {k: v for k, v in fm.items() if k != 'forces'}
                if loop is not None:
                    row['force_module'].update(loop.summary(e))
                if rec is not None:                    # from TRACE_PRE ticks before the lift to the end
                    t0 = max(0, rec['phase'].index('lift')-TRACE_PRE) if 'lift' in rec['phase'] else 0
                    self.traces[e] = dict(finger_set=fs, fingers=list(fingers),
                                          **{k: np.asarray(v[t0:])[:, e].astype(np.float32) if k != 'phase'
                                             else np.array(v[t0:]) for k, v in rec.items()})
                out[e] = row
        return out

    def _tick_hook(self, fingers, loop=None):
        """on_tick for run_grasp_episode: the damage judge (damage=True) and the slip loop (moduleB_loop)."""
        from risk_mvp.damage import DamageJudge
        from risk_mvp.frontend.moduleb import GripLoop, GripLoop2
        from risk_mvp.scene import quat_to_mat
        sc = self.sc
        self.thr = np.array([l['threshold_N'] for l in self.lays])
        judge = DamageJudge(np.tile(self.thr[:, None], (1, len(fingers)))) if self.damage else None
        rec = dict(phase=[], rel_pos=[], rel_R=[], fn=[], ft=[], has=[]) if self.trace else None
        tick = [0]

        def on_tick(c, phase, all_touch_tick):
            if loop is not None or rec is not None:
                p, R = sc.object_pose()
                wp, wq = sc.wrist_pose()
                Rw = quat_to_mat(wq)
                rel = np.einsum('eji,ej->ei', Rw, p-wp)
            if isinstance(loop, (GripLoop, GripLoop2)):
                loop.update_forces(phase, np.stack([c[f]['fn'] for f in fingers], 1),
                                   np.stack([c[f]['tangential'] for f in fingers], 1))
            elif loop is not None:
                loop.update(phase, rel if phase in ('lift', 'hold') else None)
            if rec is not None:
                rec['phase'].append(phase)
                rec['rel_pos'].append(rel)
                rec['rel_R'].append(np.einsum('eji,ejk->eik', Rw, R))
                rec['fn'].append(np.stack([c[f]['fn'] for f in fingers], 1))
                rec['ft'].append(np.stack([c[f]['tangential'] for f in fingers], 1))
                rec['has'].append(np.stack([c[f]['has'] for f in fingers], 1))
            if judge is not None:
                judge.update(np.stack([c[f]['fn'] for f in fingers], 1), tick[0])
            tick[0] += 1
        return on_tick, judge, rec


def hold_forces(forces: dict, finger_set: str, mass_kg: float, mu: float, k: float = HOLD_K) -> dict:
    """The plan's forces raised to at least what holds mass_kg at friction mu (see HOLD_MODES)."""
    default = L.FINGER_SETS[finger_set]['targets']
    need = k*mass_kg*G/(2*mu)
    return {f: round(max(float(v), need*default[f]/default['thumb']), 3) for f, v in forces.items()}


def first_observations(oid: str, lays: Sequence[dict], runner, seed: int) -> List[dict]:
    """The observation each layout's first attempt gets in evaluate_object (same rng), without running a grasp."""
    return [api.observe(runner.centers[l['layout']], L.world_verts(runner.hull, l['yaw_deg']),
                        rng_for(seed, oid, l['layout'], 'obs', 0), attempt=0) for l in lays]


def evaluate_object(oid: str, policy, lays: Sequence[dict], runner, seed: int, log: Callable = print) -> List[dict]:
    """Every layout of one object, up to MAX_ATTEMPTS each. runner: SimRunner-like (hull, centers, run)."""
    hull_w = {l['layout']: L.world_verts(runner.hull, l['yaw_deg']) for l in lays}
    recs = {l['layout']: dict(object=oid, layout=l['layout'], yaw_deg=round(l['yaw_deg'], 1), mu=round(l['mu'], 3),
                              mass_factor=round(l['mass_factor'], 3), attempts=[]) for l in lays}
    last = {}
    open_ = [l['layout'] for l in lays]
    warned = [False]
    for a in range(MAX_ATTEMPTS):
        plans = {}
        for e in open_:
            obs = api.observe(runner.centers[e], hull_w[e], rng_for(seed, oid, e, 'obs', a), attempt=a)
            try:
                raw = policy.plan(obs) if a == 0 else policy.retry(obs, last[e])
            except Exception:                                  # noqa: BLE001
                if not warned[0]:
                    log(f'  policy raised on {oid} layout {e} attempt {a}:\n'+traceback.format_exc())
                    warned[0] = True
                recs[e]['attempts'].append(dict(attempt=a, outcome='policy_error'))
                continue
            if raw is None:                                    # retry gave up
                continue
            p, err = api.validate(raw)
            if p is None:
                recs[e]['attempts'].append(dict(attempt=a, outcome='invalid_plan', reason=err))
                continue
            p['center_meas'] = obs['center']
            plans[e] = p
        rows = runner.run(plans) if plans else {}
        open_ = []
        for e, p in plans.items():
            row = rows[e]
            oc = outcome_of(row)
            recs[e]['attempts'].append(dict(attempt=a, outcome=oc, plan=plan_json(p), lift_m=round(row['lift_m'], 4),
                                            forces_used=row.get('forces_used', p['forces']),
                                            **{k: row[k] for k in ('broke', 'threshold_N', 'max_finger_N',
                                                                   'force_module', 'damage_event') if k in row},
                                            **{k: v for k, v in attempt_report(a, p, oc, row).items()
                                               if k not in ('attempt', 'outcome', 'plan')}))
            if oc != 'held' and retryable(oc, row):
                last[e] = attempt_report(a, p, oc, row)
                open_.append(e)
    for r in recs.values():
        oc = r['attempts'][-1]['outcome'] if r['attempts'] else 'policy_error'
        r.update(final=oc, n_attempts=len(r['attempts']), first=r['attempts'][0]['outcome'] if r['attempts'] else oc,
                 **stages_of(oc))
    return [recs[l['layout']] for l in lays]


def summarize(records: Sequence[dict]) -> dict:
    def block(rs):
        n = len(rs)
        if not n:
            return dict(n=0)
        return dict(n=n, **{s: sum(r[s] for r in rs)/n for s in STAGES},
                    first_held=sum(r['first'] == 'held' for r in rs)/n,
                    mean_attempts=float(np.mean([r['n_attempts'] for r in rs])),
                    outcomes={o: c for o, c in Counter(r['final'] for r in rs).most_common()},
                    first_outcomes={o: c for o, c in Counter(r['first'] for r in rs).most_common()})
    objs = sorted({r['object'] for r in records})
    return dict(all=block(records), per_object={o: block([r for r in records if r['object'] == o]) for o in objs})


def format_summary(s: dict, per_object: bool = True) -> str:
    def line(name, b):
        if not b.get('n'):
            return f'{name:18s} (no layouts)'
        oc = ', '.join(f'{k} {v}' for k, v in b['outcomes'].items())
        return (f'{name:18s} n={b["n"]:3d}  reach {b["reach"]:.0%}  touch {b["touch"]:.0%}  held {b["held"]:.0%}  '
                f'(first attempt held {b["first_held"]:.0%}, attempts {b["mean_attempts"]:.2f})  last outcome: {oc}')
    out = [line('ALL', s['all'])]
    if per_object:
        out += [line(o, b) for o, b in s['per_object'].items()]
    return '\n'.join(out)
