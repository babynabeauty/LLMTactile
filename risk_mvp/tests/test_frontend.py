"""Frontend experiment (risk_mvp/frontend): observation, plan limits, attempts and retries, stages, compare.
No Genesis: the simulator is replaced by a fake runner."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.frontend import api, harness as H  # noqa: E402
from risk_mvp.grasp import library as L  # noqa: E402

CUBE = np.array([[x, y, z] for x in (-.02, .02) for y in (-.03, .03) for z in (-.04, .04)])


def row(**kw):
    r = dict(success=False, pre_touch=False, lift_m=.05, drift_mm=1., rot_deg=1., hold_contact_frac=dict(thumb=1.,
             index=1., middle=1.), first_loss=(None, None), ik_err_pre=0., ik_err_align=0., table_N_before_close=0.,
             approach_shift_mm=0., close_shift_mm=0., all_touch_s=.5)
    r.update(kw)
    return r


class FakeRunner:
    """Outcome decided by the plan: tilt sign of the quaternion's x part and finger set (for tests)."""

    def __init__(self, lays, decide):
        self.hull = CUBE
        self.lays = lays
        self.centers = np.array([[.5, 0, .1]]*len(lays))
        self.decide = decide
        self.calls = []

    def run(self, plans):
        self.calls.append(sorted(plans))
        return {e: self.decide(e, p) for e, p in plans.items()}


def test_observe_noise_and_no_identity():
    rng = np.random.default_rng(0)
    obs = api.observe(np.array([.5, 0, .1]), CUBE, rng)
    assert set(obs) == {'center', 'points', 'height', 'attempt'}
    assert np.linalg.norm(obs['center']-[.5, 0, .1]) < .02
    # points are relative to the measured centre: centre error + point noise only
    assert np.abs(obs['points']-CUBE).max() < .02
    assert abs(obs['height']-.08) < .01


def test_template_policy_is_library_pose_without_noise():
    pol = H.load_policy(ROOT/'risk_mvp/frontend/policies/template.py')
    obs = dict(center=np.zeros(3), points=CUBE, height=.08, attempt=0)
    p = pol.plan(obs)
    ref = L.palm_pose(L.Primitive('tripod', 0, 0, 'M'), CUBE)
    assert np.allclose(p['offset'], ref['offset']) and np.allclose(p['quat'], ref['quat'])
    edit = H.load_policy(ROOT/'risk_mvp/frontend/policy.py')
    q = edit.plan(obs)
    assert np.allclose(q['offset'], p['offset']) and edit.retry(obs, {}) is None


def test_validate_limits():
    ok = dict(finger_set='tripod', offset=[0, .05, .02], quat=[2, 0, 0, 0])
    p, err = api.validate(ok)
    assert err is None and np.isclose(np.linalg.norm(p['quat']), 1) and p['forces'] == dict(thumb=2., index=1., middle=1.)
    assert np.allclose(p['approach'], api.APPROACH_DEFAULT)
    bad = [dict(ok, finger_set='fist'), dict(ok, offset=[0, .3, 0]), dict(ok, quat=[0, 0, 0, 0]),
           dict(ok, approach=[0, 0, .5]), dict(ok, approach=[.1, 0, 0]), dict(ok, forces=dict(thumb=10.)),
           dict(ok, forces=dict(ring=1.)), dict(ok, offset=[np.nan, 0, 0]), 'tripod']
    for b in bad:
        assert api.validate(b)[0] is None, b
    p, _ = api.validate(dict(ok, forces=dict(index=1.5), approach=[.05, 0, .08]))
    assert p['forces']['index'] == 1.5 and p['forces']['thumb'] == 2.


def test_layouts_deterministic_and_ranges():
    a, b = H.layouts('teacup', 6, 0), H.layouts('teacup', 6, 0)
    assert all(np.allclose(x['shift_xy'], y['shift_xy']) and x['yaw_deg'] == y['yaw_deg'] for x, y in zip(a, b))
    assert H.layouts('teacup', 6, 1)[0]['yaw_deg'] != a[0]['yaw_deg']
    assert H.layouts('paper_cup', 6, 0)[0]['yaw_deg'] != a[0]['yaw_deg']
    for l in a:
        assert 0 <= l['yaw_deg'] < 360 and np.abs(l['shift_xy']).max() <= .01 and .6 <= l['mu'] <= 1
        assert .8 <= l['mass_factor'] <= 1.2


def test_outcomes_and_stages():
    assert H.outcome_of(row()) == 'held'
    assert H.outcome_of(row(ik_err_align=.05, lift_m=0.)) == 'ik_unreachable'
    assert H.outcome_of(row(ik_err_align=.05)) == 'held'          # held counts, however the hand got there
    assert H.outcome_of(row(pre_touch=True)) == 'pre_touch'
    assert H.outcome_of(row(first_loss=('thumb', 'never touched'), hold_contact_frac=dict(thumb=0.))) == 'never_touched'
    assert H.outcome_of(row(lift_m=.01)) == 'no_lift'
    assert H.outcome_of(row(broke=True)) == 'broke'                # broken counts as not held, even if lifted
    assert H.stages_of('broke') == dict(reach=True, touch=True, held=False)
    assert H.stages_of('held') == dict(reach=True, touch=True, held=True)
    assert H.stages_of('lost_lift') == dict(reach=True, touch=True, held=False)
    assert H.stages_of('pre_touch') == dict(reach=True, touch=False, held=False)
    assert H.stages_of('table') == dict(reach=False, touch=False, held=False)
    assert H.retryable('pre_touch', row())
    assert not H.retryable('pre_touch', row(close_shift_mm=5.))
    assert not H.retryable('lost_lift', row())


class RetryPolicy:
    """First attempt: tripod (fails with pre_touch on even layouts); retry: wrap."""
    seen = []

    @staticmethod
    def plan(obs):
        return api.library_pose(obs, 'tripod')

    @classmethod
    def retry(cls, obs, report):
        cls.seen.append(report)
        assert obs['attempt'] == 1 and report['outcome'] == 'pre_touch'
        return api.library_pose(obs, 'wrap')


def test_evaluate_with_retries_and_errors():
    lays = H.layouts('teacup', 4, 0)

    def decide(e, p):
        if p['finger_set'] == 'tripod' and e % 2 == 0:
            return row(pre_touch=True)
        return row()
    fr = FakeRunner(lays, decide)
    RetryPolicy.seen = []
    recs = H.evaluate_object('teacup', RetryPolicy, lays, fr, seed=0, log=lambda *a: None)
    assert fr.calls == [[0, 1, 2, 3], [0, 2]]
    assert [r['n_attempts'] for r in recs] == [2, 1, 2, 1]
    assert all(r['final'] == 'held' and r['held'] for r in recs)
    assert [r['first'] for r in recs] == ['pre_touch', 'held', 'pre_touch', 'held']
    assert len(RetryPolicy.seen) == 2
    s = H.summarize(recs)
    assert s['all']['held'] == 1 and s['all']['first_held'] == .5 and s['all']['mean_attempts'] == 1.5
    assert 'held' in H.format_summary(s)

    class Bad:
        @staticmethod
        def plan(obs):
            if obs['center'][0] > 0:
                raise RuntimeError('boom')

        @staticmethod
        def retry(obs, report):
            return None
    recs = H.evaluate_object('teacup', Bad, lays, FakeRunner(lays, decide), seed=0, log=lambda *a: None)
    assert all(r['final'] == 'policy_error' and not r['reach'] for r in recs)

    class Invalid(Bad):
        @staticmethod
        def plan(obs):
            return dict(finger_set='tripod', offset=[1, 0, 0], quat=[1, 0, 0, 0])
    recs = H.evaluate_object('teacup', Invalid, lays, FakeRunner(lays, decide), seed=0, log=lambda *a: None)
    assert all(r['final'] == 'invalid_plan' for r in recs)


def test_retry_stops_after_max_attempts_and_no_retry_when_moved():
    lays = H.layouts('teacup', 2, 0)

    class Always:
        @staticmethod
        def plan(obs):
            return api.library_pose(obs, 'tripod')

        @staticmethod
        def retry(obs, report):
            return api.library_pose(obs, 'tripod')
    fr = FakeRunner(lays, lambda e, p: row(pre_touch=True, close_shift_mm=0. if e == 0 else 9.))
    recs = H.evaluate_object('teacup', Always, lays, fr, seed=0, log=lambda *a: None)
    assert recs[0]['n_attempts'] == H.MAX_ATTEMPTS and recs[1]['n_attempts'] == 1


def test_compare_writes_figure(tmp_path):
    from risk_mvp.frontend import eval_stages as ES
    lays = H.layouts('teacup', 3, 0)
    recs = H.evaluate_object('teacup', RetryPolicy, lays, FakeRunner(lays, lambda e, p: row()), 0, lambda *a: None)
    for name in ('template', 'agent'):
        d = tmp_path/name
        d.mkdir()
        (d/'results.json').write_text(json.dumps(dict(split='train', objects=['teacup'], layouts_per_object=3,
                                                      summary=H.summarize(recs))))
    out = tmp_path/'cmp'
    ES.cmd_compare(type('A', (), dict(runs=[f'template={tmp_path/"template"}', f'agent={tmp_path/"agent"}'],
                                      out=str(out)))())
    md = (out/'compare.md').read_text()
    assert (out/'compare.png').stat().st_size > 1000 and 'agent' in md
    assert '| train | teacup | 100% | 100% |' in md


def test_splits_disjoint_and_known():
    from risk_mvp.objects import CATALOG, load
    tr, ho, ex = set(H.SPLITS['train']), set(H.SPLITS['holdout']), set(H.SPLITS['extra'])
    assert len(tr) == 12 and len(ho) == 4 and not tr & ho and not (tr | ho) & ex
    assert all(o in CATALOG for o in tr | ho | ex)
    groups = [CATALOG[o]['group'] for o in H.SPLITS['train']]
    assert sorted(set(groups)) == ['deformable', 'fragile', 'hard', 'local'] and all(groups.count(g) == 3 for g in set(groups))
    assert sorted(CATALOG[o]['group'] for o in ho) == ['deformable', 'fragile', 'hard', 'local']
    assert set(H.SPLIT_SEED) == set(H.SPLITS) and set(H.SCORED_BY_TASK) == {'holdout', 'extra'}


def test_rigid_breads_install_and_load(tmp_path):
    from risk_mvp import objects as O
    for oid in ('bread_cinnamon_roll_rigid', 'bread_braid_rigid', 'bread_kaiser_rigid', 'bread_sesame_ring_rigid',
                'bread_semmel_rigid'):
        O.download([oid], root=tmp_path)
        info = O.load(oid, root=tmp_path)
        ext = np.asarray(info['extent_m'])
        assert .015 < ext[2] < .06 and .05 < ext[:2].max() < .1, (oid, ext)
        assert .01 < info['mass_kg'] < .05 and info['strength_range_N'] == O.CATEGORIES['bread']


def test_hold_forces_scale_with_mass_and_friction():
    light = H.hold_forces(dict(thumb=2., index=1., middle=1.), 'tripod', .02, .8)
    assert light == dict(thumb=2., index=1., middle=1.)                  # the plan already holds a light object
    can = H.hold_forces(dict(thumb=2., index=1., middle=1.), 'tripod', .349, .6)
    need = H.HOLD_K*.349*H.G/(2*.6)
    assert np.isclose(can['thumb'], need, atol=1e-3) and np.isclose(can['index'], need/2, atol=1e-3)
    pinch = H.hold_forces(dict(thumb=2., index=2.), 'pinch', .349, .6)
    assert np.isclose(pinch['index'], pinch['thumb'])
    assert H.hold_forces(dict(thumb=20., index=1., middle=1.), 'tripod', .349, .6)['thumb'] == 20.  # larger plan kept


def test_attempt_records_forces_used():
    lays = H.layouts('teacup', 2, 0)
    used = dict(thumb=5., index=2.5, middle=2.5)
    recs = H.evaluate_object('teacup', RetryPolicy, lays, FakeRunner(lays, lambda e, p: row(forces_used=used)), 0,
                             lambda *a: None)
    assert all(t['forces_used'] == used for r in recs for t in r['attempts'])
    recs = H.evaluate_object('teacup', RetryPolicy, lays, FakeRunner(lays, lambda e, p: row()), 0, lambda *a: None)
    assert all(t['forces_used'] == t['plan']['forces'] for r in recs for t in r['attempts'])


def test_holdout_guard(monkeypatch):
    from risk_mvp.frontend import eval_stages as ES
    monkeypatch.delenv('FRONTEND_HOLDOUT', raising=False)
    for split in ('holdout', 'extra'):
        with pytest.raises(SystemExit):
            ES.cmd_run(type('A', (), dict(split=split, objects=None))())


def test_locked_files_exist():
    for p in H.LOCKED:
        assert (ROOT/p).exists(), p


def test_first_observations_match_evaluation():
    lays = H.layouts('teacup', 3, 0)
    seen = []

    class Rec:
        @staticmethod
        def plan(obs):
            seen.append(obs)
            return api.library_pose(obs, 'tripod')

        @staticmethod
        def retry(obs, report):
            return None
    fr = FakeRunner(lays, lambda e, p: row())
    H.evaluate_object('teacup', Rec, lays, fr, 0, lambda *a: None)
    for a, b in zip(H.first_observations('teacup', lays, fr, 0), seen):
        assert np.allclose(a['center'], b['center']) and np.allclose(a['points'], b['points'])


def test_layout_thresholds_in_category_range():
    for oid in ('015_peach', 'bread_semmel_rigid', 'glass_cup'):
        lo, hi = H.threshold_range(oid)
        th = [l['threshold_N'] for l in H.layouts(oid, 40, 3)]
        assert all(lo <= t <= hi for t in th) and len(set(th)) == 40
        assert th == [l['threshold_N'] for l in H.layouts(oid, 40, 3)]


def test_force_module_v2_hold_and_cap():
    from risk_mvp.frontend import moduleb as MB
    tri = dict(thumb=2., index=1., middle=1.)
    can = MB.finger_forces(tri, dict(mass_kg=.349, safe_force_N=[30., 80.]))
    need = MB.K_SLIP*.349*MB.G/(2*MB.MU_HAT)
    assert can['forces']['thumb'] == pytest.approx(min(need, MB.FMAX_N), abs=1e-3) and not can['limited_by_damage']
    assert can['forces']['index'] == pytest.approx(can['forces']['middle'])
    peach = MB.finger_forces(tri, dict(mass_kg=.033, safe_force_N=[.5, 2.]))
    assert peach['limited_by_damage'] and peach['forces']['thumb'] == pytest.approx(peach['cap_N'], abs=1e-3)
    assert peach['cap_N'] == pytest.approx(np.exp(-1.6449*MB.SIGMA), rel=1e-3)        # median 1 N, 5 % quantile
    assert all(v >= MB.MIN_N for v in peach['forces'].values())
    light = MB.finger_forces(dict(thumb=2., index=2.), dict(mass_kg=.005, safe_force_N=[10., 20.]))
    assert light['forces'] == dict(thumb=MB.MIN_N, index=MB.MIN_N)


def test_astra_truth_props():
    from risk_mvp.frontend import astra_props as AP
    t = AP.truth_props(['015_peach', 'bread_semmel_rigid'])
    assert t['015_peach']['safe_force_N'] == [.5, 2.] and t['bread_semmel_rigid']['mass_kg'] == pytest.approx(.026)


def test_astra_combine_and_parse():
    from risk_mvp.frontend import astra_props as AP
    a = AP.parse('x {"name": "roll", "material": "bread", "mass_g": 30, "safe_force_N": [4, 1], "confidence": 0.5}')
    assert a['safe_force_N'] == [1., 4.]
    b = dict(a, mass_g=50., safe_force_N=[4., 16.])
    m = AP.combine([a, None, b, dict(a, mass_g=40.)])
    assert m['mass_kg'] == pytest.approx(.04) and m['answers'] == 3
    assert m['safe_force_N'][0] == pytest.approx((1*1*4)**(1/3)) and m['safe_force_N'][1] == pytest.approx((4*4*16)**(1/3))
    assert set(AP.all_objects()) == set(H.SPLITS['train']) | set(H.SPLITS['holdout']) | set(H.SPLITS['extra'])


def test_slip_loop_raises_force_only_while_slipping_and_up_to_limit():
    from risk_mvp.frontend import moduleb as MB
    fingers, E = ('thumb', 'index', 'middle'), 3
    targets = {f: np.full(E, v) for f, v in dict(thumb=.5, index=.25, middle=.25).items()}
    loop = MB.SlipLoop(fingers, targets, envs=[0, 1], start=dict(thumb=.5), cap_hi=1.)
    pos = np.zeros((E, 3))
    loop.update('close', None)
    for t in range(40):
        pos[0, 2] -= .001                    # env 0 slides 1 mm per tick (60 mm/s); env 1 still; env 2 not ours
        pos[2, 2] -= .001
        loop.update('lift', pos.copy())
    assert targets['thumb'][0] == pytest.approx(1.) and targets['index'][0] == pytest.approx(.5)   # ratio kept
    assert targets['thumb'][1] == .5 and targets['thumb'][2] == .5
    s = loop.summary(0)
    assert s['at_limit'] and s['grows'] > 0 and loop.summary(1)['slip_ticks'] == 0
    heavy = MB.SlipLoop(fingers, {f: np.full(1, 17.) for f in fingers}, [0], dict(thumb=17.), cap_hi=1.)
    assert heavy.limit == 17.                # never below the open-loop start
    assert MB.belief_cap_hi([.5, 2.]) == pytest.approx(1.)


def test_slip_calib_on_synthetic_traces(tmp_path):
    import pickle
    from risk_mvp.frontend import slip_calib as SC
    T, pre = 200, 30
    phase = np.array(['close']*pre+['lift']*60+['hold']*(T-pre-60))

    def tr(slide_mm_per_tick):
        pos = np.zeros((T, 3), np.float32)
        pos[pre:, 2] = -np.arange(T-pre)*slide_mm_per_tick/1000
        return dict(finger_set='tripod', fingers=['thumb', 'index', 'middle'], phase=phase, rel_pos=pos,
                    rel_R=np.tile(np.eye(3, dtype=np.float32), (T, 1, 1)), fn=np.ones((T, 3), np.float32),
                    ft=np.full((T, 3), .2, np.float32), has=np.ones((T, 3), np.float32))
    d = tmp_path/'run'
    (d/'traces').mkdir(parents=True)
    recs = [dict(object='obj', layout=i, attempts=[dict(outcome=oc)]) for i, oc in enumerate(['held', 'lost_lift'])]
    (d/'results.json').write_text(json.dumps(dict(records=recs)))
    with open(d/'traces'/'obj.pkl', 'wb') as f:
        pickle.dump({0: tr(0.), 1: tr(.23)}, f)
    items = SC.load([d])
    assert [x['label'] for x in items] == ['stable', 'slip']
    rows, ok, S = SC.evaluate(items, .1)
    best = [r for r in ok if r['kind'] == 'disp' and r['params'] == [1.]][0]
    assert best['caught'] == 1. and best['false_alarm'] == 0.
    assert S[1]['t_fail'] == 14                               # 0.23 mm per tick passes 3 mm at tick 14
    ratio = [r for r in rows if r['kind'] == 'ratio' and r['params'] == [.3, 1]][0]
    assert ratio['caught'] == 0. and ratio['false_alarm'] == 0.


def test_grip_loop_follows_friction_use():
    from risk_mvp.frontend import moduleb as MB
    fingers, E = ('thumb', 'index', 'middle'), 3
    targets = {f: np.full(E, v) for f, v in dict(thumb=.5, index=.25, middle=.25).items()}
    loop = MB.GripLoop(fingers, targets, envs=[0, 1], start=dict(thumb=.5), cap_hi=1.)
    fn = np.ones((E, 3))
    ft = np.array([[.9, .1, .1], [.3, .3, .3], [.9, .9, .9]])       # env 0 near its friction limit, env 1 easy
    loop.update_forces('close', fn, ft)
    assert targets['thumb'][0] == .5                                  # only lift and hold
    loop.update_forces('lift', fn, ft)
    assert targets['thumb'][0] == pytest.approx(.5*MB.GRIP_MAX_STEP) and targets['index'][0] == pytest.approx(.25*MB.GRIP_MAX_STEP)
    assert targets['thumb'][1] == .5 and targets['thumb'][2] == .5   # below target; env 2 not ours
    for _ in range(10):
        loop.update_forces('hold', fn, ft)
    assert targets['thumb'][0] == pytest.approx(1.) and loop.summary(0)['at_limit']
    ft2 = ft.copy(); ft2[0, 0] = .5
    t0 = targets['thumb'][0]
    loop.update_forces('hold', np.full((E, 3), 1.), ft2)
    assert targets['thumb'][0] == t0                                  # never down, never above the limit


def test_grip_loop2_uses_whole_grasp_friction_and_low_start():
    from risk_mvp.frontend import moduleb as MB
    tri = dict(thumb=2., index=1., middle=1.)
    lo = MB.finger_forces(tri, dict(mass_kg=.15, safe_force_N=[12., 33.]), k=MB.K_START)
    hi = MB.finger_forces(tri, dict(mass_kg=.15, safe_force_N=[12., 33.]))
    assert lo['forces']['thumb'] == pytest.approx(hi['forces']['thumb']*MB.K_START/MB.K_SLIP, rel=1e-3)
    fingers, E = ('thumb', 'index', 'middle'), 2
    targets = {f: np.full(E, v) for f, v in dict(thumb=.5, index=.25, middle=.25).items()}
    loop = MB.GripLoop2(fingers, targets, envs=[0, 1], start=dict(thumb=.5), cap_hi=2.)
    fn = np.array([[1., .1, 1.], [1., 1., 1.]])
    ft = np.array([[.2, .09, .2], [.6, .6, .6]])        # env 0: one light finger near its limit, grasp fine overall
    loop.update_forces('lift', fn, ft)
    assert targets['thumb'][0] == .5                     # per-finger max would be 0.9, the grasp's use 0.24
    assert targets['thumb'][1] == pytest.approx(.5*min(.6/MB.R_TARGET2, MB.GRIP_MAX_STEP))


def test_e2e_fixed_allocator_and_snapshot_and_summary(tmp_path):
    from risk_mvp import episode as EP
    from risk_mvp.frontend import e2e
    real = EP.Allocator
    try:
        e2e.install_fixed()
        e2e.install_fixed()                                  # idempotent
        rep = EP.Allocator(None, 4, mode='fixed').solve(w_ext=None, mu=.5)
        assert rep['finger_normal'] == dict(thumb=2., index=1., middle=1.) and rep['feasible']
    finally:
        EP.Allocator = real
        EP._e2e_fixed = False

    class Part:
        def region_of(self, p):
            return (np.asarray(p)[..., 2] > 0).astype(int)
    E = 2
    cap = dict(q=np.zeros((E, 18)), target=np.ones((E, 18)), kp=np.ones((E, 18)), obj_pos_file=np.zeros((E, 3)),
               obj_quat=np.tile([1., 0, 0, 0], (E, 1)), obj_center=np.zeros((E, 3)),
               point_obj={f: np.array([[.01, 0, .02], [.01, 0, -.02]]) for f in e2e.FINGERS},
               normal_obj={f: np.array([[-1., 0, 0], [0, 0, 0]]) for f in e2e.FINGERS},
               fn={f: np.array([1., 2.]) for f in e2e.FINGERS})
    risk = dict(k_regions=4, partition_seed=3, partition_separate=[[0, 0, 0], [0, 0, 1]])
    s = e2e.snapshot_from(cap, 1, 'x', risk, Part(), 'tripod', 1)
    assert s['k_regions'] == 4 and s['partition_seed'] == 3
    assert s['contacts']['thumb']['region'] == 0 and s['contacts']['thumb']['fn'] == 2.
    assert abs(np.linalg.norm(s['contacts']['index']['normal_obj'])-1) < 1e-9   # degenerate normal replaced
    rows = [dict(object=o, method=m, grasp=g, success=ok, broke=not ok and m == 'fixed', dropped=not ok and m != 'fixed')
            for o in ('a', 'b') for m in ('fixed', 'bayes') for g in range(3)
            for ok in [m == 'bayes' and g > 0 or o == 'b']]
    S = e2e.summarise(rows, ['fixed', 'bayes'])
    assert S['grasps'] == 3 and S['methods']['bayes']['by_grasp']['success'] == [.5, 1., 1.]
    assert S['methods']['fixed']['by_object']['a']['broke'] == 1.
    assert S['methods']['bayes']['by_object_first_last']['a'] == dict(first=0., last=1.)
    assert 'bayes' in e2e.report(S)
    e2e.plot(S, tmp_path/'e2e.png')
    assert (tmp_path/'e2e.png').exists()


def test_e2e_strength_override():
    from risk_mvp import objects as O
    from risk_mvp.frontend import e2e
    old = dict(O.CATEGORIES)
    try:
        ch = e2e.set_strength(['glass=10,30', 'porcelain=15,40'])
        assert O.CATEGORIES['glass'] == (10., 30.) and ch['porcelain'][1] == [15., 40.]
        assert O.CATEGORIES['soft_fruit'] == old['soft_fruit']
        with pytest.raises(SystemExit):
            e2e.set_strength(['nope=1,2'])
    finally:
        O.CATEGORIES.clear()
        O.CATEGORIES.update(old)


def test_e2e_censorbayes_cards_and_hazard():
    """Live-instance cards have the training layout, and a (barely trained) ensemble returns allocator hazards."""
    torch = pytest.importorskip('torch')
    from risk_mvp import censor_bayes as CB, multi_data as MD
    from risk_mvp.allocator import GRID_N
    from risk_mvp.risk_model import TACT_DIM
    from risk_mvp.frontend import e2e
    K = 5
    rec = dict(thresholds_N=[2.]*K, condition='plain', variant='a', instance=0,
               vlm={'1': dict(label='fragile', confidence=.8, reason='soft spot')},
               vlm_object=dict(strength='fragile', safe_force_N=[1., 3.]))
    tact = np.zeros((K, TACT_DIM))
    arc = [dict(region=1, broke=False, lower=1.5, upper=np.inf, max_force=1.5, hist=None)]
    s = e2e.cb_samples([rec, rec], '012_strawberry', [(tact, {}, {}), (tact, {}, {})], [[], arc])
    cfg = MD.multi_config()
    assert s[0]['cards'].shape == (K, cfg.region_dim) and s[0]['obj']['group'] == 'local'
    assert s[1]['arc_rows'] == arc and e2e.group_of('goose_egg_lying') == 'hard'
    train = [dict(obj=dict(oid='o', group='local', thr=np.full(K, 2.)), cards=s[0]['cards'],
                  rows=[dict(region=1, broke=True, lower=1., upper=3.)], arc_rows=[])]*4
    gp = dict(local=dict(median_N=2., sigma_obj=.5, sigma_region=.2))
    ens = CB.Ensemble([CB.train_one(train, gp, steps=2, batch_size=2)], train, gp)
    H = ens.hazard(s, K).numpy()
    assert H.shape == (2, K, len(GRID_N)) and np.all(np.diff(H, axis=-1) >= -1e-6)
    # the eval_seq hook: --model <train-cb file> loads the ensemble and answers model_hazard with it
    from risk_mvp import eval_seq as ES
    real = ES.load_model, ES.model_hazard
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            torch.save(dict(ensemble=ens, group_priors=gp), Path(d)/'cb.pt')
            e2e.install_censorbayes()
            m, cfg_, novlm = ES.load_model(Path(d)/'cb.pt')
        assert cfg_ == 'censorbayes' and not novlm
        with torch.device('meta'):         # Genesis makes another device torch's default: the hook must not care
            H2 = ES.model_hazard(m, cfg_, novlm, [rec], '012_strawberry', np.zeros((K, 8)), [(tact, {}, {})], [arc], .5)
        assert H2.shape == (1, K, len(GRID_N))
        brk = [dict(region=1, broke=True, lower=.3, upper=.45, max_force=.45, hist=None)]*3
        with tempfile.TemporaryDirectory() as d:
            torch.save(dict(ensemble=ens, group_priors=gp), Path(d)/'cb.pt')
            m0, cfg0, _ = ES.load_model(str(Path(d)/'cb.pt')+e2e.NOUPDATE)
        assert cfg0 == 'censorbayes_noupdate'
        upd = ES.model_hazard(m, cfg_, False, [rec], '012_strawberry', np.zeros((K, 8)), [(tact, {}, {})], [brk], .5)
        no = ES.model_hazard(m0, cfg0, False, [rec], '012_strawberry', np.zeros((K, 8)), [(tact, {}, {})], [brk], .5)
        pri = ES.model_hazard(m0, cfg0, False, [rec], '012_strawberry', np.zeros((K, 8)), [(tact, {}, {})], [[]], .5)
        assert np.allclose(no, pri) and not np.allclose(upd, pri)     # no update: the earlier grasps are ignored
    finally:
        ES.load_model, ES.model_hazard = real
        ES._e2e_cb = False


def test_e2e_censorbayes_handwritten_base():
    """train-cb --base handwritten: an untrained ensemble is the handwritten prior + exact update (the 'bayes' method),
    and a group-prior ensemble is untouched by the patch."""
    torch = pytest.importorskip('torch')
    from risk_mvp import bayes_prior as BP, censor_bayes as CB
    from risk_mvp.frontend import e2e
    from risk_mvp.risk_model import TACT_DIM
    K = 5
    vlm = {'1': dict(label='fragile', confidence=.8, reason='soft spot'), '3': dict(label='strong', confidence=.6)}
    vobj = dict(strength='fragile', safe_force_N=[.5, 2.], confidence=.7)
    rec = dict(thresholds_N=[2.]*K, condition='plain', variant='a', instance=0, vlm=vlm, vlm_object=vobj)
    tact = np.zeros((K, TACT_DIM))
    arc = [dict(region=1, broke=True, lower=.2, upper=.6, max_force=.6, hist=None),
           dict(region=0, broke=False, lower=.8, upper=np.inf, max_force=.8, hist=None)]
    s = e2e.cb_samples([rec, rec], '012_strawberry', [(tact, {}, {})]*2, [[], arc])
    e2e.install_hw_base()
    gp = dict(local=dict(median_N=1.5, sigma_obj=.6, sigma_region=.2))
    net = CB.PriorNet(s[0]['cards'].shape[1]).eval()           # zero-initialised heads: no correction
    hw = CB.Ensemble([net], s, dict(gp, **{e2e.HW_BASE: True}))
    mu_s, sd_s, mu_d, sd_d, _, _ = hw.params(s, K)
    ref = BP.prior_params(vlm, vobj, K)
    assert np.isclose(mu_s[0].item(), ref[0]) and np.isclose(sd_s[0].item(), ref[1])
    assert np.allclose(mu_d[0].numpy(), ref[2], atol=1e-6) and np.allclose(sd_d[0].numpy(), ref[3], atol=1e-6)
    med_cb = np.exp((CB.X[None, None]*hw.logpost(s, K)[0].exp()).sum(-1).numpy())     # geometric posterior means
    for b, rows in enumerate(([], arc)):                    # the handwritten 'bayes' belief, on its own grid
        med_bp = np.exp(BP.posterior(vlm, vobj, K, rows)@BP.X)
        assert np.allclose(med_cb[b], med_bp, rtol=.03), (b, med_cb[b], med_bp)
    assert med_cb[1, 1] < med_cb[0, 1] < med_cb[0, 0]          # fragile region lower; a break lowers it further
    grp = CB.Ensemble([net], s, gp)                            # the group prior: as before
    assert np.isclose(grp.params(s, K)[0][0].item(), np.log(1.5))
    train = [dict(s[0], rows=[dict(region=1, broke=True, lower=.2, upper=.6)], arc_rows=[])]*4
    net2 = CB.train_one(train, dict(gp, **{e2e.HW_BASE: True}), steps=2, batch_size=2)    # trains through the patch
    assert np.isfinite(CB.Ensemble([net2], train, dict(gp, **{e2e.HW_BASE: True})).hazard(s, K).numpy()).all()


def test_e2e_dump_cards(tmp_path):
    """Task T: the first-grasp cards and the beliefs (models, input ablations, handwritten) are dumped once per object."""
    torch = pytest.importorskip('torch')
    import json
    from risk_mvp import censor_bayes as CB
    from risk_mvp.frontend import e2e
    from risk_mvp.risk_model import TACT_DIM
    K = 4
    rec = dict(thresholds_N=[2.]*K, condition='plain', variant='a', instance=0, mass_kg=.1,
               vlm={'1': dict(label='fragile', confidence=.8, reason='soft spot')},
               vlm_object=dict(strength='normal', safe_force_N=[2., 8.]))
    tact = np.zeros((K, TACT_DIM))
    tact[[0, 1]] = [.3, 1., 0.]
    settle = [(tact, {}, {'thumb': 0, 'index': 1, 'middle': 1})]*2
    s = e2e.cb_samples([rec], '014_lemon', settle[:1], [[]])
    e2e.install_hw_base()
    gp = dict(local=dict(median_N=1.5, sigma_obj=.6, sigma_region=.2))
    hw = CB.Ensemble([CB.PriorNet(s[0]['cards'].shape[1]).eval()], s, dict(gp, **{e2e.HW_BASE: True}))
    grp = CB.Ensemble([CB.PriorNet(s[0]['cards'].shape[1]).eval()], s, gp)
    e2e.DUMP = dict(path=tmp_path/'cards.jsonl', models=[('Q', grp)], tact_mean={'local': np.array([.2, 1., 0.])})
    try:
        e2e.install_censorbayes()
        from risk_mvp import eval_seq as ES
        ES.model_hazard(hw, 'censorbayes', False, [rec]*2, '014_lemon', np.zeros((K, 8)), settle, [[], []], .5)
        ES.model_hazard(hw, 'censorbayes', False, [rec]*2, '014_lemon', np.zeros((K, 8)), settle,
                        [[dict(region=1, broke=False, lower=1., upper=np.inf, max_force=1., hist=None)], []], .5)
    finally:
        e2e.DUMP = None
    rows = [json.loads(l) for l in open(tmp_path/'cards.jsonl')]
    assert len(rows) == 2 and rows[0]['object'] == '014_lemon' and rows[0]['group'] == 'local'
    m = rows[0]['models']
    assert set(m) == {'S', 'Q', 'S_no_touch', 'S_train_touch', 'S_no_text'}
    assert np.allclose(m['S']['median_N'], rows[0]['handwritten']['median_N'], rtol=1e-3)     # untrained = handwritten
    assert np.isclose(m['Q']['median_N'][0], 1.5, rtol=1e-3)                                    # untrained = group prior
    assert m['S']['median_N'][1] < m['S']['median_N'][0] and len(rows[0]['touch']) == K


def test_e2e_censorbayes_hazard_is_convex_for_the_allocator():
    """The allocator reads hazards as the max of affine pieces: the CensorBayes hazard handed to it must be convex,
    or a saturated far-out piece reads as a huge hazard at every force (tasks Q-S: allocator infeasible)."""
    torch = pytest.importorskip('torch')
    from risk_mvp import bayes_prior as BP, censor_bayes as CB, eval_seq as ES
    from risk_mvp.allocator import GRID_N, pwl_from_hazard
    from risk_mvp.frontend import e2e
    from risk_mvp.risk_model import TACT_DIM
    K = 4
    vobj = dict(strength='normal', safe_force_N=[2., 8.])
    rec = dict(thresholds_N=[2.]*K, condition='plain', variant='a', instance=0, vlm={}, vlm_object=vobj)
    tact = np.zeros((K, TACT_DIM))
    s = e2e.cb_samples([rec], '014_lemon', [(tact, {}, {})], [[]])
    e2e.install_hw_base()
    gp = {'local': dict(median_N=1.5, sigma_obj=.6, sigma_region=.2), e2e.HW_BASE: True}
    ens = CB.Ensemble([CB.PriorNet(s[0]['cards'].shape[1]).eval()], s, gp)
    e2e.install_censorbayes()
    H = ES.model_hazard(ens, 'censorbayes', False, [rec], '014_lemon', np.zeros((K, 8)), [(tact, {}, {})], [[]], .5)[0]
    assert np.all(np.diff(np.diff(H, axis=-1)/np.diff(GRID_N), axis=-1) >= -1e-9)          # convex
    a, b = pwl_from_hazard(H)
    i = int(np.argmin(abs(GRID_N-2.)))
    assert np.isclose((a*GRID_N[i]+b).max(-1)[0], H[0, i], rtol=1e-6)                        # the allocator reads H
    Hb = BP.hazard({}, vobj, K, [])                                                            # = handwritten (untrained)
    assert np.isclose(H[0, i], Hb[0, i], rtol=.15) and H[0, i] < 1.     # coarser grid: a little more cautious


def test_soft_e2e_posecoder_plans_every_pastry():
    """Task W1: PoseCoder gives a valid three-finger plan on each SoftVTBench pastry mesh soft_grasp builds."""
    import pytest
    pytest.importorskip('skimage')
    from types import SimpleNamespace
    from risk_mvp import soft_grasp as SG
    from risk_mvp.frontend.soft_e2e import PASTRIES, posecoder_plan
    from risk_mvp.grasp import library as L
    for P in PASTRIES:
        m, _ = SG.object_mesh(SimpleNamespace(radius=.0335, flat_mm=3., shape=f'softvt:soft_pastry{P}', shape_scale=1.))
        p = posecoder_plan(m)
        assert tuple(L.FINGER_SETS[p['finger_set']]['fingers']) == ('thumb', 'index', 'middle')
        assert np.linalg.norm(p['offset']) < .25 and abs(np.linalg.norm(p['quat'])-1) < 1e-6


def test_soft_e2e_wrist_target_drops_soft_grasp_base_offset():
    """W1 bug: soft_grasp's default --offset (the tennis ball's) was added to PoseCoder's pose. Only the jitter stays."""
    from risk_mvp.frontend.soft_e2e import instance_offsets, wrist_targets
    from risk_mvp.soft_grasp import TENNIS_OFFSET
    c, plan = np.array([.5, 0., .1]), np.array([.01, .02, .1])
    assert np.allclose(wrist_targets(c, plan, [TENNIS_OFFSET]*2, TENNIS_OFFSET), c+plan)
    offs = np.asarray(instance_offsets('001'))
    jit = wrist_targets(c, plan, offs, TENNIS_OFFSET)-(c+plan)
    assert offs.shape == (4, 3) and np.abs(jit).max() <= .003 and np.abs(jit).max() > 0


def test_soft_e2e_w2_force_rule_and_rows():
    """W2: thumb target = 5 % quantile of the belief; a survived grasp raises it; d > tau gives a broke row."""
    from risk_mvp.frontend import soft_e2e as W
    q0 = W.thumb_quantile(W.handprior_hazard('001', []))
    row = dict(region=0, broke=False, lower=5., upper=float('inf'), max_force=5., hist=[0.]*30)
    q1 = W.decide('handprior_update', '001', None, [row]*3, None)
    assert 1. < q0 < q1 <= W.THUMB_MAX_N
    assert W.decide('handprior', '001', None, [row]*3, None) == pytest.approx(min(max(q0, W.THUMB_MIN_N), W.THUMB_MAX_N))
    assert W.decide('fixed', '001', None, [], None) == 2*W.FIXED_N
    f = np.r_[np.zeros(5), np.full(50, 3.), np.full(50, 5.)]
    r = W.grasp_row(f, np.r_[np.zeros(80), np.full(25, 9.)], 8.)
    assert r['broke'] and r['upper'] >= r['lower'] > 0
    r = W.grasp_row(f, np.zeros(105), 8.)
    assert not r['broke'] and r['lower'] == pytest.approx(5.) and np.isinf(r['upper'])
    assert W.grasp_row(np.zeros(20), np.zeros(20), 8.) is None


def test_soft_e2e_w2_forcebelief_card_runs_through_censorbayes():
    """The deformable card W2 builds has the training cards' width and goes through a CensorBayes ensemble."""
    from risk_mvp import censor_bayes as CB, multi_data as MD
    from risk_mvp.frontend import soft_e2e as W
    row = dict(region=0, broke=False, lower=5., upper=float('inf'), max_force=5., hist=[0.]*30)
    s = W.forcebelief_sample('001', [.1, .2, 1.], [])
    assert s['cards'].shape == (1, MD.multi_config().region_dim)
    S = []
    for _ in range(4):
        x = W.forcebelief_sample('001', [.1, .2, 1.], [])
        x['rows'] = W._rows_np([row])
        S.append(x)
    ens = CB.train(S, {g: dict(median_N=7., sigma_obj=.3, sigma_region=.05) for g in MD.GROUPS}, members=1, steps=3)
    ens.F, ens.loo = ens.F.to('cpu'), ens.loo.to('cpu')
    t = W.decide('forcebelief_update', '001', [.1, .2, 1.], [row], ens)
    assert W.THUMB_MIN_N <= t <= W.THUMB_MAX_N


def test_soft_e2e_w3_rigid_flow_helpers():
    """W3: ring and little finger hold still until every force-controlled finger touches, then close at the rigid
    episode's speed; the descent is grasp/episode.py's smoothstep."""
    from risk_mvp.frontend import soft_e2e as W
    from risk_mvp.grasp.episode import AUX_SPEED_RAD_S
    cur, goal = np.zeros((2, 4)), np.ones((2, 4))
    out = W.aux_step(cur, goal, [False, True])
    assert np.allclose(out[0], 0) and np.allclose(out[1], AUX_SPEED_RAD_S/60)
    x = cur
    for _ in range(400):
        x = W.aux_step(x, goal, [True, True])
    assert np.allclose(x, goal)
    assert W.smoothstep(0, 60) == 0 and W.smoothstep(60, 60) == 1 and W.smoothstep(30, 60) == pytest.approx(.5)
    assert W.FLOWS == ('soft', 'rigid')


def test_stereo_loc_geometry_round_trip_and_triangulation():
    """Task X: wrist pose <-> camera pose round trip; two-view triangulation of a sphere's silhouette centroid."""
    import numpy as np
    from risk_mvp.frontend import stereo_loc as X
    view = dict(position_m=[.058, 0., -.032], lookat_m=[.70, .02, .73], up=[-.76, -.01, .65],
                resolution=[640, 362], fov_y_deg=58.7)
    mount = X.mount_of(view)
    R = mount[1]
    assert np.allclose(R.T@R, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1.)
    target = np.array([-.5, -.13, .17])
    cams = X.view_cameras(target, roll_deg=90.)
    for pos, Rc in cams:
        wp, wq = X.wrist_for_camera(pos, Rc, mount)
        p2, R2 = X.camera_from_wrist(wp, wq, mount)
        assert np.allclose(p2, pos, atol=1e-9) and np.allclose(R2, Rc, atol=1e-9)
        assert np.allclose(Rc[:, 2], X.unit(target-pos))          # every view looks at the nominal point
    assert np.linalg.norm(cams[0][0]-cams[1][0]) > .1              # real baseline, not along one ray
    K = X.intrinsics(view['resolution'], view['fov_y_deg'])
    centre, rad = target+np.array([.03, -.02, -.01]), .03            # the object is NOT at the nominal point
    rays = []
    for pos, Rc in cams:
        W, Hh = view['resolution']
        u, v = np.meshgrid(np.arange(W)+.5, np.arange(Hh)+.5)
        d = np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones_like(u)], -1)@Rc.T
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        oc = centre-pos
        t = d@oc
        mask = np.linalg.norm(oc-t[..., None]*d, axis=-1) < rad      # pixels whose ray hits the sphere
        c = X.mask_centroid(mask)
        assert np.linalg.norm(c-X.project(K, pos, Rc, centre[None])[0]) < 1.5
        rays.append(X.pixel_ray(K, pos, Rc, c))
    est, gap = X.triangulate(rays)
    assert np.linalg.norm(est-centre) < .002 and gap < .002
    pl = X.placements('014_lemon', 8)
    assert len(pl) == 8 and all(abs(s) <= X.SHIFT_M for p in pl for s in p['shift_xy'])
    assert pl == X.placements('014_lemon', 8)
    seg = np.array([[0, 3, 4], [5, 3, 0]])
    m = X.object_mask(seg, {0: -1, 3: (7, 9), 4: (7, 10), 5: (2, 1)}, 7)
    assert m.tolist() == [[False, True, True], [False, True, False]]
    rows = [dict(object='a', centroid=dict(err_mm=3., err_xy_mm=2., err_z_mm=1.), box=dict(err_mm=6., err_xy_mm=5., err_z_mm=1.)),
            dict(object='a', error='unseen')]
    s = X.summarize(rows)
    assert s['a']['centroid']['pass_rate'] == .5 and s['a']['box']['pass_rate'] == 0. and s['ALL']['seen'] == 1


def test_stereo_loc_mask_png_round_trip(tmp_path):
    """Task X2: masks saved as 1-bit png come back unchanged."""
    import numpy as np
    from PIL import Image
    from risk_mvp.frontend import stereo_loc as X
    m = np.zeros((362, 640), bool)
    m[100:150, 200:260] = True
    X.save_mask(tmp_path/'m.png', m)
    assert (np.asarray(Image.open(tmp_path/'m.png')).astype(bool) == m).all()


def test_stereo_loc_x3_carve_finds_height_of_a_sphere_on_the_table():
    """Task X3: views H (straight down + low side) carve a sphere standing on the table; its centre and height."""
    import numpy as np
    from risk_mvp.frontend import stereo_loc as X
    res, K = (640, 362), X.intrinsics((640, 362), 58.7)
    table = .2
    centre, rad = np.array([-.48, -.15, table+.03]), .03
    views, rays = [], []
    for pos, Rc in X.view_cameras(np.array([-.5, -.1333, table+X.NOMINAL_LIFT_M]), views=X.VIEW_SETS['H']):
        u, v = np.meshgrid(np.arange(res[0])+.5, np.arange(res[1])+.5)
        d = np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones_like(u)], -1)@Rc.T
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        oc = centre-pos
        mask = np.linalg.norm(oc-(d@oc)[..., None]*d, axis=-1) < rad
        views.append((pos, Rc, mask))
        rays.append(X.pixel_ray(K, pos, Rc, X.mask_centroid(mask)))
    tri, _ = X.triangulate(rays)
    est, shape = X.hull_centre(tri, X.carve(views, K, res, table, tri[:2]), table)
    assert np.linalg.norm(est-centre) < .003
    assert abs(shape['height_m']-2*rad) < .005
    assert X.hull_centre(tri, np.zeros((0, 3)), table) == (None, None)


def test_stereo_loc_x4_located_centre_replaces_the_measured_one(tmp_path):
    """Task X4: the patched observe reports the located centre; world surface points (points + centre) are unchanged."""
    import json
    import numpy as np
    from risk_mvp.frontend import api
    from risk_mvp.frontend import stereo_loc as X
    true_c = np.array([-.5, -.13, .23])
    est = true_c+np.array([.004, -.002, .003])
    (tmp_path/'estimates.json').write_text(json.dumps({'014_lemon': dict(layouts={'0': dict(
        layout=0, nominal_centre=true_c.tolist(), est=est.tolist())})}))
    real = api.observe
    try:
        hull = np.random.default_rng(0).normal(0, .02, (50, 3))
        o0 = real(true_c, hull, np.random.default_rng(1))
        rep = X.install_located_centres(tmp_path/'estimates.json')
        o1 = api.observe(true_c, hull, np.random.default_rng(1))
        assert np.allclose(o1['center'], est)
        assert np.allclose(o1['points']+o1['center'], o0['points']+o0['center'])
        assert rep['located'] == 1
        try:
            api.observe(true_c+.1, hull, np.random.default_rng(1))
            assert False
        except KeyError:
            pass
    finally:
        api.observe = real


def test_stereo_loc_uses_the_calibrated_wrist_intrinsics():
    """2026-12-11 calibration: the wrist view's K is the calibrated one (640x480, off-centre principal point)."""
    import sys
    import numpy as np
    from risk_mvp.frontend import stereo_loc as X
    sys.path.insert(0, str(X.ROOT/'ur7e_xhand_sim'))
    from cameras import load_camera_views
    v = load_camera_views()[0]['wrist']
    K = X.K_of(v)
    assert v['resolution'] == [640, 480]
    assert np.allclose(K, v['intrinsics']) and abs(K[0, 2]-320) > 1
    assert np.allclose(X.K_of(dict(resolution=[640, 362], fov_y_deg=58.7)), X.intrinsics((640, 362), 58.7))


def test_new_objects_sheets_lists_32_and_writes_what_vlm_query_reads(tmp_path):
    """Task censor-A1: 32 new objects; rigid ones get 5 regions (default partition), deformable ones one region and
    a hint; the summary entry has what vlm_query.py reads (regions.centroid, views.plain.regions_seen)."""
    import trimesh
    from risk_mvp.frontend import new_objects_sheets as NS
    objs = NS.new_objects()
    assert len(objs) == 32 and {o['group'] for o in objs} >= {NS.SOFT_GROUP}
    hints = NS.soft_hints(objs)
    assert len(hints) == 8 and '_default' not in hints
    box = trimesh.creation.box(extents=[.06, .04, .1])
    box.apply_translation([0, 0, .05])                      # bottom at z = 0, as the new models
    rigid = next(o for o in objs if o['group'] != NS.SOFT_GROUP)
    hull, part, info = NS.regions_of(rigid, box)
    assert part.k == 5 and info['k'] == 5 and abs(hull.bounds.mean(0)).max() < 1e-6
    rec = NS.summary_entry(rigid, part, {0, 2}, .5, 1., 'x.png')
    assert len(rec['regions']['centroid']) == 5 and rec['views']['plain']['regions_seen'] == [0, 2] and rec['ok']
    soft = next(o for o in objs if o['group'] == NS.SOFT_GROUP)
    assert NS.regions_of(soft, box)[1] is None
    rec = NS.summary_entry(soft, None, {0}, 4., None, 'y.png')
    assert rec['regions']['centroid'] == [[0., 0., 0.]] and not rec['ok']


def test_x5_splits_masses_install_and_report(tmp_path, monkeypatch):
    """Task grasp-X5: the 48-object split in sim ids (old breads -> _rigid), masses from the review in any of its
    shapes, the new objects registered, harness.SPLITS and the carve box replaced, and the old / new report."""
    from risk_mvp import objects as O
    from risk_mvp.frontend import x5, stereo_loc as S
    sp = x5.splits48()
    assert len(sp['train']) == 32 and len(sp['holdout']) == 16 and 'bread_sesame_ring_rigid' in sp['holdout']
    assert sum(o.startswith('new_') for o in sp['train']+sp['holdout']) == 32
    ids = x5.new_ids(x5.readiness())
    for shape in ({'objects': [dict(id=o, mass_g=dict(value=100.)) for o in ids]},
                  [dict(id=o, mass_g=100.) for o in ids], {o: dict(mass_g=dict(value=100.)) for o in ids}):
        (tmp_path/'r.json').write_text(json.dumps(shape))
        assert x5.review_masses(tmp_path/'r.json') == {o: 100. for o in ids}
    (tmp_path/'r.json').write_text(json.dumps([dict(id=o, mass_g=dict(value=None)) for o in ids]))
    with pytest.raises(SystemExit):
        x5.register(x5.review_masses(tmp_path/'r.json'))
    (tmp_path/'r.json').write_text(json.dumps({o: dict(mass_g=dict(value=120.)) for o in ids}))
    old = dict(train=H.SPLITS['train'], holdout=H.SPLITS['holdout']), S.OBJECTS, S.CARVE_XY_M, S.CARVE_TOP_M
    try:
        x5.install(tmp_path/'r.json')
        assert H.SPLITS['train'] == tuple(sp['train']) and S.CARVE_XY_M == .13 and S.CARVE_TOP_M == .22
        assert abs(O.CATALOG['new_01']['mass_kg']-.12) < 1e-9 and H.threshold_range('new_25') == O.CATEGORIES['bread']
        assert len(H.layouts('new_07', 3, 7)) == 3
    finally:
        H.SPLITS.update(old[0])
        S.OBJECTS, S.CARVE_XY_M, S.CARVE_TOP_M = old[1:]
        for o in ids:
            O.CATALOG.pop(o, None)
    for pol, held in (('privileged', (1, 1, 0, 1)), ('located', (1, 0, 0, 1))):
        recs = [dict(object=o, layout=i, held=bool(h), final='held' if h else 'lost_lift')
                for i, (o, h) in enumerate(zip(('teacup', 'teacup', 'new_01', 'new_01'), held))]
        (tmp_path/f'{pol}_train').mkdir()
        (tmp_path/f'{pol}_train'/'results.json').write_text(json.dumps(dict(records=recs)))
    r = x5.report(tmp_path)
    t = {row['objects']: row for row in r['table']}
    assert t['old 16']['privileged'] == 1 and t['old 16']['located'] == .5 and t['new 32']['located'] == .5
    assert t['all 48']['n'] == 4 and r['objects']['new_01']['outcomes'] == {'lost_lift': 1, 'held': 1}


def test_stereo_loc_carve_box_follows_the_module_constants(monkeypatch):
    from risk_mvp.frontend import stereo_loc as S
    K = np.array([[300., 0, 160], [0, 300., 120], [0, 0, 1]])
    view = (np.array([0., 0., 1.]), np.diag([1., -1., -1.]), np.ones((240, 320), bool))
    n_small = len(S.carve([view], K, (320, 240), 0., (0., 0.)))
    monkeypatch.setattr(S, 'CARVE_XY_M', .13)
    monkeypatch.setattr(S, 'CARVE_TOP_M', .22)
    assert len(S.carve([view], K, (320, 240), 0., (0., 0.))) > n_small


def test_x5_table_splits_runs_into_old_and_new(tmp_path):
    from risk_mvp.frontend import x5
    for label, held in (('a', (1, 0, 1, 1)), ('b', (0, 0, 1, 0))):
        recs = [dict(object=o, layout=i, held=bool(h), final='held' if h else 'pre_touch')
                for i, (o, h) in enumerate(zip(('teacup', 'teacup', 'new_10', 'new_10'), held))]
        (tmp_path/label).mkdir()
        (tmp_path/label/'results.json').write_text(json.dumps(dict(records=recs, split='train', seed=7, hold_k=8.,
                                                                  objects=['teacup', 'new_10'])))
    t = x5.table([('a', tmp_path/'a'), ('b', tmp_path/'b')])
    cell = {(r['policy'], r['objects']): r['held'] for r in t['table']}
    assert cell[('a', 'old 16')] == .5 and cell[('b', 'new 32')] == .5 and cell[('a', 'all 48')] == .75
    assert t['objects']['new_10']['b_outcomes'] == {'held': 1, 'pre_touch': 1}


def test_aperture_plan_field_posture_and_close_time():
    """Task grasp-Z: aperture defaults to 0 (the template's open hand, no extra close time), is checked to [0, 1], and
    the episode's open posture is the library's."""
    from risk_mvp.grasp import episode as EP, library as L
    base = dict(finger_set='tripod', offset=[0, 0, .1], quat=[1, 0, 0, 0])
    p, err = api.validate(base)
    assert err is None and p['aperture'] == 0.
    assert api.validate(dict(base, aperture=.6))[0]['aperture'] == .6
    for bad in (-.1, 1.2, 'wide', float('nan')):
        assert api.validate(dict(base, aperture=bad))[0] is None
    for fs in L.FINGER_SETS:
        o = np.asarray(L.template(fs)['open_hand_rad'])
        assert np.allclose(L.open_posture(fs, 0.), o)
        w = L.open_posture(fs, 1.)
        assert np.isclose(w[0], o[0]) and np.isclose(w[1], EP.WIDE_THUMB_ROTA1) and np.allclose(w[2:], 0)
        assert np.allclose(L.open_posture(fs, np.array([0., .5]))[1], (o+w)/2)
        assert EP.extra_close_ticks(o, np.stack([o, o])) == 0
        assert EP.extra_close_ticks(o, np.stack([o, w])) == 60      # thumb rota 1: 0.1 -> -0.3 rad at 0.4 rad/s
    assert H.plan_json(dict(p, aperture=.25))['aperture'] == .25


def test_one_codex_model_everywhere(tmp_path):
    """astra_model.py is the only place the model is set: codex_agent.sh and the Astra scripts' defaults follow it."""
    import os
    import subprocess
    from risk_mvp import astra_model as M
    fake = tmp_path/'codex'
    fake.write_text('#!/bin/sh\necho "$@"\n')
    fake.chmod(0o755)
    out = subprocess.run(['bash', str(ROOT/'risk_mvp/codex_agent.sh'), 'go'], capture_output=True, text=True,
                         env=dict(os.environ, PATH=f'{tmp_path}:{os.environ["PATH"]}'), check=True).stdout
    assert f'exec --model {M.MODEL} -c model_reasoning_effort="{M.EFFORT}" go' in out
    for p in ('risk_mvp/vlm_query.py', 'risk_mvp/grasp/vlm_select.py', 'risk_mvp/frontend/astra_props.py'):
        src = (ROOT/p).read_text()
        assert "default=ASTRA_MODEL" in src and "default=ASTRA_EFFORT" in src and 'default=None)' not in src.split(
            "'--model'")[1][:40]
