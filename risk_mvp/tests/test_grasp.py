"""risk_mvp/grasp (CPU parts): primitive poses, outcomes, the geometry baseline, Astra answer parsing, evaluation."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.grasp import library as L  # noqa: E402


def box(a, b, c):
    return np.array([[x, y, z] for x in (-a/2, a/2) for y in (-b/2, b/2) for z in (-c/2, c/2)])


def qmat(q):
    w, x, y, z = np.asarray(q)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def test_template_primitive_is_the_pregrasp_search_pose():
    """tripod_y0_t0_M on an unrotated object = pregrasp_search: palm offset + (half_x - 22.5 mm) along x."""
    v = box(.056, .040, .041)
    for fs in L.FINGER_SETS:
        spec = L.template(fs)
        pose = L.palm_pose(L.Primitive(fs, 0, 0, 'M'), v)
        expect = np.asarray(spec['palm_offset_m'])+np.array([.028-L.TEMPLATE_HALF_X, 0, 0])
        np.testing.assert_allclose(pose['offset'], expect, atol=1e-12)
        q = np.asarray(spec['palm_quaternion_wxyz'])
        np.testing.assert_allclose(pose['quat'], q/np.linalg.norm(q), atol=1e-12)


def test_yaw_turns_the_whole_pose_and_uses_the_width_along_the_new_axis():
    v = box(.056, .040, .041)
    spec = L.template('tripod')
    pose = L.palm_pose(L.Primitive('tripod', 90, 0, 'M'), v)
    base = np.asarray(spec['palm_offset_m'])+np.array([.020-L.TEMPLATE_HALF_X, 0, 0])
    np.testing.assert_allclose(pose['offset'], L.yaw_mat(90)@base, atol=1e-12)
    np.testing.assert_allclose(qmat(pose['quat']), L.yaw_mat(90)@qmat(spec['palm_quaternion_wxyz']), atol=1e-12)
    np.testing.assert_allclose(pose['axis'], [0, 1, 0], atol=1e-12)
    assert pose['half_width'] == pytest.approx(.020)


def test_tilt_rolls_about_the_grasp_axis():
    v = box(.045, .045, .045)
    p0 = L.palm_pose(L.Primitive('tripod', 0, 0, 'M'), v)['offset']
    p1 = L.palm_pose(L.Primitive('tripod', 0, 20, 'M'), v)
    assert p1['offset'][0] == pytest.approx(p0[0])                                  # along the axis: unchanged
    assert np.linalg.norm(p1['offset'][1:]) == pytest.approx(np.linalg.norm(p0[1:]))  # distance to the axis kept
    assert p1['offset'][1] < p0[1]                                                  # + tilt: wrist toward -y ...
    np.testing.assert_allclose(p1['side'], [0, -1, 0], atol=1e-12)                  # ... as `side` says


def test_height_levels_and_jitter():
    v = box(.04, .04, .08)
    m = L.palm_pose(L.Primitive('pinch', 45, 0, 'M'), v)['offset']
    lo = L.palm_pose(L.Primitive('pinch', 45, 0, 'L'), v)['offset']
    assert m[2]-lo[2] == pytest.approx(L.HEIGHT_FRAC*.08)
    J = L.jitter_world(L.Primitive('pinch', 90, 0, 'M'))
    np.testing.assert_allclose(J[1], [0, .005, 0], atol=1e-12)
    np.testing.assert_allclose(J[3], [0, 0, .005], atol=1e-12)


def test_placement_yaw_changes_the_support_width():
    v = box(.08, .03, .03)
    assert L.support_half_width(L.world_verts(v, 0), [1, 0, 0]) == pytest.approx(.04)
    assert L.support_half_width(L.world_verts(v, 90), [1, 0, 0]) == pytest.approx(.015)


def test_primitive_ids_round_trip():
    lib = L.library()
    assert len(lib) == 3*4*3*3 and len({p.id for p in lib}) == len(lib)
    for p in lib:
        assert L.parse_pid(p.id) == p
    assert L.pid('pinch', -45, -20, 'L') == 'pinch_ym45_tm20_L'


def _row(**kw):
    r = dict(success=False, pre_touch=False, lift_m=.05, drift_mm=1., rot_deg=1., first_loss=(None, None),
             ik_err_pre=0., ik_err_align=0., table_N_before_close=0.)
    r.update(kw)
    return r


def test_outcome_names_the_first_reason():
    assert L.outcome(_row(success=True)) == 'success'
    assert L.outcome(_row(ik_err_align=.05, pre_touch=True)) == 'ik_unreachable'
    assert L.outcome(_row(table_N_before_close=3., pre_touch=True)) == 'table'
    assert L.outcome(_row(pre_touch=True)) == 'pre_touch'
    assert L.outcome(_row(first_loss=('thumb', 'never touched'))) == 'never_touched'
    assert L.outcome(_row(first_loss=('index', 'lost during close'))) == 'lost_close'
    assert L.outcome(_row(first_loss=('index', 'lost during lift'))) == 'lost_lift'
    assert L.outcome(_row(first_loss=('index', 'lost during hold'))) == 'lost_hold'
    assert L.outcome(_row(lift_m=.01)) == 'no_lift'
    assert L.outcome(_row(drift_mm=5.)) == 'slip'
    assert L.outcome(_row(rot_deg=20.)) == 'rotate'


def test_geometry_baseline_grasps_across_the_narrowest_width():
    lib = L.library()
    narrow_y = L.geometry_features(box(.06, .03, .04))           # 30 mm along y (yaw 90): pinch across y
    assert L.heuristic_rank(narrow_y, lib)[0] == 'pinch_y90_t0_M'
    mid = L.geometry_features(box(.05, .06, .04))
    assert L.heuristic_rank(mid, lib)[0] == 'tripod_y0_t0_M'
    assert len(L.heuristic_rank(mid, lib)) == len(lib)


def test_sweep_plan_matches_the_old_grid():
    from risk_mvp.grasp.sweep import plan
    from risk_mvp.pregrasp_search import grid
    v = box(.0335, .0335, .0335)
    rows = plan([L.Primitive('tripod', 0, 0, 'M')], v, 'old')
    spec = L.template('tripod')
    base = np.asarray(spec['palm_offset_m'])+np.array([.0335/2-L.TEMPLATE_HALF_X, 0, 0])
    np.testing.assert_allclose(np.array([r[2] for r in rows]), base+grid(), atol=1e-12)
    rows = plan(L.library(['tripod']), v, L.JITTER)
    assert len(rows) == 36*len(L.JITTER)


# ---------------------------------------------------------------- Astra answers and pictures
AXES = L.describe(L.library())


def test_parse_choices_maps_letters_and_drops_bad_or_repeated_entries():
    from risk_mvp.grasp.vlm_select import parse_choices
    ans = {'object': 'egg', 'choices': [
        dict(finger_set='pinch', direction='D', tilt='+', height='L', confidence=.8, reason='narrow'),
        dict(finger_set='pinch', direction='D', tilt='+', height='L', confidence=.5, reason='again'),
        dict(finger_set='claw', direction='A', tilt='0', height='M', confidence=.5, reason='?'),
        dict(finger_set='tripod', direction='a', tilt='-', height='M', confidence=.4, reason='ok')]}
    text = 'Here you go:\n```json\n'+json.dumps(ans)+'\n```'
    assert parse_choices(text, AXES) == ['pinch_y90_t20_L', 'tripod_ym45_tm20_M']


def test_schema_and_prompt_list_the_library():
    from risk_mvp.grasp.vlm_select import prompt, schema
    s = schema(AXES)
    item = s['properties']['choices']['items']['properties']
    assert item['direction']['enum'] == ['A', 'B', 'C', 'D'] and item['tilt']['enum'] == ['-', '0', '+']
    feats = L.geometry_features(box(.05, .04, .03))
    t = prompt(AXES, feats)
    assert 'A: 50 mm' not in t and 'B: 50 mm' in t and 'height 30 mm' in t   # B = yaw 0 = x
    assert 'Measured' not in prompt(AXES)


def test_diagram_and_sheet_render():
    from PIL import Image
    from risk_mvp.grasp.vlm_select import diagram, hull2d, sheet
    h = hull2d(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [.5, .5]]))
    assert len(h) == 4
    d = diagram(L.world_verts(box(.06, .03, .04), 30), AXES, 'test')
    s = sheet(d, Image.new('RGB', (800, 600), (200, 200, 200)))
    assert s.height == d.height and s.width > d.width


# ---------------------------------------------------------------- evaluation
def _gt():
    pids = [p.id for p in L.library()]
    gt = {}
    rng = np.random.default_rng(0)
    for oid, grp in [('012_strawberry', 'local'), ('015_peach', 'local'), ('018_plum', 'local'), ('egg_lying', 'hard')]:
        rates = {k: float(rng.choice([0, .2, 1.])) for k in pids}
        rates['tripod_y0_t0_M'] = 0.
        gt[f'{oid}@0'] = dict(object=oid, placement=0, group=grp, rates=rates, outcomes={},
                              features=L.geometry_features(box(.05, .04, .04)))
    return gt


def test_evaluate_scores_methods():
    from risk_mvp.grasp.eval import borda, evaluate
    gt = _gt()
    best = {c: max(v['rates'], key=v['rates'].get) for c, v in gt.items()}
    choices = {c: {'dims': [[best[c]], [best[c], 'tripod_y0_t0_M'], []]} for c in gt}
    res, ranks = evaluate(gt, choices)
    agg = res['aggregate']
    assert agg['oracle']['all']['top1'] == pytest.approx(1.)
    assert agg['fixed']['all']['top1'] == pytest.approx(0.)
    assert agg['astra_dims']['all']['top1'] == pytest.approx(2/3)        # the empty answer counts as a failure
    assert agg['astra_dims']['all']['empty_answers'] == len(gt)
    assert agg['astra_dims_vote']['all']['top1'] == pytest.approx(1.)
    v = np.array(list(gt['018_plum@0']['rates'].values()))
    assert res['per_case']['random']['018_plum@0']['top1'] == pytest.approx(v.mean())
    assert 'egg_lying' in agg['oracle'] and agg['oracle']['test']['n_cases'] == 2
    # frequent ranks by the TRAIN objects other than the case's own
    assert ranks['frequent']['012_strawberry@0'][0][0] == max(gt['015_peach@0']['rates'], key=lambda k: gt['015_peach@0']['rates'][k])
    assert borda([['a', 'b'], ['b']], ['a', 'b', 'c']) == ['b', 'a']


def test_eval_plots(tmp_path):
    from risk_mvp.grasp import eval as E
    gt = _gt()
    res, ranks = E.evaluate(gt, None)
    E.plot_gt_map(gt, ranks, res['library'], tmp_path/'gt.png')
    E.plot_topk(res['aggregate'], tmp_path/'topk.png')
    E.plot_regret(gt, res['per_case'], tmp_path/'regret.png')
    E.plot_width(gt, tmp_path/'width.png')
    assert all((tmp_path/f).stat().st_size > 1000 for f in ('gt.png', 'topk.png', 'regret.png', 'width.png'))


def test_regress_compare():
    from risk_mvp.grasp.regress import compare
    old = dict(envs=[dict(offset_m=[.0, .01, -.015], success=True, lift_m=.05, drift_mm=1.),
                     dict(offset_m=[.0075, 0, 0], success=False, lift_m=.0, drift_mm=0.)])
    new = [dict(prim='tripod_y0_t0_M', jitter_m=[0., .01, -.015], success=True, lift_m=.0502, drift_mm=1.1),
           dict(prim='tripod_y0_t0_M', jitter_m=[.0075, 0., 0.], success=False, lift_m=.0, drift_mm=0.)]
    r = compare(old, new)
    assert r['passed'] and r['agreement'] == 1. and r['unmatched'] == 0
    new[1]['success'] = True
    assert compare(old, new)['agreement'] == .5 and not compare(old, new)['passed']


def test_only_the_wrap_closes_extra_fingers_late():
    """Task B fix: ring/little finger of the wrap wait for the touch; pinch and tripod run as in task A."""
    sys.path.insert(0, str(ROOT/'ur7e_xhand_sim'))
    from build_assets import ARM_JOINTS, HAND_JOINTS
    from risk_mvp.force_ctrl import FINGER_JOINTS
    from risk_mvp.grasp.episode import split_others
    names = ARM_JOINTS+HAND_JOINTS
    for fs, expect in (('pinch', []), ('tripod', []), ('wrap', ['right_hand_ring_joint1', 'right_hand_ring_joint2',
                                                                 'right_hand_pinky_joint1', 'right_hand_pinky_joint2'])):
        spec = L.template(fs)
        driven = {names.index(j) for f in L.FINGER_SETS[fs]['fingers'] for j in FINGER_JOINTS[f]}
        others = [k for k in range(6, 18) if k not in driven]
        aux, now = split_others(names, others, np.asarray(spec['open_hand_rad']), np.asarray(spec['closed_hand_rad']))
        assert [names[k] for k in aux] == expect
        assert sorted(aux+now) == others


def test_load_gt_recomputes_rates_from_rows_under_either_criterion(tmp_path):
    from risk_mvp.grasp.eval import load_gt
    gt = {'012_strawberry@0': dict(object='012_strawberry', placement=0, group='local', rates={'tripod_y0_t0_M': 0.},
                                   outcomes={}, features={})}
    (tmp_path/'gt.json').write_text(json.dumps(gt))
    base = dict(prim='tripod_y0_t0_M', placement=0, pre_touch=False, hold_contact_frac=dict(thumb=1., index=1.))
    rows = [dict(base, success=False, lift_m=.05), dict(base, success=True, lift_m=.05),
            dict(base, success=False, lift_m=.01)]
    (tmp_path/'012_strawberry.json').write_text(json.dumps(dict(object='012_strawberry', rows=rows)))
    assert load_gt(tmp_path, 'held')['012_strawberry@0']['rates']['tripod_y0_t0_M'] == pytest.approx(2/3)
    assert load_gt(tmp_path, 'strict')['012_strawberry@0']['rates']['tripod_y0_t0_M'] == pytest.approx(1/3)


def test_experience_text_uses_only_training_objects():
    from risk_mvp.grasp.vlm_select import experience_text, prompt
    gt = _gt()
    t = experience_text(gt, ['012_strawberry', '015_peach'])
    assert 'strawberry' in t and 'peach' in t and 'plum' not in t and 'egg' not in t
    assert 'finger set (tilt 0, height M): pinch:' in t
    p = prompt(AXES, L.geometry_features(box(.05, .04, .03)), t)
    assert p.index('EXPERIENCE') < p.index('Measured') < p.index('Choose from')
    with pytest.raises(ValueError):
        experience_text(gt, ['no_such_object'])


def test_merge_cases_replaces_only_the_rerun_primitives():
    from risk_mvp.grasp.sweep import merge_cases
    gt = {'a@0': dict(object='a', features={'h': 1}, rates={'tripod_y0_t0_M': .2, 'wrap_y0_t0_M': .0},
                      outcomes={'wrap_y0_t0_M': {'never_touched': 5}}, n_jitter={})}
    merge_cases(gt, {'a@0': dict(object='a', features={'h': 1}, rates={'wrap_y0_t0_M': .6},
                                 rates_held={'wrap_y0_t0_M': .8}, outcomes={'wrap_y0_t0_M': {'success': 3}},
                                 n_jitter={'wrap_y0_t0_M': 5}),
                     'b@0': dict(object='b', rates={})})
    assert gt['a@0']['rates'] == {'tripod_y0_t0_M': .2, 'wrap_y0_t0_M': .6}
    assert gt['a@0']['rates_held'] == {'wrap_y0_t0_M': .8} and 'b@0' in gt


def test_exp2_adds_directions_and_top_grasps():
    from risk_mvp.grasp.vlm_select import experience_text
    gt = _gt()
    t1, t2 = experience_text(gt, ['012_strawberry', '015_peach']), experience_text(gt, ['012_strawberry', '015_peach'],
                                                                                 detailed=True)
    assert 'direction (the letters' not in t1 and 'five grasps' not in t1
    assert 'A: ' in t2 and 'D: ' in t2 and t2.count('direction ') >= 6
