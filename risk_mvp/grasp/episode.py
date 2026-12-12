"""One batched grasp episode with a per-env palm pose and one finger set (5090, Genesis).

The same episode as risk_mvp/pregrasp_search.run_episode (same phases, ticks, close/ramp logic, success
criterion), generalised in three ways and nothing else:
  - every env has its own wrist target relative to the object centre and its own wrist orientation (the grasp
    library's primitives x jitter), instead of one template orientation plus per-env offsets;
  - the fingers under force control are the finger set's (pinch: thumb + index; tripod and wrap: thumb, index,
    middle; every other hand joint goes to the template's closed posture at the start of the close, as before);
  - extra records: the robot-table force just before closing (named failure 'table'), the contact regions;
  - (task 2026-12-05-B) fingers that are not force-controlled and that the template flexes further when closing
    (closed - open > AUX_MIN_RAD: only the wrap template's ring and little finger) wait in the open posture until
    every force-controlled finger touches, then close at AUX_SPEED_RAD_S. They used to jump to the closed posture
    at the start of the close, and in 2117 of 2550 failed wraps of task A the thumb never reached the object or
    lost it while closing. Joints that stay or open (the pinch's middle finger, the thumb rotation, the index
    abduction) still go to the closed posture at once, so pinch and tripod run exactly as before.
  - (frontend experiment, risk_mvp/frontend/) optional per-env layout and approach: placement yaw and object centre
    per env, the pre-grasp point relative to the wrist target (default 12 cm straight above, as before), per-env
    force targets, a hook called right after the reset (per-env friction and mass) and the object's displacement
    before the close (approach_shift_mm). With the defaults the episode is exactly the one above.
  - (end-to-end, task grasp-H) optional on_tick(c, phase, all_touch_tick) hook, called on every force-controlled
    tick (close, lift, hold) after the contacts are read and before the finger goals are computed: it may change
    the per-env force targets in place (the force module) and judge damage from the contact forces.
  - (task grasp-Z) optional per-env hand aperture (library.open_posture): the hand opens wider during the approach,
    and the close phase is lengthened by the time the slowest joint needs, at the close speed, to come back to the
    template's open posture (only when some env opens wider). With every aperture 0 the episode is exactly as before.
pregrasp_search.run_episode itself is not touched; grasp/regress.py checks that the two give the same result on
the template pose.
"""
from __future__ import annotations

import numpy as np

PHASE_TICKS = dict(settle=10, approach=120, descend=60, correct=30, close=120, lift=60, hold=120)
TOUCH_N, RAMP_TICKS = .2, 20
AUX_MIN_RAD, AUX_SPEED_RAD_S = .05, .4
ALL_FINGERS = ('thumb', 'index', 'middle')
WIDE_THUMB_ROTA1 = -.3            # library.WIDE_OPEN['thumb_rota1'] (kept here so the episode needs no library import)
CLOSE_SPEED_RAD_S = .4            # force_ctrl.PIGains.close_speed_rad_s
CONTROL_HZ = 60


def extra_close_ticks(open_h, open_e) -> int:
    """Control ticks the close phase gets on top of PHASE_TICKS['close'] for hands opened wider than the template:
    the largest joint deficit (template open - this open, rad) over the close speed. 0 when no env opens wider."""
    deficit = float(np.max(np.asarray(open_h)[None]-np.atleast_2d(open_e), initial=0.))
    return int(np.ceil(deficit/CLOSE_SPEED_RAD_S*CONTROL_HZ-1e-9)) if deficit > 1e-9 else 0


FLEX_JOINTS = {'right_hand_thumb_rota_joint1', 'right_hand_thumb_rota_joint2', 'right_hand_index_joint1',
               'right_hand_index_joint2', 'right_hand_mid_joint1', 'right_hand_mid_joint2', 'right_hand_ring_joint1',
               'right_hand_ring_joint2', 'right_hand_pinky_joint1', 'right_hand_pinky_joint2'}


def split_others(names, others, open_h, closed_h):
    """Joints (indices into names, hand from 6) not under force control -> (aux: flexion joints the template closes
    further, moved once every force-controlled finger touches; now: set to the closed posture at the close start)."""
    aux = [k for k in others if names[k] in FLEX_JOINTS and closed_h[k-6]-open_h[k-6] > AUX_MIN_RAD]
    return aux, [k for k in others if k not in aux]


def _cpu(x):
    return x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)


def run_grasp_episode(sc, spec: dict, rel_offsets: np.ndarray, quats: np.ndarray, fingers=ALL_FINGERS,
                      targets: dict = None, placement_yaw_deg=0., on_phase_end=None, centers=None,
                      approach=None, after_reset=None, on_tick=None, apertures=None):
    """Run every env of `sc` (risk_mvp.scene.GraspScene) once.
    spec: the finger set's template (open/closed hand, grip gain). rel_offsets (E,3): wrist target relative to the
    object centre; quats (E,4) wxyz wrist orientation. targets: finger -> normal force (N), a number or (E,).
    placement_yaw_deg: a number or (E,); centers (E,3): object centres (default: the demo position);
    approach (E,3): pre-grasp point minus wrist target (default 12 cm up); after_reset(sc): called after the reset.
    on_tick(c, phase, all_touch_tick): see the module docstring; targets must then be (E,) arrays it can edit.
    apertures (E,): hand opening per env, 0..1 (default 0: the template's open hand).
    Returns (rows, log)."""
    from risk_mvp.force_ctrl import BatchForceController, FINGER_JOINTS
    from risk_mvp.scene import quat_to_mat
    E = sc.E
    fingers = tuple(fingers)
    targets = dict(targets or {})
    open_h, closed_h = np.asarray(spec['open_hand_rad']), np.asarray(spec['closed_hand_rad'])
    ap = np.zeros(E) if apertures is None else np.clip(np.broadcast_to(np.asarray(apertures, float), (E,)), 0., 1.)
    wide = np.zeros(12)
    wide[0], wide[1] = open_h[0], WIDE_THUMB_ROTA1
    open_e = open_h[None]+ap[:, None]*(wide-open_h)[None]          # (E, 12) open hand per env
    close_ticks = PHASE_TICKS['close']+extra_close_ticks(open_h, open_e)
    quat = np.asarray(quats, float).reshape(E, 4)
    yaw = np.broadcast_to(np.deg2rad(np.asarray(placement_yaw_deg, float)), (E,)).copy()
    sc.reset(center=None if centers is None else np.asarray(centers, float).reshape(E, 3), yaw=yaw)
    if after_reset is not None:
        after_reset(sc)
    sc.set_gains()
    center0, _ = sc.object_pose()
    align = center0+np.asarray(rel_offsets, float).reshape(E, 3)
    pre = align+(np.array([0, 0, .12]) if approach is None else np.asarray(approach, float).reshape(E, 3))
    log = dict(t=[], phase=[], **{f: [] for f in ALL_FINGERS})
    has_log = {f: [] for f in ALL_FINGERS}
    tick = [0]

    def record(c, phase):
        log['t'].append(tick[0]/60)
        log['phase'].append(phase)
        for f in ALL_FINGERS:
            log[f].append(c[f]['fn'].copy())
            has_log[f].append(c[f]['has'].copy())
        tick[0] += 1

    def step(tgt, phase, c=None):
        sc.step(tgt)
        record(c if c is not None else sc.finger_contacts(), phase)

    def move_arm(q_from, q_to, ticks, phase, hand_from=None, hand_to=None, hand_fn=None):
        for i in range(1, ticks+1):
            s = (i/ticks)**2*(3-2*i/ticks)
            c = None
            if hand_fn is not None:
                tgt, c = hand_fn()
            else:
                tgt = sc.target.copy()
                if hand_from is not None:
                    tgt[:, 6:] = hand_from+s*(hand_to-hand_from)
            tgt[:, :6] = q_from+s*(q_to-q_from)
            step(tgt, phase, c)
        if on_phase_end:
            on_phase_end(phase)

    for _ in range(PHASE_TICKS['settle']):
        step(sc.target, 'settle')
    q_pre, err_pre = sc.ik(pre, quat)
    move_arm(sc.q()[:, :6], q_pre, PHASE_TICKS['approach'], 'approach', np.zeros((E, 12)), open_e)
    q_al, err_al = sc.ik(align, quat)
    move_arm(q_pre, q_al, PHASE_TICKS['descend'], 'descend')
    for _ in range(10):
        step(sc.target, 'correct')
    w, _ = sc.wrist_pose()
    sag = align-w
    q_al2, _ = sc.ik(align+sag, quat)
    move_arm(q_al, q_al2, PHASE_TICKS['correct']-10, 'correct')
    c = sc.finger_contacts()
    pre_touch = np.any([c[f]['has'] for f in ALL_FINGERS], 0) | (c['other_robot_obj_N'] > .05)
    table_pre = c['table_robot_N'].copy()

    sc.set_gains(finger_gain=float(spec.get('grip_gain', 1.)), fingers=fingers)
    ctrl = {f: BatchForceController(E) for f in fingers}
    hand_names = sc.names[6:]
    driven = {6+hand_names.index(j) for f in fingers for j in FINGER_JOINTS[f]}
    others = [k for k in range(6, 18) if k not in driven]
    aux, now = split_others(sc.names, others, open_h, closed_h)
    sc.target[:, now] = closed_h[[k-6 for k in now]]
    aux_goal = closed_h[[k-6 for k in aux]]

    all_touch_tick = np.full(E, -1)
    tick_no = [0]
    phase_now = ['close']

    def hand_tick():
        c = sc.finger_contacts()
        J = sc.finger_jacobians()
        q = sc.q()
        tgt = sc.target.copy()
        touching = np.all([ctrl[f].in_contact | (c[f]['has'] & (c[f]['fn'] > .05)) for f in fingers], 0)
        newly = touching & (all_touch_tick < 0)
        all_touch_tick[newly] = tick_no[0]
        if on_tick is not None:
            on_tick(c, phase_now[0], all_touch_tick)
        ramp = np.where(all_touch_tick < 0, 0., np.clip((tick_no[0]-all_touch_tick)/RAMP_TICKS, 0, 1))
        tick_no[0] += 1
        for f in fingers:
            cols = sc.finger_cols[f]
            goal = TOUCH_N+ramp*(targets[f]-TOUCH_N)
            qt, _ = ctrl[f].step(goal, q[:, cols], sc.kp_env[:, cols], sc.effort[cols],
                                 sc.lower[cols], sc.upper[cols], J[f][0], J[f][1], c[f]['point'], c[f]['normal'],
                                 c[f]['fn'], c[f]['has'], np.tile(sc.upper[cols], (E, 1)))
            tgt[:, cols] = qt
        if aux:                                   # wrap: ring and little finger close once the others touch
            cur = sc.target[:, aux]
            step_ = AUX_SPEED_RAD_S/60
            moved = cur+np.clip(aux_goal-cur, -step_, step_)
            tgt[:, aux] = np.where((all_touch_tick >= 0)[:, None], moved, cur)
        return tgt, c

    obj_pre_close, _ = sc.object_pose()
    approach_shift = np.linalg.norm(obj_pre_close-center0, axis=1)
    for _ in range(close_ticks):
        tgt, c = hand_tick()
        step(tgt, 'close', c)
    if on_phase_end:
        on_phase_end('close')
    obj_before, _ = sc.object_pose()
    close_shift = np.linalg.norm(obj_before-obj_pre_close, axis=1)
    q_lift, _ = sc.ik(align+sag+np.array([0, 0, .05]), quat)
    phase_now[0] = 'lift'
    move_arm(sc.target[:, :6].copy(), q_lift, PHASE_TICKS['lift'], 'lift', hand_fn=hand_tick)
    hold, rel = [], []
    phase_now[0] = 'hold'
    for _ in range(PHASE_TICKS['hold']):
        tgt, c = hand_tick()
        step(tgt, 'hold', c)
        hold.append(c)
        p, R = sc.object_pose()
        wp, wq = sc.wrist_pose()
        Rw = quat_to_mat(wq)
        rel.append((np.einsum('eji,ej->ei', Rw, p-wp), np.einsum('eji,ejk->eik', Rw, R)))
    if on_phase_end:
        on_phase_end('hold')
    p_end, R_end = sc.object_pose()
    lift_h = p_end[:, 2]-obj_before[:, 2]
    drift = np.linalg.norm(rel[-1][0]-rel[0][0], axis=1)
    rot = np.degrees(np.arccos(np.clip((np.einsum('eij,eij->e', rel[-1][1], rel[0][1])-1)/2, -1, 1)))
    phases = np.array(log['phase'])
    H = {f: np.array(has_log[f]) for f in fingers}
    close_end = np.flatnonzero(phases == 'close')[-1]

    def first_loss(e):
        for f in fingers:
            if not H[f][close_end, e]:
                return f, ('never touched' if not H[f][:close_end+1, e].any() else 'lost during close')
        for t in range(close_end+1, len(phases)):
            for f in fingers:
                if not H[f][t, e]:
                    return f, f'lost during {phases[t]}'
        return None, None

    rows = []
    for e in range(E):
        fn = {f: float(np.mean([h[f]['fn'][e] for h in hold])) for f in fingers}
        touch = {f: float(np.mean([h[f]['has'][e] for h in hold])) for f in fingers}
        pts = {}
        for f in fingers:
            ws = [h[f]['point'][e] for h in hold if h[f]['has'][e]]
            if ws:
                pts[f] = (R_end[e].T@(np.mean(ws, 0)-p_end[e])).round(4).tolist()
        ok = bool(not pre_touch[e] and all(v > .95 for v in touch.values()) and lift_h[e] > .035
                  and drift[e] < .003 and rot[e] < 10.)
        rows.append(dict(env=e, rel_offset_m=np.asarray(rel_offsets[e]).round(5).tolist(), success=ok,
                         pre_touch=bool(pre_touch[e]), lift_m=float(lift_h[e]), drift_mm=float(drift[e]*1000),
                         rot_deg=float(rot[e]), hold_normal_N=fn, hold_contact_frac=touch, contact_obj_m=pts,
                         table_N_before_close=float(table_pre[e]),
                         table_robot_N=float(np.mean([h['table_robot_N'][e] for h in hold])),
                         palm_obj_N=float(np.mean([h['other_robot_obj_N'][e] for h in hold])),
                         ik_err_pre=float(np.linalg.norm(err_pre[e, :3])),
                         ik_err_align=float(np.linalg.norm(err_al[e, :3])),
                         sag_mm=(sag[e]*1000).round(2).tolist(), first_loss=first_loss(e),
                         close_shift_mm=float(close_shift[e]*1000),
                         approach_shift_mm=float(approach_shift[e]*1000),
                         all_touch_s=float(all_touch_tick[e]/60) if all_touch_tick[e] >= 0 else None))
    return rows, log
