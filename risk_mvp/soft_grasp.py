"""Soft-object grasp test (5090): force-controlled three-finger grasp and lift of an FEM ball, with a touch cue
a real robot can also measure.

soft_probe.py showed that Genesis FEM + SAP coupling works, that finger forces are readable and that envs
batch well (8 envs: 73 ms/step vs 62 ms for 1), but borrowing the rigid plum's joint pose left the index off
the ball and the squeeze popped it out. Here, as in the rigid pipeline (snapshot.py / episode.py):
  contact    per finger, from the SAP contact impulses on the FEM vertices (not the rigid contact list, which
             is empty for FEM): vertices pushed by the hand (floor contacts excluded) are given to the nearest
             finger; force = their summed force on the ball, point = force-weighted centroid, inward normal
             towards the ball centre -> the same dict as GraspScene.finger_contacts, so BatchForceController
             (force_ctrl.py) is reused unchanged
  phases     open (fingers opened by --open-rad from the snapshot pose) -> close: every finger closes until
             it touches (0.1 N), then holds a light touch -> preload: targets ramp to thumb 2F, index/middle F
             -> lift 3 cm -> hold
  touch cue  per finger, travel of the fingertip (forward kinematics) along its contact normal since first
             contact, minus the ball's own motion along it; stiffness = d force / d travel during the preload.
             A robot measures the same from joint angles and object pose
  damage     max principal compressive strain per element (rest shape vs now), weak cap vs the rest
A cap of elements around the index contact direction is softer (--weak-factor): if touch can find the weak
spot, the index should feel a lower stiffness than the middle finger on the same ball.

  python risk_mvp/soft_grasp.py --snapshot outputs/risk_mvp/snapshots/018_plum.json --out outputs/risk_mvp/soft_grasp
Writes summary.json, soft_grasp.png, frames_E*.png. Send back the console output, summary.json and the PNGs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'ur7e_xhand_sim'))

from risk_mvp.soft_probe import element_strain, to_np   # noqa: E402

FINGERS = ('thumb', 'index', 'middle')


class SoftScene:
    def __init__(self, a, E):
        import genesis as gs
        from build_assets import ARM_JOINTS, HAND_JOINTS, build
        from platform_asset import TABLE_TOP_Z
        from risk_mvp.force_ctrl import FINGER_JOINTS, FINGER_LINKS
        from risk_mvp.scene import BASE_FRICTION, KP, KV
        self.a, self.gs, self.E = a, gs, max(1, a.n_envs)
        self.snap = snap = json.loads(a.snapshot.read_text())
        model, _ = build()
        self.floor = TABLE_TOP_Z
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=a.dt, substeps=1),
            rigid_options=gs.options.RigidOptions(enable_self_collision=False, enable_joint_limit=True),
            fem_options=gs.options.FEMOptions(use_implicit_solver=True, floor_height=TABLE_TOP_Z),
            # FEM self-contact must stay on: rigid-FEM detection uses the surface AABB tree built only with it
            coupler_options=gs.options.SAPCouplerOptions(rigid_floor_contact_type='none', rigid_rigid_contact_type='none'),
            show_viewer=False)
        self.robot = scene.add_entity(gs.morphs.URDF(file=str(model), fixed=True, pos=(0, 0, .2), merge_fixed_links=True,
                                                     links_to_keep=['right_hand_link', 'tool0']),
                                      material=gs.materials.Rigid(friction=BASE_FRICTION))
        c0 = np.asarray(snap['obj_center'], float)
        self.center0 = np.array([c0[0]+a.ball_dx, c0[1]+a.ball_dy, TABLE_TOP_Z+a.radius+.0005])
        self.ball = scene.add_entity(gs.morphs.Sphere(radius=a.radius, pos=tuple(self.center0), maxvolume=a.maxvolume),
                                     material=gs.materials.FEM.Elastic(E=E, nu=a.nu, rho=a.rho, model='linear_corotated',
                                                                       friction_mu=a.mu))
        self.cams = [scene.add_camera(res=(480, 360), pos=tuple(self.center0+np.array(off)),
                                      lookat=tuple(self.center0+np.array(la)), fov=40, GUI=False)
                     for off, la in (((.20, -.30, .16), (0, 0, .0)), ((-.05, -.34, .06), (-.02, 0, .0)))]
        scene.build(n_envs=self.E) if self.E > 1 else scene.build()
        self.scene = scene
        r = self.robot
        self.names = ARM_JOINTS+HAND_JOINTS
        self.idx = [r.get_joint(n).dofs_idx_local[0] for n in self.names]
        self.arm_idx = self.idx[:6]
        self.kp = np.tile(np.array(KP, float), (self.E, 1))
        r.set_dofs_kp(np.array(KP, float), self.idx)
        r.set_dofs_kv(np.array(KV, float), self.idx)
        import xml.etree.ElementTree as ET
        xml = ET.parse(model).getroot()
        self.effort = np.array([float(xml.find(f"joint[@name='{n}']/limit").get('effort')) for n in self.names])
        r.set_dofs_force_range(-self.effort, self.effort, self.idx)
        lo, hi = r.get_dofs_limit(self.idx)
        self.lower, self.upper = to_np(lo).reshape(-1, 18)[0], to_np(hi).reshape(-1, 18)[0]
        self.cols = {f: [self.names.index(j) for j in FINGER_JOINTS[f]] for f in FINGERS}
        self.links = {f: r.get_link(FINGER_LINKS[f]) for f in FINGERS}
        self.wrist = r.get_link('right_hand_link')
        self.n_ctrl = int(round(1/60/a.dt))
        # rest shape, elements, weak cap around the index contact direction
        self.rest = self.verts()[0]
        self.el = to_np(self.ball.get_el2v()).astype(int).reshape(-1, 4)
        cen = self.rest[self.el].mean(1)-self.rest.mean(0)
        d = np.asarray(snap['contacts']['index']['point_obj'], float)
        d /= np.linalg.norm(d)
        cosang = (cen@d)/np.maximum(np.linalg.norm(cen, axis=1), 1e-9)
        self.weak = (cosang > np.cos(np.radians(a.weak_deg))) & (np.linalg.norm(cen, axis=1) > .4*a.radius)
        self.judged = cen[:, 2] > -.5*a.radius
        fem = scene.sim.fem_solver
        e0 = self.ball.el_start
        mu, lam = fem.elements_i.mu.to_numpy(), fem.elements_i.lam.to_numpy()
        mu[e0:e0+len(self.el)][self.weak] *= a.weak_factor
        lam[e0:e0+len(self.el)][self.weak] *= a.weak_factor
        fem.elements_i.mu.from_numpy(mu)
        fem.elements_i.lam.from_numpy(lam)
        self.v0 = self.ball.v_start if hasattr(self.ball, 'v_start') else 0
        self.target = None
        self.batched = self.E > 1

    def io(self, x):
        """Genesis wants (E, ...) inputs in a batched scene and unbatched ones with a single env."""
        x = np.asarray(x)
        return x if self.batched else x[0]

    # ---------------------------------------------------------------- state
    def verts(self):
        p = to_np(self.ball.get_state().pos)
        return p.reshape(self.E, -1, 3)

    def q(self):
        return to_np(self.robot.get_dofs_position(self.idx)).reshape(self.E, 18)

    def link_pos(self, f):
        return to_np(self.links[f].get_pos()).reshape(self.E, 3)

    def jac(self, f):
        J = to_np(self.robot.get_jacobian(self.links[f])).reshape(self.E, 6, -1)
        return J[:, :, [self.idx[i] for i in self.cols[f]]]

    def step(self, target):
        """One control tick; returns the mean per-vertex contact force on the ball over its substeps (E, n_v, 3)."""
        self.target = np.clip(target, self.lower, self.upper)
        self.robot.control_dofs_position(self.io(self.target), self.idx)
        acc = None
        for _ in range(self.n_ctrl):
            self.scene.step()
            imp = np.asarray(self.scene.sim.coupler.fem_state_v.impulse.to_numpy())
            imp = imp.reshape(self.E, -1, 3)[:, self.v0:self.v0+len(self.rest)]
            acc = imp if acc is None else acc+imp
        return acc/(self.n_ctrl*self.a.dt)

    def finger_contacts(self, vforce):
        """GraspScene.finger_contacts-like dict from the FEM vertex contact forces (floor contacts excluded)."""
        V = self.verts()
        c = V.mean(1)
        mag = np.linalg.norm(vforce, axis=-1)
        hand = (mag > 1e-4) & (V[..., 2] > self.floor+.003)
        L = np.stack([self.link_pos(f) for f in FINGERS], 1)                         # (E, 3, 3)
        owner = np.linalg.norm(V[:, :, None, :]-L[:, None, :, :], axis=-1).argmin(-1)   # (E, n_v)
        out = {}
        for i, f in enumerate(FINGERS):
            m = hand & (owner == i)
            w = np.where(m, mag, 0.)
            tot = w.sum(1)
            has = m.any(1)
            pt = (V*w[..., None]).sum(1)/np.maximum(tot, 1e-12)[:, None]
            pt = np.where(has[:, None], pt, L[:, i])
            n = c-pt
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            F = (vforce*m[..., None]).sum(1)                                              # force on the ball
            fn = np.clip((F*n).sum(1), 0, None)
            out[f] = dict(fn=fn, point=pt, normal=n, has=has & (fn > 0))
        return out

    def ik_lift(self, dz):
        wp = to_np(self.wrist.get_pos()).reshape(self.E, 3)
        wq = to_np(self.wrist.get_quat()).reshape(self.E, 4)
        q_here = to_np(self.robot.inverse_kinematics(self.wrist, pos=self.io(wp.astype(np.float32)), quat=self.io(wq.astype(np.float32)),
                                                     dofs_idx_local=self.arm_idx, max_solver_iters=100, seed=0)
                       ).reshape(self.E, -1)[:, self.arm_idx]
        q_up = to_np(self.robot.inverse_kinematics(self.wrist, pos=self.io((wp+np.array([0, 0, dz])).astype(np.float32)),
                                                   quat=self.io(wq.astype(np.float32)), dofs_idx_local=self.arm_idx,
                                                   max_solver_iters=100, seed=0)).reshape(self.E, -1)[:, self.arm_idx]
        return q_up-q_here

    def frame(self):
        return np.concatenate([np.asarray(to_np(cm.render(rgb=True)[0]))[..., :3].astype(np.uint8) for cm in self.cams], 1)


def run(a, E):
    from risk_mvp.force_ctrl import BatchForceController
    sc = SoftScene(a, E)
    snap, N = sc.snap, sc.E
    flex = [c for f in FINGERS for c in sc.cols[f]]
    tgt = np.tile(np.asarray(snap['target'], float), (N, 1))
    q0 = np.tile(np.asarray(snap['q'], float), (N, 1))
    tgt[:, flex] -= a.open_rad
    q0[:, flex] = np.minimum(q0[:, flex], tgt[:, flex])
    sc.robot.set_dofs_position(sc.io(q0), sc.idx, zero_velocity=True)
    for _ in range(int(.3*60)):                                         # ball settles, hand open
        sc.step(tgt)
    ctrl = {f: BatchForceController(N, contact_min_N=.1) for f in FINGERS}
    touch = {'thumb': 2*a.touch_N, 'index': a.touch_N, 'middle': a.touch_N}
    final = {'thumb': 2*a.force_N, 'index': a.force_N, 'middle': a.force_N}
    ph = [('close', a.close_s), ('preload', a.preload_s), ('lift', a.lift_s), ('hold', a.hold_s)]
    ticks = [(p, int(s*60)) for p, s in ph]
    T = sum(t for _, t in ticks)
    names = sum([[p]*t for p, t in ticks], [])
    log = {k: [] for k in ('fn', 'travel', 'has', 'strain_weak', 'strain_rest', 'z')}
    first = {f: None for f in FINGERS}
    frames, shots = [], {0, ticks[0][1], ticks[0][1]+ticks[1][1], T-ticks[-1][1], T-1}
    q_arm0 = tgt[:, :6].copy()
    dq_lift = None
    vf = sc.step(tgt)
    t0 = time.time()
    k_pre = ticks[0][1]
    for k in range(T):
        phase = names[k]
        c = sc.finger_contacts(vf)
        J = {f: sc.jac(f) for f in FINGERS}
        q = sc.q()
        new = tgt.copy()
        for f in FINGERS:
            if phase == 'close':
                t_N = np.full(N, touch[f])
            else:
                s = min(1., (k-k_pre+1)/max(1, ticks[1][1]))
                t_N = np.full(N, touch[f]+s*(final[f]-touch[f]))
            cols = sc.cols[f]
            qt, _ = ctrl[f].step(t_N, q[:, cols], sc.kp[:, cols], sc.effort[cols], sc.lower[cols], sc.upper[cols],
                                 J[f], sc.link_pos(f),
                                 c[f]['point'], c[f]['normal'], c[f]['fn'], c[f]['has'], np.tile(sc.upper[cols], (N, 1)))
            new[:, cols] = qt
        if phase == 'lift':
            if dq_lift is None:
                dq_lift = sc.ik_lift(a.lift_m)
            s = (k-k_pre-ticks[1][1]+1)/ticks[2][1]
            new[:, :6] = q_arm0+(s*s*(3-2*s))*dq_lift
        elif phase == 'hold' and dq_lift is not None:
            new[:, :6] = q_arm0+dq_lift
        tgt = new
        vf = sc.step(tgt)
        # log (env 0 for the scalars that need a reference: travel since first contact)
        V = sc.verts()
        cb = V.mean(1)
        trav = []
        for f in FINGERS:
            lp = sc.link_pos(f)[0]
            if first[f] is None and c[f]['has'][0]:
                first[f] = (lp.copy(), cb[0].copy(), c[f]['normal'][0].copy())
            if first[f] is None:
                trav.append(0.)
            else:
                lp0, cb0, n0 = first[f]
                trav.append(float(((lp-lp0)-(cb[0]-cb0))@n0))
        st = element_strain(sc.rest, V[0], sc.el)
        log['fn'].append([float(c[f]['fn'][0]) for f in FINGERS])
        log['has'].append([bool(c[f]['has'][0]) for f in FINGERS])
        log['travel'].append(trav)
        log['strain_weak'].append(float(st[sc.weak & sc.judged].max()) if (sc.weak & sc.judged).any() else 0.)
        log['strain_rest'].append(float(st[~sc.weak & sc.judged].max()))
        log['z'].append(float(cb[0, 2]-sc.center0[2]))
        if k in shots:
            try:
                frames.append(sc.frame())
            except Exception as exc:                  # noqa: BLE001
                print('render failed:', exc, flush=True)
        if k % 30 == 0:
            print(f'  E {E:.0e} {phase:8s} t {k/60:4.2f}s  fn {np.round(log["fn"][-1], 2)}  touching {log["has"][-1]}  '
                  f'travel mm {np.round(np.array(trav)*1000, 2)}  strain weak {log["strain_weak"][-1]:.3f} '
                  f'rest {log["strain_rest"][-1]:.3f}  ball dz mm {1000*log["z"][-1]:.1f}', flush=True)
    sec = (time.time()-t0)/(T*sc.n_ctrl)
    out = {k: np.asarray(v) for k, v in log.items()}
    out['phase'] = np.array(names)
    if frames:
        from PIL import Image
        Image.fromarray(np.concatenate(frames, 0)).save(a.out/f'frames_E{E:.0e}.png')
    # stiffness per finger during the preload: slope of force vs travel
    pre = out['phase'] == 'preload'
    stiff = {}
    for i, f in enumerate(FINGERS):
        x, y = out['travel'][pre, i]*1000, out['fn'][pre, i]
        stiff[f] = float(np.polyfit(x, y, 1)[0]) if pre.sum() > 5 and np.ptp(x) > 1e-3 else None
    info = dict(E=E, n_envs=N, s_per_step=sec, stiffness_N_per_mm=stiff,
                all_touching_at_preload=[bool(v) for v in out['has'][k_pre]] if len(out['has']) > k_pre else None,
                lifted_mm=float(1000*out['z'][-1]), max_strain_weak=float(out['strain_weak'].max()),
                max_strain_rest=float(out['strain_rest'].max()),
                force_end_N=[float(v) for v in out['fn'][-1]])
    np.savez(a.out/f'grasp_E{E:.0e}.npz', **out)
    return out, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--snapshot', type=Path, default=ROOT/'outputs/risk_mvp/snapshots/018_plum.json')
    ap.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/soft_grasp')
    ap.add_argument('--E', type=float, nargs='*', default=[2e5, 1e6])
    ap.add_argument('--nu', type=float, default=.45)
    ap.add_argument('--rho', type=float, default=1000.)
    ap.add_argument('--mu', type=float, default=.8)
    ap.add_argument('--radius', type=float, default=.027)
    ap.add_argument('--ball-dx', type=float, default=0.)
    ap.add_argument('--ball-dy', type=float, default=0.)
    ap.add_argument('--maxvolume', type=float, default=2e-7)
    ap.add_argument('--weak-factor', type=float, default=.3)
    ap.add_argument('--weak-deg', type=float, default=35.)
    ap.add_argument('--open-rad', type=float, default=.25)
    ap.add_argument('--touch-N', type=float, default=.2)
    ap.add_argument('--force-N', type=float, default=1.5, help='index/middle target after the preload (thumb 2x)')
    ap.add_argument('--close-s', type=float, default=2.)
    ap.add_argument('--preload-s', type=float, default=1.5)
    ap.add_argument('--lift-s', type=float, default=1.)
    ap.add_argument('--hold-s', type=float, default=1.)
    ap.add_argument('--lift-m', type=float, default=.03)
    ap.add_argument('--dt', type=float, default=1/300)
    ap.add_argument('--n-envs', type=int, default=1)
    ap.add_argument('--backend', default='gpu')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import genesis as gs
    gs.init(backend=getattr(gs, a.backend), precision='64', logging_level='warning')
    runs, info = {}, []
    for E in a.E:
        try:
            runs[E], inf = run(a, E)
            info.append(inf)
            print('done', json.dumps(inf), flush=True)
        except Exception as exc:                      # noqa: BLE001
            import traceback
            info.append(dict(E=E, error=f'{type(exc).__name__}: {exc}', trace=traceback.format_exc()[-2500:]))
            print(info[-1]['trace'], flush=True)
    (a.out/'summary.json').write_text(json.dumps(dict(config={k: (str(v) if isinstance(v, Path) else v)
                                                              for k, v in vars(a).items()}, runs=info), indent=1)+'\n')
    if runs:
        import os
        os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 4, figsize=(19, 4))
        for j, (E, r) in enumerate(runs.items()):
            t = np.arange(len(r['fn']))/60
            for i, f in enumerate(FINGERS):
                axs[0].plot(t, r['fn'][:, i], color=f'C{j}', ls=['-', '--', ':'][i], label=f'E {E:.0e} {f}')
                pre = r['phase'] == 'preload'
                axs[1].plot(r['travel'][pre, i]*1000, r['fn'][pre, i], color=f'C{j}', ls=['-', '--', ':'][i],
                            label=f'E {E:.0e} {f}' + (' (weak side)' if f == 'index' else ''))
            axs[2].plot(t, r['strain_weak'], color=f'C{j}', label=f'E {E:.0e} weak cap')
            axs[2].plot(t, r['strain_rest'], color=f'C{j}', ls='--', label=f'E {E:.0e} rest')
            axs[3].plot(t, r['z']*1000, color=f'C{j}', label=f'E {E:.0e}')
        axs[0].set(xlabel='s (close | preload | lift | hold)', ylabel='normal force on the ball (N)', title='finger forces (force control)')
        axs[1].set(xlabel='fingertip travel into the ball since contact (mm)', ylabel='force (N)',
                   title='touch cue during the preload: slope = stiffness')
        axs[2].set(xlabel='s', ylabel='max compressive strain', title='damage measure')
        axs[3].set(xlabel='s', ylabel='ball centre rise (mm)', title='lifted? (target 30 mm)')
        for ax in axs:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(a.out/'soft_grasp.png', dpi=110)
    print('WROTE', a.out)


if __name__ == '__main__':
    main()
