"""Soft-object feasibility probe (5090): can the XHand squeeze an FEM body in Genesis, and does it give a
touch cue and a physical damage measure?

Scene: the robot as in scene.GraspScene (same URDF, gains, force limits); instead of the rigid object an FEM
sphere (Genesis FEM, SAP coupler: needs precision 64, implicit solver, linear_corotated, the FEM floor at the
table height instead of a rigid plane/table). The hand starts from a rigid snapshot of a similar-sized object
(default the plum, ~55 mm) with the fingers opened a little, then the flexion targets ramp closed past the
surface and hold. A cap of elements around the index finger's contact direction is made softer
(--weak-factor x the Lame parameters): a physical weak spot.

Recorded every control tick (60 Hz):
  finger force, three ways  (1) joint torques of the position servo (get_dofs_control_force) mapped through
                            the contact Jacobian; (2) the SAP coupler's contact impulses on the finger dofs / dt,
                            mapped the same way; they should agree if the contact force is readable
  indentation               rest radius minus the distance from the ball centre to the nearest surface vertex
                            under each finger (the touch cue: force vs indentation slope = local stiffness)
  strain                    per element, max principal compressive strain (from the deformation gradient
                            against the rest shape), max over the weak cap and over the rest (damage measure)
  timing                    seconds per physics step

  python risk_mvp/soft_probe.py --snapshot outputs/risk_mvp/snapshots/018_plum.json --out outputs/risk_mvp/soft_probe
Writes probe_E<E>.npz per stiffness, summary.json and soft_probe.png. Send back summary.json, soft_probe.png and
the console output.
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

FINGERS = ('thumb', 'index', 'middle')


def to_np(x):
    x = x.cpu() if hasattr(x, 'cpu') else x
    return np.asarray(x.numpy() if hasattr(x, 'numpy') else x, float)


def element_strain(rest, cur, el):
    """Max principal compressive strain per tetrahedron (positive = compressed), from F = Ds Dm^-1."""
    def edges(P):
        a = P[el[:, 0]]
        return np.stack([P[el[:, 1]]-a, P[el[:, 2]]-a, P[el[:, 3]]-a], -1)          # (n, 3, 3)
    Dm, Ds = edges(rest), edges(cur)
    F = Ds@np.linalg.inv(Dm)
    C = np.transpose(F, (0, 2, 1))@F
    ev = np.linalg.eigvalsh(C)                                                     # stretch^2
    return 1-np.sqrt(np.clip(ev[:, 0], 1e-9, None))                                 # 1 - smallest stretch


def run(a, E):
    import genesis as gs
    from build_assets import ARM_JOINTS, HAND_JOINTS, build
    from platform_asset import TABLE_TOP_Z
    from risk_mvp.force_ctrl import FINGER_JOINTS, FINGER_LINKS, contact_jacobian
    from risk_mvp.scene import KP, KV, BASE_FRICTION
    snap = json.loads(a.snapshot.read_text())
    model, _ = build()
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=a.dt, substeps=1),
        rigid_options=gs.options.RigidOptions(enable_self_collision=False, enable_joint_limit=True),
        fem_options=gs.options.FEMOptions(use_implicit_solver=True, floor_height=TABLE_TOP_Z),
        # FEM self-contact must stay on: the rigid-FEM contact detection uses the FEM surface AABB tree that
        # the SAP coupler only builds with it ('SAPCoupler' object has no attribute 'fem_surface_tet_aabb')
        coupler_options=gs.options.SAPCouplerOptions(rigid_floor_contact_type='none', rigid_rigid_contact_type='none'),
        show_viewer=False)
    robot = scene.add_entity(gs.morphs.URDF(file=str(model), fixed=True, pos=(0, 0, .2), merge_fixed_links=True,
                                            links_to_keep=['right_hand_link', 'tool0']),
                             material=gs.materials.Rigid(friction=BASE_FRICTION))
    c0 = np.asarray(snap['obj_center'], float)
    center = np.array([c0[0], c0[1], TABLE_TOP_Z+a.radius+.0005])
    ball = scene.add_entity(gs.morphs.Sphere(radius=a.radius, pos=tuple(center), maxvolume=a.maxvolume),
                            material=gs.materials.FEM.Elastic(E=E, nu=a.nu, rho=a.rho, model='linear_corotated',
                                                              friction_mu=a.mu))
    cams = [scene.add_camera(res=(480, 360), pos=tuple(center+np.array(off)), lookat=tuple(center+np.array(la)), fov=40,
                             GUI=False)
            for off, la in (((.20, -.30, .16), (0, 0, .0)), ((-.05, -.34, .06), (-.02, 0, .0)))]
    scene.build(n_envs=a.n_envs) if a.n_envs > 1 else scene.build()
    names = ARM_JOINTS+HAND_JOINTS
    idx = [robot.get_joint(n).dofs_idx_local[0] for n in names]
    robot.set_dofs_kp(np.array(KP, float), idx)
    robot.set_dofs_kv(np.array(KV, float), idx)
    import xml.etree.ElementTree as ET
    xml = ET.parse(model).getroot()
    effort = np.array([float(xml.find(f"joint[@name='{n}']/limit").get('effort')) for n in names])
    robot.set_dofs_force_range(-effort, effort, idx)
    cols = {f: [names.index(j) for j in FINGER_JOINTS[f]] for f in FINGERS}
    links = {f: robot.get_link(FINGER_LINKS[f]) for f in FINGERS}

    # weak cap: elements whose rest centroid lies within --weak-deg of the index contact direction
    st = ball.get_state()
    rest = to_np(st.pos)
    rest = (rest[0] if rest.ndim == 3 else rest).reshape(-1, 3)
    el = to_np(ball.get_el2v()).astype(int).reshape(-1, 4)
    cen = rest[el].mean(1)-rest.mean(0)
    d_idx = np.asarray(snap['contacts']['index']['point_obj'], float)
    d_idx = d_idx/np.linalg.norm(d_idx)
    cosang = (cen@d_idx)/np.maximum(np.linalg.norm(cen, axis=1), 1e-9)
    weak = (cosang > np.cos(np.radians(a.weak_deg))) & (np.linalg.norm(cen, axis=1) > .4*a.radius)
    # strain statistics leave out the bottom, which the floor compresses under the ball's own weight
    judged = cen[:, 2] > -.5*a.radius
    fem = scene.sim.fem_solver
    try:
        e0 = ball.el_start
        mu = fem.elements_i.mu.to_numpy()
        lam = fem.elements_i.lam.to_numpy()
        mu[e0:e0+len(el)][weak] *= a.weak_factor
        lam[e0:e0+len(el)][weak] *= a.weak_factor
        fem.elements_i.mu.from_numpy(mu)
        fem.elements_i.lam.from_numpy(lam)
        weak_ok = True
    except Exception as exc:                          # noqa: BLE001
        print('could not soften the weak cap:', exc, flush=True)
        weak_ok = False
    rr = np.linalg.norm(rest-rest.mean(0), axis=1)
    surf = np.flatnonzero(rr > .9*rr.max())                       # surface vertices of the rest sphere
    # per finger: the surface patch around its snapshot contact direction (indentation = how far it moved in)
    udir = (rest[surf]-rest.mean(0))/rr[surf, None]
    patch = {}
    for f in FINGERS:
        d = np.asarray(snap['contacts'][f]['point_obj'], float)
        d[2] = 0. if a.horizontal_patch else d[2]
        d /= np.linalg.norm(d)
        patch[f] = surf[udir@d > np.cos(np.radians(a.patch_deg))]

    q_snap = np.asarray(snap['q'], float)
    tgt0 = np.asarray(snap['target'], float).copy()
    flex = [c for f in FINGERS for c in cols[f]]
    start = tgt0.copy()
    start[flex] -= a.open_rad
    q_start = q_snap.copy()
    q_start[flex] = np.minimum(q_snap[flex], start[flex])
    robot.set_dofs_position(q_start, idx, zero_velocity=True)
    robot.control_dofs_position(start, idx)
    for _ in range(int(.3/a.dt)):                     # let the ball settle on the floor
        scene.step()
    dof0 = robot.dof_start
    n_ctrl = int(round(1/60/a.dt))
    T = int(a.ramp_s*60)+int(a.hold_s*60)
    log = {k: [] for k in ('t', 'f_servo', 'f_sap', 'indent', 'strain_weak', 'strain_rest', 'close')}
    frames = []
    shot_at = {int(round(x*60)) for x in np.linspace(0, a.ramp_s+a.hold_s, 5)}
    t0 = time.time()
    for k in range(T):
        s = min(1., k/(a.ramp_s*60))
        tgt = start.copy()
        tgt[flex] = start[flex]+s*(a.open_rad+a.close_rad)
        robot.control_dofs_position(tgt, idx)
        imp = np.zeros(robot.n_dofs)
        for _ in range(n_ctrl):
            scene.step()
            try:
                imp += np.asarray(scene.sim.coupler.rigid_state_dof.impulse.to_numpy()).reshape(max(a.n_envs, 1), -1)[0][dof0:dof0+robot.n_dofs]
            except Exception:                         # noqa: BLE001
                pass
        cur = to_np(ball.get_state().pos).reshape(-1, 3)
        if cur.shape[0] != rest.shape[0]:           # batched: env 0
            cur = to_np(ball.get_state().pos)[0].reshape(-1, 3)
        c = cur.mean(0)
        tau = to_np(robot.get_dofs_control_force(idx)).reshape(-1, len(idx))[0]
        tau_sap = imp[idx]/(n_ctrl*a.dt)
        fs, fp, ind = [], [], []
        for f in FINGERS:
            lp = to_np(links[f].get_pos()).reshape(-1, 3)[0]
            j = surf[np.argmin(np.linalg.norm(cur[surf]-lp, axis=1))]
            p = cur[j]
            n = (c-p)/max(np.linalg.norm(c-p), 1e-9)
            J = to_np(robot.get_jacobian(links[f])).reshape(-1, 6, robot.n_dofs)[0][:, [idx[i] for i in cols[f]]]
            g = contact_jacobian(J, lp, p).T@n                                     # tau = g * f_n
            gg = max(g@g, 1e-12)
            fs.append(float((g@tau[cols[f]])/gg))         # positive = finger pressing into the object
            fp.append(float(-(g@tau_sap[cols[f]])/gg))
            pr = np.linalg.norm(cur[patch[f]]-c, axis=1) if len(patch[f]) else np.array([a.radius])
            ind.append(float(np.max(a.radius-pr)))       # deepest inward displacement in the finger's patch
        strain = element_strain(rest, cur, el)
        log['t'].append(k/60)
        log['f_servo'].append(fs)
        log['f_sap'].append(fp)
        log['indent'].append(ind)
        log['strain_weak'].append(float(strain[weak & judged].max()) if (weak & judged).any() else 0.)
        log['strain_rest'].append(float(strain[~weak & judged].max()))
        log['close'].append(s)
        if k in shot_at or k == T-1:
            try:
                frames.append([np.asarray(to_np(cm.render(rgb=True)[0]))[..., :3].astype(np.uint8) for cm in cams])
            except Exception as exc:                  # noqa: BLE001
                print('render failed:', exc, flush=True)
        if k % 30 == 0:
            print(f'  E {E:.0e}  t {k/60:4.2f}s  force servo {np.round(fs, 2)}  sap {np.round(fp, 2)}  '
                  f'indent mm {np.round(np.array(ind)*1000, 2)}  strain weak {log["strain_weak"][-1]:.3f} '
                  f'rest {log["strain_rest"][-1]:.3f}', flush=True)
    sec = (time.time()-t0)/(T*n_ctrl)
    out = {k: np.asarray(v) for k, v in log.items()}
    np.savez(a.out/f'probe_E{E:.0e}.npz', **out, weak_elements=int(weak.sum()), n_elements=len(el))
    if frames:
        from PIL import Image
        rows_ = [np.concatenate(fr, 1) for fr in frames]
        Image.fromarray(np.concatenate(rows_, 0)).save(a.out/f'frames_E{E:.0e}.png')
    return out, dict(E=E, n_envs=a.n_envs, s_per_step=sec, n_vertices=len(rest), n_elements=len(el), weak_elements=int(weak.sum()),
                     weak_softened=weak_ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--snapshot', type=Path, default=ROOT/'outputs/risk_mvp/snapshots/018_plum.json')
    ap.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/soft_probe')
    ap.add_argument('--E', type=float, nargs='*', default=[2e5, 1e6],
                    help="Young's moduli to compare (Pa); 3e4 sagged ~7 %% under its own weight")
    ap.add_argument('--nu', type=float, default=.45)
    ap.add_argument('--rho', type=float, default=1000.)
    ap.add_argument('--mu', type=float, default=.8, help='FEM contact friction')
    ap.add_argument('--radius', type=float, default=.027)
    ap.add_argument('--maxvolume', type=float, default=2e-7, help='tetgen max element volume (m^3); larger = coarser')
    ap.add_argument('--weak-factor', type=float, default=.3)
    ap.add_argument('--weak-deg', type=float, default=35.)
    ap.add_argument('--open-rad', type=float, default=.15, help='fingers opened by this before the squeeze')
    ap.add_argument('--close-rad', type=float, default=.12,
                    help='closed this far past the snapshot target (0.35 pushed the thumb to ~20 N and blew up)')
    ap.add_argument('--patch-deg', type=float, default=20., help='surface patch per finger for the indentation')
    ap.add_argument('--horizontal-patch', action='store_true')
    ap.add_argument('--n-envs', type=int, default=1, help='parallel envs (timing); logs and frames are env 0')
    ap.add_argument('--ramp-s', type=float, default=3.)
    ap.add_argument('--hold-s', type=float, default=1.)
    ap.add_argument('--dt', type=float, default=1/300)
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
            print('done', inf, flush=True)
        except Exception as exc:                      # noqa: BLE001
            import traceback
            info.append(dict(E=E, error=f'{type(exc).__name__}: {exc}', trace=traceback.format_exc()[-2500:]))
            print(info[-1]['trace'], flush=True)
    summary = dict(config={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, runs=info)
    for E, r in runs.items():
        fs = r['f_servo'][:, 1]                       # index finger (weak cap side)
        ind = r['indent'][:, 1]
        m = fs > .2
        slope = float(np.polyfit(ind[m]*1000, fs[m], 1)[0]) if m.sum() > 5 else None
        agree = float(np.corrcoef(r['f_servo'].ravel(), r['f_sap'].ravel())[0, 1]) if r['f_sap'].std() > 0 else None
        summary.setdefault('results', {})[f'{E:.0e}'] = dict(
            index_stiffness_N_per_mm=slope, servo_vs_sap_force_corr=agree,
            max_index_force_N=float(fs.max()), max_indent_mm=float(ind.max()*1000),
            max_strain_weak=float(r['strain_weak'].max()), max_strain_rest=float(r['strain_rest'].max()))
    (a.out/'summary.json').write_text(json.dumps(summary, indent=1)+'\n')
    print(json.dumps(summary.get('results', {}), indent=1))
    if runs:
        import os
        os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 4, figsize=(19, 4))
        for j, (E, r) in enumerate(runs.items()):
            col = f'C{j}'
            for i, f in enumerate(FINGERS):
                axs[0].plot(r['t'], r['f_servo'][:, i], color=col, ls=['-', '--', ':'][i], label=f'E {E:.0e} {f}')
            axs[1].plot(r['f_servo'][:, 1], r['f_sap'][:, 1], '.', color=col, ms=3, label=f'E {E:.0e}')
            axs[2].plot(r['indent'][:, 1]*1000, r['f_servo'][:, 1], color=col, label=f'E {E:.0e}')
            axs[3].plot(r['f_servo'][:, 1], r['strain_weak'], color=col, label=f'E {E:.0e} weak cap')
            axs[3].plot(r['f_servo'][:, 1], r['strain_rest'], color=col, ls='--', label=f'E {E:.0e} rest')
        axs[0].set(xlabel='s', ylabel='finger force from servo torque (N)', title='force per finger')
        axs[1].set(xlabel='index force, servo torque (N)', ylabel='index force, SAP impulse (N)',
                   title='are the two force readings consistent?')
        axs[2].set(xlabel='index indentation (mm)', ylabel='index force (N)', title='touch cue: force vs indentation')
        axs[3].set(xlabel='index force (N)', ylabel='max compressive strain', title='damage measure: strain vs force')
        for ax in axs:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(a.out/'soft_probe.png', dpi=110)
    print('WROTE', a.out)


if __name__ == '__main__':
    main()
