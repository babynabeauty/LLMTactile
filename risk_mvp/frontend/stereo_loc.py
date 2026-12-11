"""Task X (5090): locate the object from two wrist-camera images (two-view triangulation), no object state.

Before the grasp the arm moves the wrist camera to two poses looking at the NOMINAL workspace point (where objects
are put; not the object's true position): a far one and a closer one off to the side (approach + a sideways step,
so the two rays are not parallel). Each pose's camera pose comes from the wrist link (forward kinematics, as on the
real arm) and the camera mount (ur7e_xhand_sim/cameras.py: the real wrist camera's calibration). In each image the
object's mask is taken from the simulator's segmentation (privileged for now, as agreed), its centroid gives a ray,
and the two rays are triangulated (midpoint of the shortest segment between them). Error = distance to the true
object centre (bounding-box centre, GraspScene.object_pose), the centre module A's plan is built around.

  python risk_mvp/frontend/stereo_loc.py run --out outputs/risk_mvp/stereo_X
  python risk_mvp/frontend/stereo_loc.py table --out outputs/risk_mvp/stereo_X
  # task X4: module A (agent_G) grasps with the centre from the two views (H) instead of the true centre + noise
  python risk_mvp/frontend/stereo_loc.py locate --views H --split train --seed 7 --layouts 24 --out DIR/est_train
  python risk_mvp/frontend/stereo_loc.py grasp --estimates DIR/est_train -- run --policy P --split train --seed 7 ...
Writes cases.jsonl (one line per object x placement), images/<object>_<placement>.png (both views, mask outlined,
true centre projected), X.txt / X.json (per object: mean / max error, share within PASS_MM).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'ur7e_xhand_sim'))
sys.path.insert(0, str(ROOT))

from risk_mvp.frontend import harness as H  # noqa: E402

PASS_MM = 5.
N_PLACEMENTS = 8
SHIFT_M = .05                     # placements: object moved up to 5 cm in x and y from the nominal point, any yaw
NOMINAL_LIFT_M = .04              # the cameras aim at the nominal point 4 cm above the table top
# the two views: (distance from the nominal point, elevation, azimuth offset from the robot side), degrees
VIEWS = ((.40, 55., -12.), (.28, 60., 12.))
# task X3: the pairs found offline from X2's masks (convex-hull silhouettes): one view from high up, one low from the side
VIEW_SETS = dict(X=VIEWS,
                 H=((.40, 85., 0.), (.30, 5., 60.)),       # straight down + low side (5 deg) 60 deg round
                 J=((.35, 60., -45.), (.30, 10., 45.)))    # high oblique + low side (10 deg), 90 deg apart
VOXEL_M = .002
CARVE_XY_M, CARVE_TOP_M = .08, .16   # carve box: +-8 cm round the triangulated centre, 16 cm above the support
ROLLS_DEG = (0., 90., 180., 270.)  # camera roll about its optical axis: the one the arm reaches best is used
SETTLE_TICKS = 60
OBJECTS = H.SPLITS['train']+H.SPLITS['holdout']+H.SPLITS['extra']


# ---------------------------------------------------------------- geometry (pure numpy, tested)
def unit(v):
    v = np.asarray(v, float)
    return v/np.linalg.norm(v)


def quat_wxyz_to_mat(q):
    w, x, y, z = unit(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def mat_to_quat_wxyz(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(np.asarray(R, float)).as_quat()
    return np.array([w, x, y, z])


def optical_frame(forward, up):
    """Camera axes as columns (x right, y down, z forward) from a forward direction and an up hint."""
    z = unit(forward)
    y = -np.asarray(up, float)
    y = unit(y-np.dot(y, z)*z)
    return np.stack([np.cross(y, z), y, z], 1)


def mount_of(view):
    """(position, rotation (optical axes as columns)) of the camera in the wrist link frame."""
    p = np.asarray(view['position_m'], float)
    return p, optical_frame(np.asarray(view['lookat_m'], float)-p, view['up'])


def camera_from_wrist(wrist_pos, wrist_quat_wxyz, mount):
    """World camera position and optical axes from the wrist link pose (forward kinematics) and the mount."""
    Rw = quat_wxyz_to_mat(wrist_quat_wxyz)
    p, Rm = mount
    return np.asarray(wrist_pos, float)+Rw@p, Rw@Rm


def wrist_for_camera(cam_pos, R_cam, mount):
    """Wrist link pose (position, quaternion wxyz) that puts the camera at cam_pos with optical axes R_cam."""
    p, Rm = mount
    Rw = np.asarray(R_cam, float)@Rm.T
    return np.asarray(cam_pos, float)-Rw@p, mat_to_quat_wxyz(Rw)


def view_cameras(target, base_xy=(0., 0.), views=VIEWS, roll_deg=0.):
    """World (camera position, optical axes) of each view, looking at target from the robot's side."""
    target = np.asarray(target, float)
    az0 = np.arctan2(base_xy[1]-target[1], base_xy[0]-target[0])
    out = []
    for dist, elev, daz in views:
        az, el = az0+np.deg2rad(daz), np.deg2rad(elev)
        pos = target+dist*np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
        R = optical_frame(target-pos, (0., 0., 1.))
        r = np.deg2rad(roll_deg)
        Rz = np.array([[np.cos(r), -np.sin(r), 0.], [np.sin(r), np.cos(r), 0.], [0., 0., 1.]])
        out.append((pos, R@Rz))
    return out


def intrinsics(res, fov_y_deg):
    """Pinhole matrix of a Genesis camera: f from the vertical field of view, principal point at the centre."""
    W, H_ = res
    f = .5*H_/np.tan(np.deg2rad(fov_y_deg)/2)
    return np.array([[f, 0., W/2], [0., f, H_/2], [0., 0., 1.]])


def K_of(view):
    """The camera matrix of a view: the calibrated one (ur7e_xhand_sim/cameras.py, 'intrinsics', from 2026-12-11)
    when the view has it, else the symmetric pinhole of its vertical field of view."""
    if view.get('intrinsics') is not None:
        return np.asarray(view['intrinsics'], float)
    return intrinsics(view['resolution'], view['fov_y_deg'])


def wrist_scene(oid, view, backend):
    """GraspScene with one free camera that renders with the wrist view's calibrated K (set before the scene is built,
    as cameras.configure_intrinsics requires; GraspScene builds in its constructor, so add_camera is wrapped)."""
    import genesis as gs
    from cameras import configure_intrinsics
    from risk_mvp.scene import GraspScene
    real = gs.Scene.add_camera

    def add_camera(self, *args, **kw):
        cam = real(self, *args, **kw)
        return configure_intrinsics(cam, view) if view.get('intrinsics') is not None else cam
    gs.Scene.add_camera = add_camera
    try:
        return GraspScene(oid, 1, backend=backend, cameras=[dict(offset=(0., 0., .5), fov=view['fov_y_deg'])],
                          cam_res=tuple(view['resolution']))
    finally:
        gs.Scene.add_camera = real


def project(K, cam_pos, R_cam, X):
    """Pixel (u, v) of world points X (N, 3)."""
    Xc = (np.atleast_2d(X)-cam_pos)@R_cam
    uv = Xc[:, :2]/Xc[:, 2:3]
    return uv*K[[0, 1], [0, 1]]+K[:2, 2]


def pixel_ray(K, cam_pos, R_cam, uv):
    """(origin, unit direction) in the world of the ray through pixel uv (continuous coordinates)."""
    d = np.array([(uv[0]-K[0, 2])/K[0, 0], (uv[1]-K[1, 2])/K[1, 1], 1.])
    return np.asarray(cam_pos, float), unit(R_cam@d)


def triangulate(rays):
    """Least-squares point closest to all rays (origin, unit dir); also the largest ray-to-point distance."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in rays:
        P = np.eye(3)-np.outer(d, d)
        A += P
        b += P@o
    X = np.linalg.solve(A, b)
    gap = max(np.linalg.norm((np.eye(3)-np.outer(d, d))@(X-o)) for o, d in rays)
    return X, float(gap)


def mask_centroid(mask):
    """(u, v) centroid of a boolean mask in continuous pixel coordinates (pixel centres at +0.5), or None."""
    v, u = np.nonzero(mask)
    if len(u) == 0:
        return None
    return np.array([u.mean()+.5, v.mean()+.5])


def mask_box_centre(mask):
    v, u = np.nonzero(mask)
    if len(u) == 0:
        return None
    return np.array([(u.min()+u.max()+1)/2, (v.min()+v.max()+1)/2])


def carve(views, K, res, support_z, centre_xy, voxel=VOXEL_M, half=None, top=None):
    """Visual hull on the support plane: voxel centres (N, 3) inside every view's mask. views: (cam_pos, R_cam, mask).
    half / top: the carve box (default the module's CARVE_XY_M / CARVE_TOP_M, read at call time: task X5 widens it)."""
    half = CARVE_XY_M if half is None else half
    top = CARVE_TOP_M if top is None else top
    W, Hh = res
    xs = np.arange(centre_xy[0]-half, centre_xy[0]+half, voxel)
    ys = np.arange(centre_xy[1]-half, centre_xy[1]+half, voxel)
    zs = np.arange(support_z+voxel/2, support_z+top, voxel)
    P = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), -1).reshape(-1, 3)
    keep = np.ones(len(P), bool)
    for pos, Rc, m in views:
        Xc = (P-np.asarray(pos, float))@np.asarray(Rc, float)
        z = np.where(Xc[:, 2] > 1e-6, Xc[:, 2], np.nan)
        u, v = Xc[:, 0]/z*K[0, 0]+K[0, 2], Xc[:, 1]/z*K[1, 1]+K[1, 2]
        ok = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < W) & (v >= 0) & (v < Hh)
        inside = np.zeros(len(P), bool)
        inside[ok] = np.asarray(m, bool)[v[ok].astype(int), u[ok].astype(int)]
        keep &= inside
    return P[keep]


def hull_centre(tri_centre, voxels, support_z):
    """Task X3 estimate: x, y from the triangulated mask centroids; z = middle of the carved shape, which stands on
    the support (bottom = support_z, top = highest carved voxel). Also the carved height and footprint (m)."""
    if len(voxels) == 0:
        return None, None
    top = voxels[:, 2].max()+VOXEL_M/2
    est = np.r_[np.asarray(tri_centre, float)[:2], (support_z+top)/2]
    return est, dict(height_m=float(top-support_z), footprint_m=np.ptp(voxels[:, :2], 0).tolist(), n_voxels=int(len(voxels)))


def placements(oid, n, seed=0, shift=SHIFT_M):
    out = []
    for i in range(n):
        r = H.rng_for(seed, oid, i, 'stereo')
        out.append(dict(placement=i, shift_xy=r.uniform(-shift, shift, 2).tolist(), yaw_deg=float(r.uniform(0, 360))))
    return out


# ---------------------------------------------------------------- simulation
def object_mask(seg, seg_map, obj_idx):
    seg = np.asarray(seg).squeeze()
    ids = [i for i, k in seg_map.items()
           if (k[0] if isinstance(k, (tuple, list)) else k) == obj_idx]
    return np.isin(seg, ids)


def run_object(oid, a, mount, view, f_cases):
    from risk_mvp import objects as O
    from risk_mvp.scene import TABLE_TOP_Z
    O.download([oid])
    res = tuple(view['resolution'])
    sc = wrist_scene(oid, view, a.backend)
    cam = sc.cams[0]
    K = K_of(view)
    target = sc.center0.copy()
    target[2] = sc.center0[2]-sc.info['extent_m'][2]/2+NOMINAL_LIFT_M
    sc.reset()
    # the arm pose of each view (same for every placement: it does not know where the object is)
    best = None
    for roll in ROLLS_DEG:
        qs, errs = [], []
        for pos, R in view_cameras(target, views=VIEW_SETS[a.views], roll_deg=roll):
            wp, wq = wrist_for_camera(pos, R, mount)
            q, err = sc.ik(wp[None], wq[None])
            qs.append(q[0])
            errs.append(float(np.linalg.norm(np.asarray(err).reshape(-1)[:3])))
        if best is None or max(errs) < max(best[2]):
            best = (roll, qs, errs)
    roll, arm_qs, ik_errs = best
    if a.save_masks:                  # the object's convex hull about its box centre (object frame), for shape checks
        (a.out/'hulls').mkdir(parents=True, exist_ok=True)
        (a.out/'hulls'/f'{oid}.json').write_text(json.dumps(dict(
            object=oid, extent_m=list(map(float, sc.info['extent_m'])),
            hull_obj=np.round(np.asarray(sc.info['mesh'].convex_hull.vertices, float), 5).tolist())))
    rows = []
    for pl in placements(oid, a.placements, a.seed):
        sc.reset(center=(sc.center0+np.array([*pl['shift_xy'], 0.]))[None], yaw=np.deg2rad([pl['yaw_deg']]))
        sc.step(sc.target, SETTLE_TICKS)
        pose_c, pose_R = sc.object_pose()
        true_c = pose_c[0]
        rays_c, rays_b, views_out, imgs, carve_views = [], [], [], [], []
        for vi, q_arm in enumerate(arm_qs):
            q = sc.home.copy()
            q[:6] = q_arm
            sc.robot.set_dofs_position(q[None], sc.idx, zero_velocity=True)
            sc.step(q[None], 1)
            fc = sc.finger_contacts()                   # the hand must not touch the table or the object while looking
            touch_table = float(fc['table_robot_N'][0])
            touch_obj = float(fc['other_robot_obj_N'][0]+sum(fc[f]['fn'][0] for f in sc.finger_link))
            wp, wq = sc.wrist_pose()
            cpos, Rc = camera_from_wrist(wp[0], wq[0], mount)
            cam.set_pose(pos=cpos, lookat=cpos+Rc[:, 2], up=-Rc[:, 1])
            out = cam.render(rgb=True, segmentation=True, force_render=True)
            rgb, seg = np.asarray(out[0]).squeeze(), out[2]
            mask = object_mask(seg, sc.scene.segmentation_idx_dict, sc.obj.idx)
            c, bx = mask_centroid(mask), mask_box_centre(mask)
            true_px = project(K, cpos, Rc, true_c[None])[0]
            T = np.asarray(cam.transform, float).reshape(-1, 4, 4)[0]      # Genesis camera pose (OpenGL axes)
            pose_check = float(max(np.abs(T[:3, 3]-cpos).max(), np.abs(T[:3, 0]-Rc[:, 0]).max(),
                                   np.abs(T[:3, 1]+Rc[:, 1]).max(), np.abs(T[:3, 2]+Rc[:, 2]).max()))
            border = bool(mask.any() and (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()))
            if a.save_masks:
                save_mask(a.out/'masks'/f'{oid}_{pl["placement"]}_v{vi}.png', mask)
            views_out.append(dict(view=vi, cam_pos=cpos.tolist(), R_cam=Rc.tolist(), mask_px=int(mask.sum()), touches_border=border,
                                  centroid_px=None if c is None else c.tolist(),
                                  true_centre_px=true_px.tolist(),
                                  centroid_off_px=None if c is None else float(np.linalg.norm(c-true_px)),
                                  genesis_pose_check=pose_check, hand_table_N=touch_table, hand_object_N=touch_obj))
            carve_views.append((cpos, Rc, mask))
            if c is not None:
                rays_c.append(pixel_ray(K, cpos, Rc, c))
                rays_b.append(pixel_ray(K, cpos, Rc, bx))
            imgs.append((rgb, mask, c, true_px))
        moved_mm = float(np.linalg.norm(sc.object_pose()[0][0]-true_c)*1e3)
        support_z = float(TABLE_TOP_Z+(sc.info.get('stand') or {}).get('lift', 0.))
        row = dict(object=oid, split=next(s for s, ids in H.SPLITS.items() if oid in ids), **pl, views_set=a.views,
                   roll_deg=roll, object_moved_mm=moved_mm,
                   true_height_m=float(np.ptp((np.asarray(sc.info['mesh'].convex_hull.vertices, float)@pose_R[0].T)[:, 2])),
                   K=K.tolist(), resolution=list(res), table_top_z=float(TABLE_TOP_Z), stand_lift_m=float((sc.info.get('stand') or {}).get('lift', 0.)), object_R=pose_R[0].tolist(),
                   ik_err_m=ik_errs, true_centre=true_c.tolist(), views=views_out,
                   baseline_m=float(np.linalg.norm(np.subtract(views_out[0]['cam_pos'], views_out[1]['cam_pos']))))
        if len(rays_c) == 2:
            for name, rays in (('centroid', rays_c), ('box', rays_b)):
                X, gap = triangulate(rays)
                e = X-true_c
                row[name] = dict(est=X.tolist(), err_mm=float(np.linalg.norm(e)*1e3), err_xy_mm=float(np.linalg.norm(e[:2])*1e3),
                                 err_z_mm=float(e[2]*1e3), ray_gap_mm=gap*1e3)
            est, shape = hull_centre(np.array(row['centroid']['est']), carve(carve_views, K, res, support_z,
                                                                              row['centroid']['est'][:2]), support_z)
            if est is not None:
                e = est-true_c
                row['hull_z'] = dict(est=est.tolist(), err_mm=float(np.linalg.norm(e)*1e3), err_xy_mm=float(np.linalg.norm(e[:2])*1e3),
                                     err_z_mm=float(e[2]*1e3), **shape)
        else:
            row['error'] = 'object not seen in both views'
        f_cases.write(json.dumps(row)+'\n')
        f_cases.flush()
        rows.append(row)
        print(oid, pl['placement'], 'centroid', row.get('centroid', {}).get('err_mm', row.get('error')),
              'hull_z', row.get('hull_z', {}).get('err_mm'), flush=True)
        if pl['placement'] < a.images:
            save_views(a.out/'images'/f'{oid}_{pl["placement"]}.png', imgs)
    return rows


# ---------------------------------------------------------------- task X4: the grasp program on located centres
def arm_poses(sc, target, mount, views):
    """Arm joints of each view (best roll); the same for every placement."""
    best = None
    for roll in ROLLS_DEG:
        qs, errs = [], []
        for pos, R in view_cameras(target, views=views, roll_deg=roll):
            wp, wq = wrist_for_camera(pos, R, mount)
            q, err = sc.ik(wp[None], wq[None])
            qs.append(q[0])
            errs.append(float(np.linalg.norm(np.asarray(err).reshape(-1)[:3])))
        if best is None or max(errs) < max(best[2]):
            best = (roll, qs, errs)
    return best


def look(sc, cam, K, res, arm_qs, mount, support_z):
    """Move the camera to each view, mask the object, triangulate and carve: (estimate, shape, per-view info)."""
    views, rays, info = [], [], []
    for q_arm in arm_qs:
        q = sc.home.copy()
        q[:6] = q_arm
        sc.robot.set_dofs_position(q[None], sc.idx, zero_velocity=True)
        sc.step(q[None], 1)
        fc = sc.finger_contacts()
        wp, wq = sc.wrist_pose()
        cpos, Rc = camera_from_wrist(wp[0], wq[0], mount)
        cam.set_pose(pos=cpos, lookat=cpos+Rc[:, 2], up=-Rc[:, 1])
        out = cam.render(rgb=True, segmentation=True, force_render=True)
        mask = object_mask(out[2], sc.scene.segmentation_idx_dict, sc.obj.idx)
        c = mask_centroid(mask)
        info.append(dict(mask_px=int(mask.sum()), hand_table_N=float(fc['table_robot_N'][0])))
        if c is None:
            return None, None, info
        views.append((cpos, Rc, mask))
        rays.append(pixel_ray(K, cpos, Rc, c))
    tri, _ = triangulate(rays)
    est, shape = hull_centre(tri, carve(views, K, res, support_z, tri[:2]), support_z)
    return est, shape, info


def cmd_locate(a):
    """Located centre of every layout harness.layouts would grasp (same objects, seed, layouts) -> estimates.json."""
    from cameras import load_camera_views
    from risk_mvp import objects as O
    from risk_mvp.scene import TABLE_TOP_Z
    view = load_camera_views()[0]['wrist']
    mount = mount_of(view)
    res = tuple(view['resolution'])
    K = K_of(view)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out/'estimates.json'
    est = json.loads(path.read_text()) if path.exists() else {}
    seed = H.SPLIT_SEED[a.split] if a.seed is None else a.seed
    for oid in a.objects or H.SPLITS[a.split]:
        if oid in est:
            continue
        O.download([oid])
        sc = wrist_scene(oid, view, a.backend)
        target = sc.center0.copy()
        target[2] = sc.center0[2]-sc.info['extent_m'][2]/2+NOMINAL_LIFT_M
        sc.reset()
        roll, arm_qs, ik_errs = arm_poses(sc, target, mount, VIEW_SETS[a.views])
        support_z = float(TABLE_TOP_Z+(sc.info.get('stand') or {}).get('lift', 0.))
        rows = {}
        for l in H.layouts(oid, a.layouts, seed):
            centre = sc.center0+np.array([*l['shift_xy'], 0.])          # = SimRunner.centers[layout]
            sc.reset(center=centre[None], yaw=np.deg2rad([l['yaw_deg']]))
            sc.step(sc.target, SETTLE_TICKS)
            settled = sc.object_pose()[0][0]
            e, shape, info = look(sc, sc.cams[0], K, res, arm_qs, mount, support_z)
            rows[str(l['layout'])] = dict(layout=l['layout'], nominal_centre=centre.tolist(), settled_centre=settled.tolist(),
                                          est=None if e is None else e.tolist(), shape=shape, views=info,
                                          err_mm=None if e is None else float(np.linalg.norm(e-settled)*1e3))
        est[oid] = dict(views_set=a.views, seed=seed, roll_deg=roll, ik_err_m=ik_errs, layouts=rows)
        errs = [r['err_mm'] for r in rows.values() if r['err_mm'] is not None]
        print(oid, f'located {len(errs)}/{len(rows)}, mean error {np.mean(errs):.1f} mm' if errs else 'not located', flush=True)
        path.write_text(json.dumps(est))


def install_located_centres(est_path):
    """Patch harness.api.observe: the measured centre becomes the located one (the surface points keep their noise and
    move with it, as api.observe builds them about the measured centre). Unlocated layouts keep the true centre +
    noise and are listed in the returned report."""
    from risk_mvp.frontend import api
    est = json.loads(Path(est_path).read_text())
    table = {}
    for oid, d in est.items():
        for r in d['layouts'].values():
            table[tuple(np.round(r['nominal_centre'], 6))] = (oid, r['layout'], r['est'])
    real = api.observe
    report = dict(located=0, not_located=[])

    def observe(true_center, hull_world, rng, attempt=0):
        o = real(true_center, hull_world, rng, attempt)
        hit = table.get(tuple(np.round(np.asarray(true_center, float), 6)))
        if hit is None:
            raise KeyError(f'no located centre for {np.round(true_center, 4)} (run locate with the same split / seed / layouts)')
        oid, layout, e = hit
        if e is None:
            report['not_located'].append((oid, layout))
            return o
        shift = np.asarray(e, float)-o['center']
        o['center'] = np.asarray(e, float)
        o['points'] = o['points']-shift
        report['located'] += 1
        return o
    api.observe = observe
    return report


def cmd_grasp(a):
    """eval_stages.py with the located centres (its own arguments after --)."""
    from risk_mvp.frontend import eval_stages
    report = install_located_centres(Path(a.estimates)/'estimates.json')
    sys.argv = ['eval_stages.py']+a.rest
    eval_stages.main()
    out = Path(a.rest[a.rest.index('--out')+1])
    (out/'located_report.json').write_text(json.dumps(report))
    print('located observations', report['located'], 'not located', len(report['not_located']), flush=True)


def save_mask(path, mask):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(mask, bool)).save(path)


def save_views(path, imgs):
    from PIL import Image, ImageDraw
    path.parent.mkdir(parents=True, exist_ok=True)
    tiles = []
    for rgb, mask, c, true_px in imgs:
        im = Image.fromarray(np.asarray(rgb)[..., :3].astype(np.uint8))
        edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
        arr = np.asarray(im).copy()
        arr[edge] = (0, 255, 0)
        im = Image.fromarray(arr)
        d = ImageDraw.Draw(im)
        for p, col in ((c, (0, 255, 0)), (true_px, (255, 0, 0))):
            if p is not None:
                d.ellipse([p[0]-4, p[1]-4, p[0]+4, p[1]+4], outline=col, width=2)
        tiles.append(im)
    W = sum(t.width for t in tiles)
    out = Image.new('RGB', (W, max(t.height for t in tiles)))
    x = 0
    for t in tiles:
        out.paste(t, (x, 0))
        x += t.width
    out.save(path)


def cmd_run(a):
    from cameras import load_camera_views
    view = load_camera_views()[0]['wrist']
    mount = mount_of(view)
    a.out.mkdir(parents=True, exist_ok=True)
    done = set()
    cases = a.out/'cases.jsonl'
    if cases.exists():
        done = {json.loads(l)['object'] for l in cases.read_text().splitlines() if l.strip()}
    with open(cases, 'a') as f:
        for oid in a.objects:
            if oid in done:
                continue
            try:
                run_object(oid, a, mount, view, f)
            except Exception as ex:          # noqa: BLE001  keep going; the reason is uploaded
                import traceback
                (a.out/f'{oid}_error.txt').write_text(traceback.format_exc())
                print(oid, 'error', ex, flush=True)
    cmd_table(a)


METHODS = ('centroid', 'box', 'hull_z')


def summarize(rows, pass_mm=PASS_MM):
    out = {}
    for oid in dict.fromkeys(r['object'] for r in rows):
        rs = [r for r in rows if r['object'] == oid]
        s = dict(n=len(rs), seen=len([r for r in rs if 'centroid' in r]))
        for m in METHODS:
            ok = [r for r in rs if m in r]
            e = np.array([r[m]['err_mm'] for r in ok])
            s[m] = dict(mean_mm=float(e.mean()) if len(e) else None, max_mm=float(e.max()) if len(e) else None,
                        pass_rate=float((e <= pass_mm).sum()/len(rs)) if rs else None,
                        mean_xy_mm=float(np.mean([r[m]['err_xy_mm'] for r in ok])) if ok else None,
                        mean_z_mm=float(np.mean([r[m]['err_z_mm'] for r in ok])) if ok else None)
        out[oid] = s
    out['ALL'] = dict(n=len(rows), seen=len([r for r in rows if 'centroid' in r]), **{m: dict(
        mean_mm=float(np.mean([r[m]['err_mm'] for r in rows if m in r])) if any(m in r for r in rows) else None,
        max_mm=float(np.max([r[m]['err_mm'] for r in rows if m in r])) if any(m in r for r in rows) else None,
        pass_rate=float(sum(r[m]['err_mm'] <= pass_mm for r in rows if m in r)/max(len(rows), 1))) for m in METHODS})
    return out


def cmd_table(a):
    rows = [json.loads(l) for l in (a.out/'cases.jsonl').read_text().splitlines() if l.strip()]
    s = summarize(rows)
    (a.out/'X.json').write_text(json.dumps(s, indent=1))
    lines = [f'two-view triangulation, error to the true centre (mm); pass = <= {PASS_MM:.0f} mm (unseen counts as fail)',
             f'{"object":28s} {"n":>3s} {"seen":>4s} | {"centroid mean":>13s} {"max":>6s} {"xy":>5s} {"z":>6s} {"pass":>5s} | '
             f'{"hull_z mean":>11s} {"max":>6s} {"xy":>5s} {"z":>6s} {"pass":>5s}']
    f = lambda v, w=6, p=1: f'{v:{w}.{p}f}' if v is not None else ' '*(w-1)+'-'
    for oid, v in s.items():
        c, b = v['centroid'], v.get('hull_z') or {}
        pr = lambda d: f(100*d['pass_rate'], 4, 0)+'%' if d.get('pass_rate') is not None else '    -'
        lines.append(f'{oid:28s} {v["n"]:3d} {v["seen"]:4d} | {f(c["mean_mm"], 13)} {f(c["max_mm"])} '
                     f'{f(c.get("mean_xy_mm"), 5)} {f(c.get("mean_z_mm"))} {pr(c)} | '
                     f'{f(b.get("mean_mm"), 11)} {f(b.get("max_mm"))} {f(b.get("mean_xy_mm"), 5)} {f(b.get("mean_z_mm"))} {pr(b)}')
    chk = [v['genesis_pose_check'] for r in rows for v in r['views']]
    off = [v['centroid_off_px'] for r in rows for v in r['views'] if v['centroid_off_px'] is not None]
    lines.append(f'camera pose check (my pose vs Genesis, max abs): {max(chk):.2e}; mask centroid vs projected true '
                 f'centre: median {np.median(off):.1f} px, max {np.max(off):.1f} px')
    lines.append(f'baseline between the views: {np.mean([r["baseline_m"] for r in rows])*100:.1f} cm; '
                 f'IK error (max over views): {max(max(r["ik_err_m"]) for r in rows)*1e3:.1f} mm')
    hz = [r for r in rows if 'hull_z' in r]
    if hz:
        lines.append(f'carved height error (mean abs): {np.mean([abs(r["hull_z"]["height_m"]-r["true_height_m"]) for r in hz])*1e3:.1f} mm')
    vs = [v for r in rows for v in r['views']]
    if vs and 'hand_table_N' in vs[0]:
        lines.append(f'hand touching the table while looking: {sum(v["hand_table_N"] > 0 for v in vs)} / {len(vs)} views; '
                     f'touching the object: {sum(v["hand_object_N"] > 0 for v in vs)}; object moved > 1 mm: '
                     f'{sum(r.get("object_moved_mm", 0) > 1 for r in rows)} / {len(rows)} placements')
    (a.out/'X.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'table'):
        s = sub.add_parser(name)
        s.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/stereo_X')
        if name == 'run':
            s.add_argument('--objects', nargs='+', default=list(OBJECTS))
            s.add_argument('--placements', type=int, default=N_PLACEMENTS)
            s.add_argument('--images', type=int, default=2, help='save the views of the first N placements')
            s.add_argument('--save-masks', action='store_true',
                           help='task X2: every object mask as a 1-bit png, camera K / R in cases.jsonl, the hulls')
            s.add_argument('--seed', type=int, default=0)
            s.add_argument('--views', choices=sorted(VIEW_SETS), default='X', help='the two camera poses (task X3: H, J)')
            s.add_argument('--backend', default='gpu')
    lo = sub.add_parser('locate', help='task X4: located centre of every layout the grasp evaluation uses')
    lo.add_argument('--views', choices=sorted(VIEW_SETS), default='H')
    lo.add_argument('--split', choices=list(H.SPLITS), default='train')
    lo.add_argument('--objects', nargs='*')
    lo.add_argument('--layouts', type=int, default=24)
    lo.add_argument('--seed', type=int, default=None)
    lo.add_argument('--out', type=Path, required=True)
    lo.add_argument('--backend', default='gpu')
    g = sub.add_parser('grasp', help='task X4: eval_stages.py run with the located centres; its arguments after --')
    g.add_argument('--estimates', required=True, help='the locate --out directory')
    g.add_argument('rest', nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.cmd == 'grasp' and a.rest[:1] == ['--']:
        a.rest = a.rest[1:]
    dict(run=cmd_run, table=cmd_table, locate=cmd_locate, grasp=cmd_grasp)[a.cmd](a)


if __name__ == '__main__':
    main()
