"""Soft-object grasp test: force-controlled three-finger grasp and lift of an FEM ball, with a touch cue a
real robot can also measure.

Second version. The first one borrowed the rigid plum's snapshot joint pose and read finger forces from the
SAP impulses on the FEM vertices; the ball was never lifted: those vertex impulses are tiny and flicker
(not the full contact force) and the plum pose does not fit a ball. Now:
  pose       the rigid pregrasp search pose (pregrasp_search.py: tripod template palm offset, x shifted by
             the ball's half-width, plus a per-env grid offset dx/dy/dz). The tennis ball (a 33.5 mm sphere)
             gives the default offset. The hand is placed there open (arm by IK, no approach motion), the
             arm sag is corrected, then the episode follows pregrasp_search: close -> lift -> hold
  close      every finger flexes toward its limit until it touches; holds a light touch (0.2 N) until all
             three touch, then ramps over --ramp-s to thumb 2F, index F, middle F (anchored press, see run())
  force      per finger, from the SAP contact impulses on the finger's flexion joints (validated against
             servo torque in soft_probe.py): tau = J_c^T n f  ->  f = -(g . tau_sap)/|g|^2, g = J_c^T n.
             The FEM vertex impulses are used only to locate the contact point (impulse-weighted centroid
             of the pushed vertices nearest each finger)
  touch cue  per finger, fingertip travel along its inward normal since first contact minus the ball's
             own motion; stiffness = d force / d travel during the ramp (a robot gets the same from joint
             angles, joint torques and the object pose)
  damage     max principal compressive strain per element (rest vs now), weak cap vs the rest
A cap of elements around the index contact direction can be made softer (--weak-factor < 1): if touch can
find the weak spot, the index should feel a lower stiffness than the middle finger on the same ball.
Success per env: all three fingers touching at the end of the hold, ball raised > 70 % of --lift-m.

  python risk_mvp/soft_grasp.py --out outputs/risk_mvp/soft_grasp                     # grid around the pose
  python risk_mvp/soft_grasp.py --grid 0 --E 2e5 1e6 --weak-factor .3 --out outputs/risk_mvp/soft_grasp_weak
Writes summary.json, soft_grasp.png, frames_E*.png. Send back the console output, summary.json and the PNGs.
"""
from __future__ import annotations

import argparse
import itertools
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
TEMPLATE = ROOT/'configs/v1/demos/cuboid_tripod.json'
TEMPLATE_HALF_X = .045/2
# best pregrasp_search offset for 056_tennis_ball (CPU run of the default grid), m
TENNIS_OFFSET = (-.015, .005, -.0075)   # GPU sweep: held at force 1.5, 2 and 2.5 N


SHAPES = ('sphere', 'cube', 'cylinder', 'bun')


def object_mesh(a):
    """Watertight surface mesh of the soft object, centred at its bounding-box centre, and the height of that centre
    above the base. --radius is the half-width along the grasp (x), so the palm offset logic holds for every shape.
      sphere    ball of radius r, bottom cut flat by --flat-mm (a resting patch; a perfect FEM sphere rolls away)
      cube      2r x 2r x 1.8r block (sponge, cake)
      cylinder  upright, radius r, height 1.8r (bread roll on its end)
      bun       ellipsoid r x r x 0.65r, bottom cut flat (round bread)"""
    import trimesh
    r, h = a.radius, a.flat_mm/1000
    if a.shape.startswith('objaverse:'):                 # an Objaverse bread (risk_mvp/objaverse_assets.py)
        m = trimesh.load(ROOT/'configs/v1/objaverse_assets'/a.shape.split(':', 1)[1]/'textured.obj', force='mesh')
        if m.extents[0] > m.extents[1]:                  # narrow horizontal side along the grasp (x)
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [0, 0, 1]))
        m.apply_scale(a.shape_scale)
        m = voxel_resurface(m, .004*a.shape_scale)
    elif a.shape.startswith('softvt:'):                  # SoftVTBench object (risk_mvp/softvt_shapes.py)
        m = trimesh.load(ROOT/'configs/v1/softvt_shapes'/f"{a.shape.split(':', 1)[1]}.obj", force='mesh')
        m.apply_scale(a.shape_scale)
        m = voxel_resurface(m, .005*a.shape_scale)
    elif a.shape == 'sphere' or a.shape == 'bun':
        m = trimesh.creation.icosphere(subdivisions=3, radius=1.)
        v = m.vertices*np.array([r, r, r if a.shape == 'sphere' else .65*r])
        v[:, 2] = np.maximum(v[:, 2], v[:, 2].min()+h)       # flatten the cap below the cut (stays watertight)
        m = trimesh.Trimesh(v, m.faces, process=True)
    elif a.shape == 'cube':
        m = trimesh.creation.box(extents=(2*r, 2*r, 1.8*r))
    elif a.shape == 'cylinder':
        m = voxel_resurface(trimesh.creation.cylinder(radius=r, height=1.8*r, sections=64), .005)
    elif not a.shape.startswith(('softvt:', 'objaverse:')):
        raise ValueError(a.shape)
    if a.shape == 'cube':                                  # fine surface for the contact patches
        v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=.007)
        m = trimesh.Trimesh(v, f, process=True)
    lo, hi = m.bounds
    m.apply_translation(-(lo+hi)/2)
    return m, float((hi-lo)[2]/2)


def voxel_resurface(m, pitch):
    """Even, well-shaped surface triangles for TetGen: long thin facets (convex hulls, a cylinder's caps and sides)
    make it fail in recoversubfaces, subdivided or not. Marching cubes on a voxel grid, Taubin smoothing, then scaled
    back to the original size per axis (volume within ~10 %, edges slightly rounded)."""
    import trimesh
    ext = m.extents
    vox = m.voxelized(pitch=pitch).fill()
    m = vox.marching_cubes
    m.apply_transform(vox.transform)
    trimesh.smoothing.filter_taubin(m, iterations=30)
    m.apply_translation(-(m.bounds[0]+m.bounds[1])/2)
    m.apply_scale(ext/m.extents)
    return m


def boundary_vertices(el):
    """Vertices on faces that belong to exactly one tetrahedron."""
    faces = np.sort(np.concatenate([el[:, [0, 1, 2]], el[:, [0, 1, 3]], el[:, [0, 2, 3]], el[:, [1, 2, 3]]]), 1)
    u, cnt = np.unique(faces, axis=0, return_counts=True)
    return np.unique(u[cnt == 1])


def rigid_fit(P, Q):
    """Kabsch: R, t minimising |P R^T + t - Q|."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Wt = np.linalg.svd((P-pc).T@(Q-qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Wt.T@U.T))])
    R = Wt.T@D@U.T
    return R, qc-R@pc


class SoftScene:
    def __init__(self, a, E, offsets):
        import genesis as gs
        from build_assets import ARM_JOINTS, HAND_JOINTS, build
        from platform_asset import TABLE_TOP_Z
        from risk_mvp.force_ctrl import FINGER_JOINTS, FINGER_LINKS
        from risk_mvp.scene import BASE_FRICTION, HOME_ARM_DEG, KP, KV, OBJECT_XY
        self.a, self.gs = a, gs
        self.N = N = len(offsets)
        self.batched = N > 1
        model, _ = build()
        self.floor = TABLE_TOP_Z
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=a.dt, substeps=1),
            rigid_options=gs.options.RigidOptions(enable_self_collision=False, enable_joint_limit=True),
            fem_options=gs.options.FEMOptions(use_implicit_solver=True, floor_height=TABLE_TOP_Z,
                                              damping_alpha=a.fem_alpha, damping_beta=a.fem_beta),
            # FEM self-contact must stay on: rigid-FEM detection uses the surface AABB tree built only with it
            coupler_options=gs.options.SAPCouplerOptions(rigid_floor_contact_type='none', rigid_rigid_contact_type='none'),
            show_viewer=False)
        self.robot = scene.add_entity(gs.morphs.URDF(file=str(model), fixed=True, pos=(0, 0, .2), merge_fixed_links=True,
                                                     links_to_keep=['right_hand_link', 'tool0']),
                                      # rigid-FEM friction = sqrt(FEM friction_mu * coup_friction); Genesis's default
                                      # coup_friction 0.1 gives only 0.28 with mu 0.8 and the ball slips out on the lift
                                      material=gs.materials.Rigid(friction=BASE_FRICTION, coup_friction=a.hand_mu))
        # A perfect FEM sphere on the floor has no rolling resistance and drifts away (34 mm in 0.7 s before any
        # finger touched it): the bottom is cut flat by --flat-mm (a resting patch, like a fruit's)
        m, hz = object_mesh(a)                                 # centred mesh; hz = centre height above its base
        self.halfx = float(m.extents[0]/2)                     # half-width along the grasp
        self.center0 = np.array([*OBJECT_XY, TABLE_TOP_Z+hz+.0003])
        rho = a.rho if a.rho else a.mass_kg/m.volume
        self.mass_kg = rho*m.volume
        path = Path(a.out)/f'{a.shape}_r{a.radius*1000:.1f}_flat{a.flat_mm:.1f}.obj'
        m.export(path)
        morph = gs.morphs.Mesh(file=str(path), pos=tuple(self.center0), scale=1., maxvolume=a.maxvolume)
        self.ball = scene.add_entity(morph,
                                     material=gs.materials.FEM.Elastic(E=E, nu=a.nu, rho=rho, model='linear_corotated',
                                                                       friction_mu=a.mu))
        self.cams = [scene.add_camera(res=(480, 360), pos=tuple(self.center0+np.array(off)),
                                      lookat=tuple(self.center0+np.array(la)), fov=40, GUI=False)
                     for off, la in (((.20, -.30, .16), (0, 0, .03)), ((-.05, -.34, .06), (-.02, 0, .03)))]
        scene.build(n_envs=N) if self.batched else scene.build()
        self.scene = scene
        r = self.robot
        self.names = ARM_JOINTS+HAND_JOINTS
        self.idx = [r.get_joint(n).dofs_idx_local[0] for n in self.names]
        self.arm_idx = self.idx[:6]
        self.dof0 = r.dof_start
        spec = json.loads(TEMPLATE.read_text())
        self.spec = spec
        self.cols = {f: [self.names.index(j) for j in FINGER_JOINTS[f]] for f in FINGERS}
        kp, kv = np.tile(np.array(KP, float), (N, 1)), np.tile(np.array(KV, float), (N, 1))
        g = float(spec.get('grip_gain', 1.))
        flex = [c for f in FINGERS for c in self.cols[f]]
        kp[:, flex] *= g
        kv[:, flex] *= np.sqrt(g)*a.finger_kv_scale
        self.kp = kp
        r.set_dofs_kp(kp[0], self.idx)          # gains are shared across envs (no batch_dofs_info)
        r.set_dofs_kv(kv[0], self.idx)
        import xml.etree.ElementTree as ET
        xml = ET.parse(model).getroot()
        self.effort = np.array([float(xml.find(f"joint[@name='{n}']/limit").get('effort')) for n in self.names])
        r.set_dofs_force_range(-self.effort, self.effort, self.idx)
        lo, hi = r.get_dofs_limit(self.idx)
        self.lower, self.upper = to_np(lo).reshape(-1, 18)[0], to_np(hi).reshape(-1, 18)[0]
        self.links = {f: r.get_link(FINGER_LINKS[f]) for f in FINGERS}
        self.wrist = r.get_link('right_hand_link')
        self.n_ctrl = int(round(1/60/a.dt))
        self.home = np.r_[np.deg2rad(HOME_ARM_DEG), np.zeros(12)]
        self.rest = self.verts()[0]
        self.el = to_np(self.ball.get_el2v()).astype(int).reshape(-1, 4)
        self.v0 = getattr(self.ball, 'v_start', 0)
        self.surf = boundary_vertices(self.el)                 # surface nodes of the tet mesh (any shape)
        # palm pose: template offset, x shifted by the half-width difference, plus the per-env offset
        self.palm_offset = np.asarray(spec['palm_offset_m'])+np.array([self.halfx-TEMPLATE_HALF_X, 0, 0])
        self.align = self.center0+self.palm_offset+np.asarray(offsets)
        self.quat = np.tile(np.asarray(spec['palm_quaternion_wxyz'], float), (N, 1))
        self.open_h, self.closed_h = np.asarray(spec['open_hand_rad']), np.asarray(spec['closed_hand_rad'])
        self.target = np.tile(self.home, (N, 1))

    def io(self, x):
        """Genesis wants (N, ...) inputs in a batched scene and unbatched ones with a single env."""
        x = np.asarray(x)
        return x if self.batched else x[0]

    def soften(self, direction, deg, factor):
        """Lamé parameters x factor in the cap of elements around `direction` (from the ball centre)."""
        cen = self.rest[self.el].mean(1)-self.rest.mean(0)
        d = np.asarray(direction, float)/np.linalg.norm(direction)
        cosang = (cen@d)/np.maximum(np.linalg.norm(cen, axis=1), 1e-9)
        self.weak = (cosang > np.cos(np.radians(deg))) & (np.linalg.norm(cen, axis=1) > .4*self.a.radius)
        z = self.rest[self.el].mean(1)[:, 2]
        zlo, zhi = self.rest[:, 2].min(), self.rest[:, 2].max()
        self.judged = z > zlo+.25*(zhi-zlo)                   # bottom elements touch the table: not judged
        if factor != 1:
            fem = self.scene.sim.fem_solver
            e0 = self.ball.el_start
            for name in ('mu', 'lam'):
                fld = getattr(fem.elements_i, name)
                v = fld.to_numpy()
                v[e0:e0+len(self.el)][self.weak] *= factor
                fld.from_numpy(v)

    # ---------------------------------------------------------------- state
    def verts(self):
        return to_np(self.ball.get_state().pos).reshape(self.N, -1, 3)

    def q(self):
        return to_np(self.robot.get_dofs_position(self.idx)).reshape(self.N, 18)

    def link_pos(self, f):
        return to_np(self.links[f].get_pos()).reshape(self.N, 3)

    def wrist_pos(self):
        return to_np(self.wrist.get_pos()).reshape(self.N, 3)

    def jac(self, f):
        J = to_np(self.robot.get_jacobian(self.links[f])).reshape(self.N, 6, -1)
        return J[:, :, [self.idx[i] for i in self.cols[f]]]

    def ik(self, pos):
        q = self.robot.inverse_kinematics(self.wrist, pos=self.io(np.asarray(pos, np.float32)),
                                          quat=self.io(self.quat.astype(np.float32)), dofs_idx_local=self.arm_idx,
                                          max_solver_iters=100, seed=0)
        return to_np(q).reshape(self.N, -1)[:, self.arm_idx]

    def place(self):
        """Arm at the palm pose (IK from home), hand open; no approach motion."""
        q = np.tile(self.home, (self.N, 1))
        self.robot.set_dofs_position(self.io(q), self.idx, zero_velocity=True)
        q[:, :6] = self.ik(self.align)
        q[:, 6:] = self.open_h
        self.robot.set_dofs_position(self.io(q), self.idx, zero_velocity=True)
        self.target = q.copy()
        self.robot.control_dofs_position(self.io(self.target), self.idx)

    def step(self, target):
        """One 60 Hz control tick. Returns (tau_c (N, 18): mean SAP contact generalized force on the robot
        joints, vimp (N, n_v, 3): summed contact impulse on the ball vertices)."""
        self.target = np.clip(target, self.lower, self.upper)
        self.robot.control_dofs_position(self.io(self.target), self.idx)
        cp = self.scene.sim.coupler
        h = cp.rigid_fem_contact
        tau = vimp = 0.
        self.pair_n = np.zeros((self.N, 3))
        self.pair_pos = np.zeros((self.N, 3, 3))
        self.pair_nrm = np.zeros((self.N, 3, 3))
        for _ in range(self.n_ctrl):
            self.scene.step()
            n = int(h.n_contact_pairs[None])
            if n:
                P = h.contact_pairs
                li = P.link_idx.to_numpy()[:n]
                bi = P.batch_idx.to_numpy()[:n] if self.batched else np.zeros(n, int)
                pos, nrm = P.contact_pos.to_numpy()[:n], P.normal.to_numpy()[:n]
                for i, f in enumerate(FINGERS):
                    m = li == self.links[f].idx
                    if m.any():
                        np.add.at(self.pair_n[:, i], bi[m], 1)
                        np.add.at(self.pair_pos[:, i], bi[m], pos[m])
                        np.add.at(self.pair_nrm[:, i], bi[m], nrm[m])
            d = np.asarray(cp.rigid_state_dof.impulse.to_numpy())
            d = d.reshape(self.N, -1) if d.shape[0] == self.N or not self.batched else d.T.reshape(self.N, -1)
            tau = tau+d[:, [self.dof0+i for i in self.idx]]
            v = np.asarray(cp.fem_state_v.impulse.to_numpy()).reshape(self.N, -1, 3)
            vimp = vimp+v[:, self.v0:self.v0+len(self.rest)]
        return tau/(self.n_ctrl*self.a.dt), vimp

    def finger_contacts(self, tau, vimp, J=None):
        """GraspScene.finger_contacts-like dict, from what a robot with fingertip touch pads can measure:
        has / point / normal from the SAP contact pairs on the finger's distal link over the last tick (pad
        contact), fn from the SAP joint impulses (--force-readout impulse, default) or from the servo torque
        kp*(target-q) projected on the contact normal (servo; biased by the finger weight). fn_imp is always logged."""
        from risk_mvp.force_ctrl import contact_jacobian
        V = self.verts()
        c = V.mean(1)
        J = J or {f: self.jac(f) for f in FINGERS}
        tau_servo = to_np(self.robot.get_dofs_control_force(self.idx)).reshape(self.N, 18)
        out = {}
        for i, f in enumerate(FINGERS):
            lp = self.link_pos(f)
            has = self.pair_n[:, i] > 0
            k = np.maximum(self.pair_n[:, i], 1)[:, None]
            pt = self.pair_pos[:, i]/k
            n = self.pair_nrm[:, i]/k
            # no pad contact: nearest ball surface vertex, normal to the centre (for logging only)
            near = V[np.arange(self.N)[:, None], self.surf[None, :]]
            j = np.linalg.norm(near-lp[:, None], axis=-1).argmin(1)
            pt = np.where(has[:, None], pt, near[np.arange(self.N), j])
            n = np.where(has[:, None], n, c-pt)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            fs, fi = np.zeros(self.N), np.zeros(self.N)
            G = np.zeros((self.N, len(self.cols[f])))
            for e in range(self.N):
                g = G[e] = contact_jacobian(J[f][e], lp[e], pt[e]).T@n[e]
                gg = max(g@g, 1e-12)
                fs[e] = (g@tau_servo[e, self.cols[f]])/gg
                fi[e] = -(g@tau[e, self.cols[f]])/gg
            fs, fi = np.clip(fs, 0, None)*has, np.clip(fi, 0, None)*has
            fn = fs if self.a.force_readout == 'servo' else fi
            out[f] = dict(fn=fn, fn_servo=fs, fn_imp=fi, point=pt, normal=n, has=has, pairs=self.pair_n[:, i].copy(), g=G)
        return out

    def frame(self):
        return np.concatenate([np.asarray(to_np(cm.render(rgb=True)[0]))[..., :3].astype(np.uint8) for cm in self.cams], 1)


def run(a, E, offsets):
    sc = SoftScene(a, E, offsets)
    N = sc.N
    sc.place()
    tau, vimp = sc.step(sc.target)
    for _ in range(int(.2*60)):                                         # ball settles, hand open
        tau, vimp = sc.step(sc.target)
    sag = sc.align-sc.wrist_pos()                                       # re-aim so the measured wrist lands on the pose
    q_fix = sc.ik(sc.align+sag)
    q_a = sc.target[:, :6].copy()
    for i in range(1, 11):
        t = sc.target.copy()
        t[:, :6] = q_a+(i/10)*(q_fix-q_a)
        tau, vimp = sc.step(t)
    c = sc.finger_contacts(tau, vimp)
    # reference for the deformation measures: the ball settled on the table (as SoftVTBench), so its own sag
    # under gravity is not counted as squeezing
    ref = sc.verts()
    diag = np.linalg.norm(np.ptp(ref, 1), axis=1)
    pre_touch = np.any([c[f]['has'] for f in FINGERS], 0)
    sc.soften(sc.link_pos('index')[0]-sc.verts()[0].mean(0), a.weak_deg, 1.)   # masks only; softened at index touch
    softened = a.weak_factor == 1
    flex = {c_ for f in FINGERS for c_ in sc.cols[f]}
    others = [k for k in range(6, 18) if k not in flex]
    sc.target[:, others] = sc.closed_h[[k-6 for k in others]]          # thumb rotation, abduction, ring, pinky
    fN = np.asarray(a.force_sweep, float) if a.force_sweep else np.full(N, a.force_N)   # per-env grip force
    fI = fN*(np.asarray(a.index_factors, float) if a.index_factors else 1.)          # index may press less
    goal_N = {'thumb': fN+fI, 'index': fI, 'middle': fN}                              # thumb balances both
    ticks = dict(close=int(a.close_s*60), lift=int(a.lift_s*60), hold=int(a.hold_s*60))
    ramp_ticks = max(1, int(a.ramp_s*60))
    # the lift waits until every env that touched has finished its force ramp and settled (soft balls are touched
    # late, as the pads sink in; lifting mid-ramp dropped them), at most --close-max-s
    settle_ticks, close_max = int(a.settle_s*60), int(max(a.close_max_s, a.close_s)*60)
    T = close_max+ticks['lift']+ticks['hold']
    names = []
    all_touch = np.full(N, -1)
    fsm = {f: np.zeros(N) for f in FINGERS}
    touched = {f: np.zeros(N, bool) for f in FINGERS}
    q0 = {f: np.zeros((N, 2)) for f in FINGERS}
    u = {f: np.zeros((N, 2)) for f in FINGERS}
    delta = {f: np.zeros(N) for f in FINGERS}
    log = {k: [] for k in ('fn', 'fn_imp', 'travel', 'dent', 'd_pct', 'smax', 's_weak', 's_rest', 'has', 'z', 'ramp', 'strain_weak', 'strain_rest')}
    first = [[None]*3 for _ in range(N)]
    frames, shots = [], {0, ticks['close']//2, ticks['close']-1, ticks['close']+ticks['lift']-1, T-1}
    q_arm0 = dq_lift = None
    t0 = time.time()
    k = -1
    while True:
        k += 1
        if len(names) == k and k >= ticks['close'] and 'lift' not in names:
            # an env whose fingers have not all touched yet is not ready either (it waits up to close_max)
            ready = (all_touch >= 0) & (k >= all_touch+ramp_ticks+settle_ticks)
            if ready.all() or k >= close_max:
                ticks['close'] = k
                names += ['lift']*ticks['lift']+['hold']*ticks['hold']
                T = len(names)
                shots |= {k-1, k+ticks['lift']-1, T-1}
        if len(names) == k:
            if 'lift' in names:
                break
            names.append('close')
        phase = names[k]
        J = {f: sc.jac(f) for f in FINGERS}
        c = sc.finger_contacts(tau, vimp, J)
        q = sc.q()
        touching = np.all([c[f]['has'] for f in FINGERS], 0)
        all_touch[touching & (all_touch < 0)] = k
        ramp = np.where(all_touch < 0, 0., np.clip((k-all_touch)/ramp_ticks, 0, 1))
        new = sc.target.copy()
        for i, f in enumerate(FINGERS):
            # Anchored press: until the pad first touches, the joint target closes at --close-speed; at first
            # touch the joint position q0 is stored and the target becomes q0 + delta*u (u = g/|g|, the joint
            # direction that pushes the pad into the ball). delta starts at --press-rad and integrates the
            # force error slowly (--press-gain rad/s per N), never below --press-min, and keeps growing at
            # --close-speed while the pad has lost contact. A fixed target held the contact steadily (static
            # test); fast corrections on the impact spike pulled the fingers off the ball.
            cols = sc.cols[f]
            goal = a.touch_N*(2 if f == 'thumb' else 1)*(1-ramp)+ramp*goal_N[f]
            has = c[f]['has']
            new_touch = has & ~touched[f]
            if new_touch.any():
                g = c[f]['g'][new_touch]
                q0[f][new_touch] = q[new_touch][:, cols]
                u[f][new_touch] = g/np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
                delta[f][new_touch] = a.press_rad
                touched[f] |= new_touch
            fsm[f] = np.where(has, a.force_smooth*fsm[f]+(1-a.force_smooth)*c[f]['fn'], fsm[f])
            # --yield-gain: until all three pads touch, a pad that touches yields to its force error with this gain
            # and may back off to --yield-min (the first pad no longer holds still while the others push the light
            # object into it: that pinch overshot the thumb force 1.5-2.5x on the breads)
            pre = (all_touch < 0) if a.yield_gain else np.zeros(N, bool)
            gain = np.where(pre, a.yield_gain or 0., a.press_gain)
            d_dot = np.where(has, gain*(goal-fsm[f]), a.close_speed)
            delta[f] = np.clip(delta[f]+d_dot/60, np.where(pre, a.yield_min, a.press_min), .6)
            closing = np.minimum(new[:, cols]+a.close_speed/60, sc.upper[cols])
            pressing = q0[f]+delta[f][:, None]*u[f]
            new[:, cols] = np.clip(np.where(touched[f][:, None], pressing, closing), sc.lower[cols], sc.upper[cols])
        if phase == 'lift':
            if dq_lift is None:
                q_arm0 = sc.target[:, :6].copy()
                dq_lift = sc.ik(sc.align+sag+np.array([0, 0, a.lift_m]))-sc.ik(sc.align+sag)
            s = (k-ticks['close']+1)/ticks['lift']
            new[:, :6] = q_arm0+(s*s*(3-2*s))*dq_lift
        elif phase == 'hold':
            new[:, :6] = q_arm0+dq_lift
        tau, vimp = sc.step(new)
        # log
        V = sc.verts()
        cb = V.mean(1)
        if not softened and c['index']['has'][0]:
            # the weak cap is centred where the index first lands (env 0), in the ball's rest frame
            R, _ = rigid_fit(sc.rest, V[0])
            sc.soften(R.T@(c['index']['point'][0]-cb[0]), a.weak_deg, a.weak_factor)
            softened = True
            print(f'  softened {int(sc.weak.sum())} elements x{a.weak_factor} around the index contact')
        dent = np.zeros((N, 3))
        d_pct = np.zeros(N)
        for e in range(N):
            R, tr = rigid_fit(ref[e], V[e])
            # SoftVTBench's deformation measure: 100 RMS(rigid-aligned node displacement) / rest bbox diagonal
            dv = V[e]-(ref[e]@R.T+tr)
            d_pct[e] = 100*np.sqrt(np.mean(dv*dv))/diag[e]
            disp = V[e, sc.surf]-(ref[e, sc.surf]@R.T+tr)               # non-rigid displacement of surface vertices
            for i, f in enumerate(FINGERS):
                if c[f]['has'][e]:
                    near = np.linalg.norm(V[e, sc.surf]-c[f]['point'][e], axis=1) < .008
                    if near.any():
                        dent[e, i] = max(0., float((disp[near]@c[f]['normal'][e]).max()))
        log['dent'].append(dent)
        log['d_pct'].append(d_pct)
        trav = np.zeros((N, 3))
        for i, f in enumerate(FINGERS):
            lp = sc.link_pos(f)
            for e in range(N):
                if first[e][i] is None and c[f]['has'][e]:
                    first[e][i] = (lp[e].copy(), cb[e].copy(), c[f]['normal'][e].copy())
                if first[e][i] is not None:
                    lp0, cb0, n0 = first[e][i]
                    trav[e, i] = ((lp[e]-lp0)-(cb[e]-cb0))@n0
        st = element_strain(sc.rest, V[0], sc.el)
        # local damage per env: max compressive strain of the (non-bottom) elements relative to the settled ball
        se = [element_strain(ref[e], V[e], sc.el) for e in range(N)]
        log['smax'].append(np.array([x[sc.judged].max() for x in se]))
        wj, rj = sc.weak & sc.judged, ~sc.weak & sc.judged          # region strains: the cap around the index / the rest
        log['s_weak'].append(np.array([x[wj].max() if wj.any() else 0. for x in se]))
        log['s_rest'].append(np.array([x[rj].max() for x in se]))
        log['fn'].append(np.stack([c[f]['fn'] for f in FINGERS], 1))
        log['has'].append(np.stack([c[f]['has'] for f in FINGERS], 1))
        log['fn_imp'].append(np.stack([c[f]['fn_imp'] for f in FINGERS], 1))
        log['travel'].append(trav)
        log['z'].append(cb[:, 2]-sc.center0[2])
        log['ramp'].append(ramp)
        log['strain_weak'].append(float(st[sc.weak & sc.judged].max()) if (sc.weak & sc.judged).any() else 0.)
        log['strain_rest'].append(float(st[~sc.weak & sc.judged].max()))
        if k in shots and not a.no_render:
            try:
                frames.append(sc.frame())
            except Exception as exc:                  # noqa: BLE001
                print('render failed:', exc, flush=True)
                a.no_render = True
        if a.debug and k % 5 == 0:
            ts = to_np(sc.robot.get_dofs_control_force(sc.idx)).reshape(N, 18)[0]
            print('   dbg', {f: dict(g=np.round(c[f]['g'][0], 4).tolist(), tau_servo=np.round(ts[sc.cols[f]], 4).tolist(),
                                   tau_imp=np.round(tau[0, sc.cols[f]], 4).tolist(), lead=np.round(sc.target[0, sc.cols[f]]-sc.q()[0, sc.cols[f]], 4).tolist(),
                                   pairs=int(c[f]['pairs'][0])) for f in FINGERS}, flush=True)
        if k % 20 == 0 or k == T-1:
            e = 0
            npair = sc.pair_n[e].astype(int)
            xy = 1000*np.linalg.norm(cb[e, :2]-sc.center0[:2])
            print(f'  E {E:.0e} {phase:6s} t {k/60:4.2f}s  env0 fn {np.round(log["fn"][-1][e], 2)} (impulse {np.round(log["fn_imp"][-1][e], 2)})  touch {log["has"][-1][e].astype(int)}'
                  f'  travel mm {np.round(trav[e]*1000, 2)}  ball dz mm {1000*log["z"][-1][e]:5.1f}  xy shift mm {xy:4.1f}  pad pairs {npair}'
                  f'  | all envs dz mm {np.round(1000*log["z"][-1], 1)}  ({(time.time()-t0)/(k+1):.1f} s/tick)', flush=True)
    out = {k: np.asarray(v) for k, v in log.items()}
    out['phase'] = np.array(names)
    out['offsets'] = np.asarray(offsets)
    if frames:
        from PIL import Image
        Image.fromarray(np.concatenate(frames, 0)).save(a.out/f'frames_E{E:.0e}.png')
    # per env: success, stiffness per finger during the ramp (slope of force vs travel)
    envs = []
    for e in range(N):
        ramping = (out['ramp'][:, e] > 0) & (out['ramp'][:, e] < 1) | (np.roll(out['ramp'][:, e], 1) < 1) & (out['ramp'][:, e] >= 1)
        ramping &= out['phase'] == 'close'
        stiff = {}
        for i, f in enumerate(FINGERS):
            x, y = out['travel'][ramping, e, i]*1000, out['fn'][ramping, e, i]
            stiff[f] = float(np.polyfit(x, y, 1)[0]) if ramping.sum() > 5 and np.ptp(x) > 1e-3 else None
        hold = out['phase'] == 'hold'
        lifted = float(out['z'][-1, e])
        ok = bool(out['has'][-1, e].all() and lifted > .7*a.lift_m and not pre_touch[e])
        envs.append(dict(env=e, offset_mm=(np.asarray(offsets[e])*1000).round(1).tolist(), success=ok,
                         force_N=float(a.force_sweep[e]) if a.force_sweep else a.force_N,
                         index_factor=float(a.index_factors[e]) if a.index_factors else 1.,
                         lifted_mm=lifted*1000, pre_touch=bool(pre_touch[e]),
                         all_touch_s=float(all_touch[e]/60) if all_touch[e] >= 0 else None,
                         hold_fn_N=out['fn'][hold, e].mean(0).round(3).tolist(),
                         hold_touch_frac=out['has'][hold, e].mean(0).round(2).tolist(),
                         stiffness_N_per_mm=stiff,
                         d_peak_pct=float(out['d_pct'][:, e].max()),
                         d_hold_pct=float(out['d_pct'][hold, e].mean()),
                         strain_peak=float(out['smax'][:, e].max()),
                         strain_hold=float(out['smax'][hold, e].mean()),
                         strain_hold_weak=float(out['s_weak'][hold, e].mean()),
                         strain_hold_rest=float(out['s_rest'][hold, e].mean()),
                         strain_peak_weak=float(out['s_weak'][:, e].max()),
                         strain_peak_rest=float(out['s_rest'][:, e].max()),
                         R_max=float(out['d_pct'][:, e].max()/a.tau_pct) if a.tau_pct else None,
                         dsr=bool(ok and out['d_pct'][:, e].max() <= a.tau_pct) if a.tau_pct else None,
                         hold_dent_mm=(out['dent'][hold, e].mean(0)*1000).round(3).tolist(),
                         hold_force_per_dent_N_per_mm=[round(float(out['fn'][hold, e, i].mean()/(1000*out['dent'][hold, e, i].mean())), 3)
                                                       if out['dent'][hold, e, i].mean() > 1e-5 else None for i in range(3)]))
    info = dict(E=E, n_envs=N, mass_g=round(sc.mass_kg*1000, 1), s_per_tick=(time.time()-t0)/T, envs=envs,
                max_strain_weak_env0=float(out['strain_weak'].max()), max_strain_rest_env0=float(out['strain_rest'].max()),
                weak_elements=int(sc.weak.sum()), n_elements=len(sc.el), n_vertices=len(sc.rest))
    np.savez(a.out/f'grasp_E{E:.0e}.npz', **out)
    return out, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/soft_grasp')
    ap.add_argument('--E', type=float, nargs='*', default=[5e5])
    ap.add_argument('--nu', type=float, default=.45)
    ap.add_argument('--mass-kg', type=float, default=.058, help='ball mass (tennis ball 58 g)')
    ap.add_argument('--rho', type=float, default=None, help='density kg/m^3 (overrides --mass-kg)')
    ap.add_argument('--softvt', default=None, help='SoftVTBench material from configs/v1/softvtbench_materials.json '
                    '(e.g. pastry005): sets E, nu, rho and the deformation tolerance tau (%% of bbox diagonal)')
    ap.add_argument('--force-sweep', type=float, nargs='*', default=None,
                    help='one env per index/middle force (thumb 2x) at --offset: tolerance calibration sweep')
    ap.add_argument('--settle-s', type=float, default=.25, help='hold the full force this long before the lift')
    ap.add_argument('--close-max-s', type=float, default=4., help='lift at the latest after this, even mid-ramp')
    ap.add_argument('--index-factors', type=float, nargs='*', default=None,
                    help='per env (with --force-sweep): index target = force x factor; thumb = middle + index')
    ap.add_argument('--jitter-mm', type=float, default=0., help='random palm offset per env (uniform +-), mm')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tau-pct', type=float, default=None, help='deformation tolerance for R_max / DSR')
    ap.add_argument('--mu', type=float, default=.8, help='ball friction_mu')
    ap.add_argument('--hand-mu', type=float, default=.8, help='hand coup_friction (contact mu = sqrt(mu*hand_mu))')
    ap.add_argument('--radius', type=float, default=.0335, help='half-width along the grasp, m')
    ap.add_argument('--shape', default='sphere', help=f'{"|".join(SHAPES)} or softvt:<asset> (configs/v1/softvt_shapes)')
    ap.add_argument('--shape-scale', type=float, default=1., help='scale of a softvt: shape')
    ap.add_argument('--flat-mm', type=float, default=3., help='flat resting patch cut off the ball bottom (0: sphere)')
    ap.add_argument('--maxvolume', type=float, default=2e-7, help='tet size; smaller = finer mesh, slower')
    ap.add_argument('--offset', type=float, nargs=3, default=list(TENNIS_OFFSET), help='palm offset from the template, m')
    ap.add_argument('--grid', type=float, default=7.5, help='mm; envs at offset + {-g,0,g} in x and z (0: one env)')
    ap.add_argument('--weak-factor', type=float, default=1.)
    ap.add_argument('--weak-deg', type=float, default=35.)
    ap.add_argument('--touch-N', type=float, default=.2)
    ap.add_argument('--force-N', type=float, default=2.5, help='index/middle target after the ramp (thumb 2x)')
    ap.add_argument('--close-speed', type=float, default=.25, help='rad/s joint target speed before pad contact')
    ap.add_argument('--press-rad', type=float, default=.03, help='joint press depth past the first-touch pose')
    ap.add_argument('--press-gain', type=float, default=.02, help='press depth rate per N of force error, rad/s/N')
    ap.add_argument('--press-min', type=float, default=.02, help='press depth floor, rad (~1 N): the controller cannot let go')
    ap.add_argument('--yield-gain', type=float, default=None, help='press gain before all three pads touch (rad/s/N); '
                    'default: --press-gain, no yielding')
    ap.add_argument('--yield-min', type=float, default=-.05, help='press depth floor before all three pads touch, rad')
    ap.add_argument('--force-readout', choices=('servo', 'impulse'), default='impulse',
                    help='impulse: SAP contact impulse on the finger joints (only while the pad has contact); servo: '
                         'kp*(target-q), which here also carries the finger weight (palm down) and is biased')
    ap.add_argument('--force-smooth', type=float, default=.5, help='low-pass of the measured force for the admittance')
    ap.add_argument('--finger-kv-scale', type=float, default=3., help='finger joint damping x this (geared fingers)')
    ap.add_argument('--fem-alpha', type=float, default=0., help='FEM Rayleigh damping, mass-proportional (1/s)')
    ap.add_argument('--fem-beta', type=float, default=.01, help='FEM Rayleigh damping, stiffness-proportional (s)')
    ap.add_argument('--contact-min-N', type=float, default=.05)
    ap.add_argument('--close-s', type=float, default=2.5)
    ap.add_argument('--ramp-s', type=float, default=1.)
    ap.add_argument('--lift-s', type=float, default=1.)
    ap.add_argument('--hold-s', type=float, default=1.)
    ap.add_argument('--lift-m', type=float, default=.05)
    ap.add_argument('--dt', type=float, default=1/300)
    ap.add_argument('--debug', action='store_true')
    ap.add_argument('--no-render', action='store_true')
    ap.add_argument('--backend', default='gpu')
    a = ap.parse_args()
    if a.softvt:
        m = json.loads((Path(__file__).resolve().parents[1]/'configs/v1/softvtbench_materials.json').read_text())['materials'][a.softvt]
        a.E, a.nu, a.rho = [m['E']], m['nu'], m['rho']
        a.tau_pct = a.tau_pct or m['tau_pct']
        print(f'SoftVTBench {a.softvt}: E {m["E"]:.0f} Pa, nu {m["nu"]}, rho {m["rho"]} kg/m^3, tau {a.tau_pct} %')
    a.out.mkdir(parents=True, exist_ok=True)
    g = a.grid/1000
    offsets = [np.asarray(a.offset)+np.array([dx, 0, dz]) for dx, dz in itertools.product((-g, 0, g), (-g, 0, g))] \
        if g > 0 else [np.asarray(a.offset)]
    if a.force_sweep:                                      # one env per grip force, all at the same palm pose
        offsets = [np.asarray(a.offset)]*len(a.force_sweep)
    if a.jitter_mm > 0:                                    # independent repeats: small random palm offsets per env
        rng = np.random.default_rng(a.seed)
        offsets = [o+rng.uniform(-1, 1, 3)*a.jitter_mm/1000 for o in offsets]
    import genesis as gs
    gs.init(backend=getattr(gs, a.backend), precision='64', logging_level='warning')
    runs, info = {}, []
    for E in a.E:
        try:
            runs[E], inf = run(a, E, offsets)
            info.append(inf)
            print('done', json.dumps(inf), flush=True)
        except Exception as exc:                      # noqa: BLE001
            import traceback
            info.append(dict(E=E, error=f'{type(exc).__name__}: {exc}', trace=traceback.format_exc()[-2500:]))
            print(info[-1]['trace'], flush=True)
    (a.out/'summary.json').write_text(json.dumps(dict(config={k: (str(v) if isinstance(v, Path) else v)
                                                              for k, v in vars(a).items()}, runs=info), indent=1)+'\n')
    if runs:
        plot(runs, info, a)
    print('WROTE', a.out)


def plot(runs, info, a):
    import os
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(19, 4))
    for j, (E, r) in enumerate(runs.items()):
        inf = next(i for i in info if i.get('E') == E)
        ok = [d['success'] for d in inf['envs']]
        e = int(np.argmax(ok)) if any(ok) else 0              # show a successful env when there is one
        t = np.arange(len(r['fn']))/60
        for i, f in enumerate(FINGERS):
            axs[0].plot(t, r['fn'][:, e, i], color=f'C{j}', ls=['-', '--', ':'][i], label=f'E {E:.0e} {f} (env {e})')
            sel = (r['has'][:, e, i] > 0) & (r['phase'] != 'close')
            axs[1].scatter(r['dent'][sel, e, i]*1000, r['fn'][sel, e, i], s=8, color=f'C{i}', marker='os^'[i],
                           label=f'{f}'+(' (weak side)' if f == 'index' and a.weak_factor != 1 else ''))
        axs[2].plot(t, r['strain_weak'], color=f'C{j}', label=f'E {E:.0e} weak cap (env 0)')
        axs[2].plot(t, r['strain_rest'], color=f'C{j}', ls='--', label=f'E {E:.0e} rest (env 0)')
        for n in range(r['z'].shape[1]):
            axs[3].plot(t, r['z'][:, n]*1000, color=f'C{j}', alpha=1 if ok[n] else .35,
                        label=f'E {E:.0e}' if n == 0 else None)
    nc = int((runs[next(iter(runs))]['phase'] == 'close').sum())
    for ax in (axs[0], axs[2], axs[3]):
        ax.axvline(nc/60, color='k', lw=.5)
    axs[0].set(xlabel='s (close | lift | hold)', ylabel='normal force on the ball (N)', title='finger forces (joint impulse readout)')
    axs[1].set(xlabel='dent depth under the finger (mm, ball surface vs its rigid fit)', ylabel='force (N)',
               title='touch cue, lift + hold: force / dent = local stiffness')
    axs[2].set(xlabel='s', ylabel='max compressive strain', title='damage measure')
    axs[3].set(xlabel='s', ylabel='ball centre rise (mm)', title=f'lifted? (target {a.lift_m*1000:.0f} mm, faint = failed env)')
    for ax in axs:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.out/'soft_grasp.png', dpi=110)


if __name__ == '__main__':
    main()
