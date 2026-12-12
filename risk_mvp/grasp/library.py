"""Parametric grasp library on top of the three v1 hand templates (pure numpy, no Genesis).

A grasp primitive = finger set x yaw x tilt x height:
  finger set  pinch (thumb + index), tripod (+ middle), wrap (whole hand): configs/v1/demos/cuboid_<set>.json gives
              the palm orientation, the palm offset from the object centre, the open and closed hand and the grip
              gain. The three templates share one palm orientation.
  yaw         the whole template pose is turned about the vertical axis through the object centre (degrees, in the
              robot/world frame, so a direction means the same for every object placement). yaw 0 is the template.
  tilt        the template pose is rolled about its grasp axis (the thumb-fingers axis, template x) through the
              object centre: the wrist moves from above the object toward one side of the grasp axis.
  height      the palm moves down (L), stays (M) or moves up (H) by HEIGHT_FRAC of the object's height.
The width correction of pregrasp_search (palm shifted along the grasp axis by the object's half-width minus the
template cuboid's 22.5 mm) is kept, with the half-width measured along the turned grasp axis (support width of
the mesh), so `tripod_y0_t0_M` on an unrotated object is exactly the pose pregrasp_search uses.

Jitter: small offsets around each primitive (along the grasp axis and vertical), so the ground truth of a
primitive is a success RATE (how robust it is), not one lucky pose.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = ROOT/'configs/v1/demos'
TEMPLATE_HALF_X = .045/2          # half-width of the cuboid the templates were made on (as pregrasp_search)
HEIGHT_FRAC = .25                 # L / H move the palm by this fraction of the object height

# finger set -> (template, fingers under force control, close/hold normal force targets in N)
FINGER_SETS = {
    'pinch': dict(template='cuboid_pinch.json', fingers=('thumb', 'index'), targets=dict(thumb=2., index=2.)),
    'tripod': dict(template='cuboid_tripod.json', fingers=('thumb', 'index', 'middle'),
                   targets=dict(thumb=2., index=1., middle=1.)),
    'wrap': dict(template='cuboid_wrap.json', fingers=('thumb', 'index', 'middle'),
                 targets=dict(thumb=2., index=1., middle=1.)),
}
# Hand opening (task grasp-Z): a plan's `aperture` a in [0, 1] moves the open hand from the template's open posture
# (a = 0, unchanged) toward WIDE_OPEN, joint by joint: open + a (wide - open). WIDE_OPEN keeps the thumb's opposition
# (bend joint) of the template, swings the thumb's first flexion joint out to -0.3 rad and straightens every other
# joint (0). Hand joint order: thumb bend, thumb rota 1, 2, index bend, index 1, 2, middle 1, 2, ring 1, 2, pinky 1, 2.
WIDE_OPEN = dict(thumb_rota1=-.3)
APERTURE_MAX = 1.


def open_posture(finger_set: str, aperture=0.) -> np.ndarray:
    """Open hand (12 joints, rad) for one aperture (a number) or several ((E,) -> (E, 12))."""
    o = np.asarray(template(finger_set)['open_hand_rad'], float)
    wide = np.zeros(12)
    wide[0] = o[0]
    wide[1] = WIDE_OPEN['thumb_rota1']
    a = np.clip(np.asarray(aperture, float), 0., APERTURE_MAX)
    return o+a[..., None]*(wide-o) if a.ndim else o+float(a)*(wide-o)


YAWS = (-45, 0, 45, 90)
TILTS = (-20, 0, 20)
HEIGHTS = ('L', 'M', 'H')
HEIGHT_LEVEL = dict(L=-1, M=0, H=1)
DIRECTION_LETTERS = 'ABCDEFGH'      # yaw i of the library is shown to Astra as letter i
TILT_SIGN = {-20: '-', 0: '0', 20: '+'}
# default jitter (along grasp axis, vertical) in metres: centre and +-5 mm each way
JITTER = ((0., 0.), (.005, 0.), (-.005, 0.), (0., .005), (0., -.005))


def template(finger_set: str) -> dict:
    return json.loads((TEMPLATE_DIR/FINGER_SETS[finger_set]['template']).read_text())


@dataclass(frozen=True)
class Primitive:
    finger_set: str
    yaw: int
    tilt: int
    height: str

    @property
    def id(self) -> str:
        return pid(self.finger_set, self.yaw, self.tilt, self.height)


def _num(v: int) -> str:
    return f'm{-v}' if v < 0 else str(v)


def pid(finger_set, yaw, tilt, height) -> str:
    """'tripod_y0_t0_M', 'pinch_ym45_t20_L' (m = minus)."""
    return f'{finger_set}_y{_num(int(yaw))}_t{_num(int(tilt))}_{height}'


def parse_pid(s: str) -> Primitive:
    fs, y, t, h = s.split('_')
    val = lambda x: -int(x[1:]) if x.startswith('m') else int(x)   # noqa: E731
    return Primitive(fs, val(y[1:]), val(t[1:]), h)


def library(sets: Sequence[str] = tuple(FINGER_SETS), yaws=YAWS, tilts=TILTS, heights=HEIGHTS) -> List[Primitive]:
    return [Primitive(*p) for p in itertools.product(sets, yaws, tilts, heights)]


# ---------------------------------------------------------------- rotations (quaternions w, x, y, z)
def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def axis_quat(axis, deg):
    a = np.asarray(axis, float)
    a = a/np.linalg.norm(a)
    h = np.deg2rad(deg)/2
    return np.r_[np.cos(h), np.sin(h)*a]


def axis_mat(axis, deg):
    a = np.asarray(axis, float)
    a = a/np.linalg.norm(a)
    t = np.deg2rad(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K


def yaw_mat(deg):
    return axis_mat((0, 0, 1), deg)


# ---------------------------------------------------------------- geometry
def support_half_width(verts: np.ndarray, u) -> float:
    """Half the extent of the vertices (object centre at the origin, world orientation) along direction u."""
    s = np.asarray(verts, float)@(np.asarray(u, float)/np.linalg.norm(u))
    return float((s.max()-s.min())/2)


def world_verts(mesh_verts: np.ndarray, placement_yaw_deg: float) -> np.ndarray:
    """Object-frame vertices (bounding-box centre at the origin, z up) turned by the placement yaw."""
    return np.asarray(mesh_verts, float)@yaw_mat(placement_yaw_deg).T


def grasp_axis(yaw_deg) -> np.ndarray:
    return yaw_mat(yaw_deg)@np.array([1., 0, 0])


def palm_pose(prim: Primitive, verts: np.ndarray, spec: Optional[dict] = None) -> dict:
    """Wrist target relative to the object centre and wrist orientation for one primitive.
    verts: object vertices relative to its centre in world orientation (world_verts).
    Returns offset (3,), quat (4, wxyz), axis u (3,), side (3,): the horizontal direction the wrist moves to for
    a positive tilt, half_width along u, height."""
    spec = spec or template(prim.finger_set)
    u = grasp_axis(prim.yaw)
    hw = support_half_width(verts, u)
    H = float(np.ptp(np.asarray(verts)[:, 2]))
    p = np.asarray(spec['palm_offset_m'], float)+np.array([hw-TEMPLATE_HALF_X, 0, 0])   # template frame
    p = axis_mat((1, 0, 0), prim.tilt)@p
    p = yaw_mat(prim.yaw)@p
    p = p+np.array([0, 0, HEIGHT_LEVEL[prim.height]*HEIGHT_FRAC*H])
    q = quat_mul(axis_quat((0, 0, 1), prim.yaw), quat_mul(axis_quat((1, 0, 0), prim.tilt),
                                                          np.asarray(spec['palm_quaternion_wxyz'], float)))
    side = yaw_mat(prim.yaw)@(axis_mat((1, 0, 0), 20)@np.array([0, 0, 1.]))
    side[2] = 0
    return dict(offset=p, quat=q/np.linalg.norm(q), axis=u, side=side/max(np.linalg.norm(side), 1e-9),
                half_width=hw, height=H)


def jitter_world(prim: Primitive, jitter=JITTER) -> np.ndarray:
    """(J, 3) world offsets of the jitter set (along the grasp axis, vertical)."""
    u = grasp_axis(prim.yaw)
    return np.array([a*u+np.array([0, 0, b]) for a, b in jitter])


def geometry_features(verts: np.ndarray, yaws=YAWS) -> dict:
    """What a geometry-only chooser (and the evaluation) knows about one placed object."""
    return dict(width_m={str(y): 2*support_half_width(verts, grasp_axis(y)) for y in yaws},
                height_m=float(np.ptp(np.asarray(verts)[:, 2])))


# ---------------------------------------------------------------- outcome of one grasp
OUTCOMES = ('success', 'ik_unreachable', 'table', 'pre_touch', 'never_touched', 'lost_close', 'lost_lift',
            'lost_hold', 'no_lift', 'slip', 'rotate')
IK_TOL_M = .01
TABLE_TOL_N = .5


def outcome(row: dict) -> str:
    """One named reason per grasp (the first that applies, in execution order). `success` is exactly the
    pregrasp_search criterion."""
    if row['success']:
        return 'success'
    if max(row.get('ik_err_pre', 0.), row.get('ik_err_align', 0.)) > IK_TOL_M:
        return 'ik_unreachable'
    if row.get('table_N_before_close', 0.) > TABLE_TOL_N:
        return 'table'
    if row['pre_touch']:
        return 'pre_touch'
    fl = row.get('first_loss') or (None, None)
    if fl[0]:
        ph = fl[1]
        if ph == 'never touched':
            return 'never_touched'
        if 'close' in ph:
            return 'lost_close'
        return 'lost_lift' if 'lift' in ph else 'lost_hold'
    if row['lift_m'] <= .035:
        return 'no_lift'
    return 'slip' if row['drift_mm'] >= 3 else 'rotate'


def held(row: dict) -> bool:
    """Grasp-selection criterion (task 2026-12-05-B): lifted more than 3.5 cm, no touch before closing, every
    force-controlled finger in contact through the hold. Drift and turning in the hand are allowed: `success`
    (drift < 3 mm, < 10 deg) stays the stricter criterion for the risk pipeline's snapshots."""
    return bool(row['lift_m'] > .035 and not row['pre_touch'] and min(row['hold_contact_frac'].values()) > .95)


CRITERIA = ('held', 'strict')


# ---------------------------------------------------------------- geometry-only baseline
PINCH_MAX_W = .035      # below this width: pinch (the templates were made for a 45 mm cuboid)
WRAP_MIN_W = .070       # above this width: wrap


def heuristic_rank(features: dict, prims: Sequence[Primitive]) -> List[str]:
    """Bounding-box baseline: grasp across the narrowest horizontal width, the finger set by that width, no tilt,
    middle height. Every primitive gets a score (lower is better) so the whole library is ranked."""
    widths = {int(k): v for k, v in features['width_m'].items()}
    order = sorted(widths, key=lambda y: (round(widths[y], 4), abs(y)))
    wmin = widths[order[0]]
    pref = 'pinch' if wmin < PINCH_MAX_W else ('wrap' if wmin > WRAP_MIN_W else 'tripod')

    def score(p):
        yr = order.index(p.yaw) if p.yaw in order else len(order)
        return yr+2*(p.finger_set != pref)+1.5*(p.tilt != 0)+1.5*(p.height != 'M')
    return [p.id for p in sorted(prims, key=score)]


def describe(prims: Sequence[Primitive]) -> Dict[str, List]:
    """The library's axes (for prompts and plots)."""
    return dict(finger_sets=sorted({p.finger_set for p in prims}, key=list(FINGER_SETS).index),
                yaws=sorted({p.yaw for p in prims}), tilts=sorted({p.tilt for p in prims}),
                heights=[h for h in HEIGHTS if h in {p.height for p in prims}])
