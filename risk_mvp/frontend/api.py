"""What a frontend policy sees and what it returns. Locked: the agent edits only risk_mvp/frontend/policy.py.

A policy is a Python file with two functions:

    plan(obs)            -> dict   the first attempt
    retry(obs, report)   -> dict | None   called after a failed attempt that left the object where it was
                                          (see harness.RETRYABLE); None gives up on this layout

obs (only what a real robot could measure; nothing about the object's identity, mass or friction):
    center   (3,)  measured object centre in the world (bounding-box centre), metres; noise: 3 mm in x, y, 2 mm in z
    points   (n,3) points on the object's convex hull relative to the measured centre, world orientation; each
                   with 1.5 mm noise (a stand-in for a depth camera's point cloud)
    height   float measured height (max - min of points[:, 2])
    attempt  int   0 for plan(), 1, 2 for retries (each attempt measures again, with new noise)

A plan (dict):
    finger_set  'pinch' | 'tripod' | 'wrap'   (library.FINGER_SETS: the fingers that press and their template)
    offset      (3,) wrist target relative to the MEASURED centre, world frame, metres
    quat        (4,) wrist orientation, w x y z (normalised by the harness)
    approach    (3,) optional: pre-grasp point minus the wrist target (default (0, 0, 0.12): straight down)
    forces      optional dict finger -> normal force to hold with, N (default: the finger set's targets)
    aperture    optional float in [0, 1], how far the hand opens before the grasp (task grasp-Z): 0 (default) is the
                template's open hand, 1 the widest (library.open_posture: fingers straight, thumb swung out). A wider
                hand clears larger objects but takes longer to close (the close phase gets the extra time).

report (to retry): the failed attempt's named outcome and measurements, see harness.attempt_report.

The episode is risk_mvp/grasp/episode.run_grasp_episode: approach to the pre-grasp point with the hand open,
descend to the wrist target, close under force control until every pressing finger touches, lift 5 cm, hold 2 s.

Helpers a policy may import from here: library_pose (the grasp library's pose for one primitive, computed from the
measured points), support_half_width, yaw_mat, axis_mat, axis_quat, quat_mul, FINGER_SETS.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from risk_mvp.grasp.library import (FINGER_SETS, Primitive, axis_mat, axis_quat, palm_pose, quat_mul,  # noqa: F401
                                    support_half_width, yaw_mat)

CENTER_NOISE_M = np.array([.003, .003, .002])
POINT_NOISE_M = .0015
MAX_POINTS = 256
# limits of a plan (a real arm's safe envelope around the object)
MAX_OFFSET_M = .25
APPROACH_DEFAULT = np.array([0., 0., .12])
APPROACH_MIN_M, APPROACH_MAX_M, APPROACH_MIN_UP_M = .03, .20, .02
FORCE_MIN_N, FORCE_MAX_N = .3, 4.
APERTURE_MIN, APERTURE_MAX = 0., 1.


def observe(true_center, hull_world, rng: np.random.Generator, attempt: int = 0) -> dict:
    """One noisy measurement. hull_world: convex-hull points relative to the TRUE centre, world orientation."""
    hull_world = np.asarray(hull_world, float)
    if len(hull_world) > MAX_POINTS:
        hull_world = hull_world[np.sort(rng.choice(len(hull_world), MAX_POINTS, replace=False))]
    c_meas = np.asarray(true_center, float)+rng.normal(0, CENTER_NOISE_M)
    pts = hull_world+np.asarray(true_center, float)-c_meas+rng.normal(0, POINT_NOISE_M, hull_world.shape)
    return dict(center=c_meas, points=pts, height=float(np.ptp(pts[:, 2])), attempt=int(attempt))


def library_pose(obs: dict, finger_set: str, yaw: int = 0, tilt: int = 0, height: str = 'M') -> dict:
    """The grasp library's primitive (finger set, yaw about the vertical through the centre, tilt about the grasp
    axis, height L/M/H) as a plan, from the measured points. yaw and tilt in degrees (any value, not only the
    library's)."""
    pose = palm_pose(Primitive(finger_set, yaw, tilt, height), obs['points'])
    return dict(finger_set=finger_set, offset=pose['offset'], quat=pose['quat'])


def validate(plan) -> tuple[Optional[dict], Optional[str]]:
    """(normalised plan, None) or (None, reason)."""
    if not isinstance(plan, dict):
        return None, f'plan is {type(plan).__name__}, not dict'
    fs = plan.get('finger_set')
    if fs not in FINGER_SETS:
        return None, f'finger_set {fs!r} not in {list(FINGER_SETS)}'
    try:
        off = np.asarray(plan['offset'], float).reshape(3)
        q = np.asarray(plan['quat'], float).reshape(4)
        app = np.asarray(plan.get('approach', APPROACH_DEFAULT), float).reshape(3)
    except Exception as e:                                    # noqa: BLE001
        return None, f'bad array: {e}'
    if not (np.all(np.isfinite(off)) and np.all(np.isfinite(q)) and np.all(np.isfinite(app))):
        return None, 'non-finite value'
    if np.linalg.norm(off) > MAX_OFFSET_M:
        return None, f'offset {np.linalg.norm(off):.3f} m > {MAX_OFFSET_M}'
    if np.linalg.norm(q) < 1e-6:
        return None, 'zero quaternion'
    na = np.linalg.norm(app)
    if not (APPROACH_MIN_M <= na <= APPROACH_MAX_M) or app[2] < APPROACH_MIN_UP_M:
        return None, f'approach {app.round(3).tolist()} outside [{APPROACH_MIN_M}, {APPROACH_MAX_M}] m or below ' \
                     f'{APPROACH_MIN_UP_M} m up'
    forces = dict(FINGER_SETS[fs]['targets'])
    for f, v in dict(plan.get('forces') or {}).items():
        if f not in forces:
            return None, f'force for {f!r}, not a pressing finger of {fs}'
        if not (FORCE_MIN_N <= float(v) <= FORCE_MAX_N):
            return None, f'force {f}={v} outside [{FORCE_MIN_N}, {FORCE_MAX_N}] N'
        forces[f] = float(v)
    try:
        ap = float(plan.get('aperture', 0.) or 0.)
    except (TypeError, ValueError):
        return None, f"aperture {plan.get('aperture')!r} is not a number"
    if not (np.isfinite(ap) and APERTURE_MIN <= ap <= APERTURE_MAX):
        return None, f'aperture {ap} outside [{APERTURE_MIN}, {APERTURE_MAX}]'
    return dict(finger_set=fs, offset=off, quat=q/np.linalg.norm(q), approach=app, forces=forces, aperture=ap), None
