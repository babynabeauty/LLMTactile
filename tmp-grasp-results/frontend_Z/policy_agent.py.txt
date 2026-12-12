"""Geometry-only grasp placement.

Center round caps independently of protrusions; approach elongated shapes across
their narrow axis. Flat shapes share a tilted, inward-shifted wrap grasp.
Tall bodies receive width-scaled inward placement; broad upright bodies use
a shallow wrap with additional hand opening. All decisions use geometry only.
"""
import numpy as np
from risk_mvp.frontend.api import library_pose


def geometry(obs):
    points = np.asarray(obs['points'], float)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    angles = np.linspace(0, np.pi, 90, endpoint=False)
    axes = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    widths = np.ptp(points[:, :2] @ axes.T, axis=0)
    # A circular top contour estimates the body center independently of protrusions.
    xy = points[points[:, 2] > points[:, 2].max()-.010, :2]
    if len(xy) >= 12:
        mask = np.ones(len(xy), dtype=bool)
        for _ in range(5):
            v = xy[mask]
            fit = np.linalg.lstsq(np.c_[2*v, np.ones(len(v))],
                                  np.sum(v*v, axis=1), rcond=None)[0]
            radii = np.linalg.norm(xy-fit[:2], axis=1)
            residual = np.abs(radii-np.median(radii))
            mask = residual <= max(.002, np.quantile(residual, .8))
        if (np.median(residual) < .002
                and abs(np.median(radii)-widths.min()/2) < .15*widths.min()):
            center[:2] = fit[:2]
    yaw = 0.
    elongated = widths.max() > 1.15*widths.min()
    if elongated:
        yaw = float(np.rad2deg(angles[np.argmin(widths)]))
        side = np.array([-np.sin(np.deg2rad(yaw)), np.cos(np.deg2rad(yaw))])
        support = (points[:, :2]-center[:2]) @ side
        # Tilt toward the shorter side to avoid lateral protrusions.
        if support.max()+support.min() > 0:
            yaw += 180.
    return points, center, widths, yaw, elongated


def placement(obs):
    points, center, widths, yaw, elongated = geometry(obs)
    # Low height relative to width: tilt for table clearance and bring the
    # grasp axis inward so the fingertips engage the sides, not only the top.
    if obs['height'] / widths.min() < .8:
        p = library_pose(dict(obs, points=points-center), 'wrap', yaw, -45, 'M')
        a = np.deg2rad(yaw)
        p['offset'] = p['offset'] + center - .015*np.array([np.cos(a), np.sin(a), 0.])
        return p
    fs = 'wrap' if elongated else 'tripod'
    p = library_pose(dict(obs, points=points-center), fs, yaw, -30 if elongated else 0, 'M')
    shift = -.005 * np.clip((obs['height']-.055)/.025, 0., 1.)
    a = np.deg2rad(yaw)
    p['offset'] = p['offset'] + center + shift*np.array([np.cos(a), np.sin(a), 1.])
    if obs['height'] / widths.min() > 1.4:
        p['offset'][2] += .025
        # Broader tall bodies need deeper opposing contact; narrow stems keep
        # the original placement. The correction varies continuously with width.
        inward = np.clip(widths.min() - .050, 0., .040)
        p['offset'] -= inward*np.array([np.cos(a), np.sin(a), 0.])
    return p


def plan(obs):
    p = placement(obs)
    points, center, widths, yaw, _ = geometry(obs)
    # Broad upright bodies share a shallow wrap. Half opening adds clearance
    # without the full extra closing travel; flat bodies keep the flat grasp.
    if widths.min() > .090 and obs['height'] / widths.min() >= .8:
        tilt = -20
        p = library_pose(dict(obs, points=points-center), 'wrap', yaw, tilt, 'M')
        a = np.deg2rad(yaw)
        p['offset'] += center - .040*np.array([np.cos(a), np.sin(a), 0.])
        p['offset'][2] += .010
        p['aperture'] = .5
    return p


def retry(obs, report):
    p = plan(obs)
    attempt = obs['attempt']
    if report['outcome'] in ('pre_touch', 'table', 'ik_unreachable'):
        # Raise the open hand to clear the object or table before closing.
        p['offset'][2] += .025 * attempt
    else:
        # Engage the sides more deeply when a finger never reaches them.
        _, _, _, yaw, _ = geometry(obs)
        a = np.deg2rad(yaw)
        p['offset'] -= .010 * attempt * np.array([np.cos(a), np.sin(a), 0.])
    return p
