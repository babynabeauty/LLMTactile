"""Comparison: the policy Codex wrote in task 2026-12-06-grasp-E (4 training objects: strawberry, glass cup, teacup,
paper cup), copied unchanged. Its own docstring follows.

Grasp from a noisy surface cloud only.

Recenter the cloud, avoid lateral protrusions on round bodies, and use a
higher contact band on slender objects. No identity lookup or persistent state.
"""
import numpy as np
from risk_mvp.frontend.api import library_pose


def plan(obs):
    points = np.asarray(obs['points'], float)
    # Relative cloud coordinates cancel the independent center measurement error.
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    angles = np.linspace(0, np.pi, 90, endpoint=False)
    axes = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    widths = np.ptp(points[:, :2] @ axes.T, axis=0)
    # Round objects keep a stable world yaw instead of following noisy minima.
    asymmetric = widths.max() > 1.15 * widths.min()
    yaw = 0.
    if asymmetric:
        yaw = float(np.rad2deg(angles[np.argmin(widths)]))
        # Trim the upper contour to fit the body without its lateral protrusion.
        xy = points[points[:, 2] > points[:, 2].max()-.010, :2]
        if widths.min() > .070 and len(xy) >= 12:
            mask = np.ones(len(xy), dtype=bool)
            for _ in range(5):
                v = xy[mask]
                fit = np.linalg.lstsq(np.c_[2*v, np.ones(len(v))],
                                      np.sum(v*v, axis=1), rcond=None)[0]
                radii = np.linalg.norm(xy-fit[:2], axis=1)
                residual = np.abs(radii-np.median(radii))
                mask = residual <= max(.002, np.quantile(residual, .8))
            extra = xy[radii > np.median(radii)+.006]
            if (np.median(residual) < .003 and len(extra) >= 3
                    and .01 < np.median(radii) < .10
                    and np.linalg.norm(fit[:2]-center[:2]) < .03):
                direction = extra.mean(axis=0)-fit[:2]
                center[:2] = fit[:2]
                yaw = float(np.rad2deg(np.arctan2(direction[1], direction[0]))+90)

    local = dict(obs, points=points-center)
    # Reserve the tilted wrap for broad asymmetric shapes.
    fs = 'wrap' if asymmetric and widths.min() > .070 else 'tripod'
    p = library_pose(local, fs, yaw, -30 if fs == 'wrap' else 0, 'M')
    # Smooth size corrections avoid hard object-specific height categories.
    shift = -.005 * np.clip((obs['height']-.055)/.025, 0, 1)
    a = np.deg2rad(yaw)
    p['offset'] = p['offset'] + center + shift*np.array([np.cos(a), np.sin(a), 1.])
    p['offset'][2] += .025 * np.clip((obs['height']/widths.min()-1.4)/.3, 0, 1)
    if fs == 'wrap':
        p['forces'] = dict(thumb=4., index=2., middle=2.)
    return p


def retry(obs, report):
    # Validated failures mostly occur after lift/contact, outside safe retry cases.
    return None
