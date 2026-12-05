"""What each finger set of the XHand can span, next to the objects' widths (5090, Genesis; one env, no physics).

For every finger set the template's open and closed hand is set on the robot (arm at home) and the distances
between the thumb's and the other fingers' distal link origins are read, with the distance from the wrist to
each distal link. Link origins are not fingertips: the numbers are an approximate aperture, good for comparing
finger sets and objects, not a contact model (the sweep measures what actually holds, eval.py plots success
against the width along the grasp axis).

  python risk_mvp/grasp/capability.py --out outputs/risk_mvp/grasp_capability
Writes capability.json and capability.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.grasp import library as L  # noqa: E402

DISTAL = {'thumb': 'right_hand_thumb_rota_link2', 'index': 'right_hand_index_rota_link2',
          'middle': 'right_hand_mid_link2', 'ring': 'right_hand_ring_link2', 'pinky': 'right_hand_pinky_link2'}


def measure(sc, hand_rad):
    q = sc.home.copy()
    q[6:] = hand_rad
    sc.robot.set_dofs_position(np.asarray(q, np.float32)[None], sc.idx, zero_velocity=True)
    sc.step(np.asarray(q)[None])
    pos = {f: np.asarray(sc.robot.get_link(l).get_pos().cpu()).reshape(3) for f, l in DISTAL.items()}
    wrist = np.asarray(sc.wrist.get_pos().cpu()).reshape(3)
    return dict(thumb_to={f: float(np.linalg.norm(pos[f]-pos['thumb'])) for f in DISTAL if f != 'thumb'},
                wrist_to={f: float(np.linalg.norm(pos[f]-wrist)) for f in DISTAL})


def object_widths(ids):
    from risk_mvp import objects as O
    out = {}
    for oid in ids:
        v = np.asarray(O.load(oid)['mesh'].convex_hull.vertices)
        w = [2*L.support_half_width(v, L.grasp_axis(y)) for y in range(0, 180, 15)]
        out[oid] = dict(min_width_m=float(min(w)), max_width_m=float(max(w)), height_m=float(np.ptp(v[:, 2])))
    return out


def plot(cap, widths, path):
    from risk_mvp.viz import _plt
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    rows = [(fs, f) for fs in cap for f in L.FINGER_SETS[fs]['fingers'] if f != 'thumb']
    for i, (fs, f) in enumerate(rows):
        lo, hi = cap[fs]['closed']['thumb_to'][f]*1000, cap[fs]['open']['thumb_to'][f]*1000
        ax.plot([min(lo, hi), max(lo, hi)], [i, i], lw=8, color='tab:blue', alpha=.6, solid_capstyle='butt')
        ax.text(max(lo, hi)+2, i, f'closed {lo:.0f} / open {hi:.0f} mm', va='center', fontsize=7)
    for k, (oid, w) in enumerate(sorted(widths.items(), key=lambda kv: kv[1]['min_width_m'])):
        x = w['min_width_m']*1000
        ax.axvline(x, color='gray', lw=.6, ls=':')
        ax.text(x, len(rows)-.4+(k % 3)*.35, oid.replace('_', ' '), rotation=0, fontsize=6, ha='center')
    ax.set_yticks(range(len(rows)), [f'{fs}: thumb-{f}' for fs, f in rows])
    ax.set_xlabel('distance between distal link origins (mm); dotted: narrowest horizontal width of each object')
    ax.set_ylim(-.7, len(rows)+.8)
    ax.set_title('Finger-set span (template closed -> open hand) vs object widths')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/grasp_capability')
    ap.add_argument('--objects', nargs='*', default=None)
    ap.add_argument('--backend', default='gpu')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from risk_mvp import objects as O
    from risk_mvp.grasp.sweep import DEFAULT_OBJECTS
    from risk_mvp.scene import GraspScene
    ids = a.objects or DEFAULT_OBJECTS
    O.download(ids)
    sc = GraspScene(ids[0], 1, backend=a.backend)
    cap = {}
    for fs in L.FINGER_SETS:
        spec = L.template(fs)
        cap[fs] = dict(open=measure(sc, spec['open_hand_rad']), closed=measure(sc, spec['closed_hand_rad']),
                       fingers=list(L.FINGER_SETS[fs]['fingers']))
        print(fs, json.dumps(cap[fs]), flush=True)
    widths = object_widths(ids)
    (a.out/'capability.json').write_text(json.dumps(dict(finger_sets=cap, objects=widths), indent=1)+'\n')
    plot(cap, widths, a.out/'capability.png')
    print('WROTE', a.out/'capability.json', a.out/'capability.png')


if __name__ == '__main__':
    main()
