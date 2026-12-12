"""Astra chooses grasps (method A): one image per case (object, placement), Astra ranks its best three primitives.

The image = a diagram of the scene (top view: the object's footprint as placed, the robot base direction, for
every direction letter the grasp axis and where the wrist ends up, with the + / - tilt positions; side view: the
object and the three palm heights) + four photos of the object (plain texture, no region numbers). Astra answers
with JSON: three distinct choices (finger set, direction letter, tilt, height), best first, each with a
confidence and a short reason. Two prompt variants: `plain` (no numbers) and `dims` (the width along each
direction's grasp axis and the height in mm), and since task 2026-12-05-B `exp` = dims + EXPERIENCE: what this
hand did in simulation on the TRAIN objects (eval.TRAIN; success rates by finger set, tilt, height, grasp axis
across the narrowest or the widest width, and every training object's best grasp), so Astra can use this hand's
experience rather than a human hand's; `exp2` (task grasp-C) adds the success rate per direction letter (the
letters are the same robot-relative directions for every object) and the five grasps with the highest mean rate
on the training objects. `exp`/`exp2` are only asked for objects outside TRAIN (no leak). Every case x variant is
asked --repeats times.

  python risk_mvp/grasp/vlm_select.py render --out outputs/risk_mvp/grasp_vlm          # photos (Genesis)
  python risk_mvp/grasp/vlm_select.py ask --out outputs/risk_mvp/grasp_vlm --repeats 3  # codex exec
  python risk_mvp/grasp/vlm_select.py ask --dry ...      # sheets and prompts only, no codex call
  python risk_mvp/grasp/vlm_select.py ask --variants exp --experience outputs/risk_mvp/grasp_gt_v2 \
      --objects 018_plum lightbulb goose_egg_lying egg_lying --out outputs/risk_mvp/grasp_vlm
Writes photos/<oid>.png, sheets/<case>_<variant>.png, answers/<case>_<variant>_r<k>.json and choices.json
({case: {variant: [[primitive ids, best first] per repeat]}}), which eval.py reads.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.grasp import library as L  # noqa: E402

OBJECT_XY = (-.50, -.1333)          # risk_mvp.scene.OBJECT_XY (robot base at the world origin)
HEIGHT_TEXT = dict(L='L = palm a quarter of the object height lower', M='M = template height',
                   H='H = palm a quarter of the object height higher')
SET_TEXT = dict(pinch='pinch: thumb and index fingertip only',
                tripod='tripod: thumb against index and middle finger',
                wrap='wrap: thumb, index and middle press, ring and little finger close around as well')

PROMPT = """You choose how a robot hand (5-finger XHand on a UR7e arm) should grasp ONE object so that it can lift
it 5 cm off the table and hold it without slipping or turning.

The image: LEFT, a diagram of the scene. Top view (metres, object centre at 0,0) with the object's outline as it
lies on the table; the arrow in the corner points toward the robot base. Every direction letter ({letters}) is one way to approach:
the dashed line through the object, labelled with the letter at both ends, is the grasp axis (the thumb presses
on one end, the fingers on the other), the square with the letter is where the wrist ends up (the hand comes from above, the palm tilted toward the
object). The small + and - markers next to it are where the wrist goes if the hand is rolled about the grasp axis
(tilt + or -, about 20 degrees, more from the side). Side view: the object and the three palm heights:
{heights}.
RIGHT: four photos of the object from around it.
{dims}
Choose from: finger set {sets}; direction {letters}; tilt {tilts}; height {hset}.
Finger sets: {set_text}.
Judge from the object's shape, size, material and surface (slippery, round, thin-walled, heavy) which grasps
will hold. Give your three best DIFFERENT choices, best first.
Answer with JSON only, exactly this shape:
{{"object": "<what the object is>",
 "choices": [{{"finger_set": "...", "direction": "<letter>", "tilt": "-|0|+", "height": "L|M|H",
   "confidence": <0-1>, "reason": "<at most 20 words>"}}, ...]}}"""


def schema(axes):
    tilt = [L.TILT_SIGN.get(t, str(t)) for t in axes['tilts']]
    return {'type': 'object', 'additionalProperties': False, 'required': ['object', 'choices'],
            'properties': {'object': {'type': 'string'}, 'choices': {'type': 'array', 'items': {
                'type': 'object', 'additionalProperties': False,
                'required': ['finger_set', 'direction', 'tilt', 'height', 'confidence', 'reason'],
                'properties': {'finger_set': {'type': 'string', 'enum': axes['finger_sets']},
                               'direction': {'type': 'string', 'enum': letters(axes)},
                               'tilt': {'type': 'string', 'enum': tilt},
                               'height': {'type': 'string', 'enum': axes['heights']},
                               'confidence': {'type': 'number'}, 'reason': {'type': 'string'}}}}}}


def letters(axes):
    return list(L.DIRECTION_LETTERS[:len(axes['yaws'])])


def prompt(axes, feats=None, experience=None):
    dims = ''
    if feats is not None:
        w = ', '.join(f'{c}: {feats["width_m"][str(y)]*1000:.0f} mm' for c, y in zip(letters(axes), axes['yaws']))
        dims = (f'Measured: object height {feats["height_m"]*1000:.0f} mm; width along each direction\'s grasp axis '
                f'(what the hand must span): {w}.\n')
    if experience:
        dims = experience+'\n'+dims
    return PROMPT.format(letters=', '.join(letters(axes)), heights='; '.join(HEIGHT_TEXT[h] for h in axes['heights']),
                         dims=dims, sets=', '.join(axes['finger_sets']),
                         tilts=', '.join(L.TILT_SIGN.get(t, str(t)) for t in axes['tilts']),
                         hset=', '.join(axes['heights']),
                         set_text='; '.join(SET_TEXT[s] for s in axes['finger_sets']))


def _pct(v):
    return f'{100*np.mean(v):.0f} %' if len(v) else 'n/a'


def describe_prim(pid_, feats):
    p = L.parse_pid(pid_)
    w = feats['width_m'].get(str(p.yaw))
    ws = sorted(feats['width_m'].values())
    across = '' if w is None else (f', grasp axis across its {w*1000:.0f} mm width'
                                   f"{' (narrowest)' if w <= ws[0]+1e-4 else ' (widest)' if w >= ws[-1]-1e-4 else ''}")
    return f"{p.finger_set}, tilt {L.TILT_SIGN.get(p.tilt, p.tilt)}, height {p.height}{across}"


def experience_text(gt: dict, train, criterion='held', detailed=False) -> str:
    """What the hand did on the training objects' cases (gt as eval.load_gt returns it). detailed (exp2): also the
    rate per direction letter and the five grasps with the highest mean rate."""
    cases = [c for c in gt.values() if c['object'] in train]
    if not cases:
        raise ValueError('no training-object cases in the experience ground truth')
    by = lambda pred: [r for c in cases for k, r in c['rates'].items() if pred(L.parse_pid(k))]   # noqa: E731
    sets = sorted({L.parse_pid(k).finger_set for c in cases for k in c['rates']}, key=list(L.FINGER_SETS).index)
    tilts = sorted({L.parse_pid(k).tilt for c in cases for k in c['rates']})
    narrow, wide = [], []
    for c in cases:
        w = {int(y): v for y, v in c['features']['width_m'].items()}
        for y, lst in ((min(w, key=w.get), narrow), (max(w, key=w.get), wide)):
            k = L.pid('tripod', y, 0, 'M')
            if k in c['rates']:
                lst.append(c['rates'][k])
    crit = ('lifted (more than 3.5 cm of the 5 cm lift) with every pressing finger kept on the object'
            if criterion == 'held' else 'lifted more than 3.5 cm and held with < 3 mm drift and < 10 deg turn')
    lines = [f'EXPERIENCE: this hand was tried in simulation on {len({c["object"] for c in cases})} OTHER objects '
             f'({", ".join(sorted({c["object"].split("_", 1)[-1] if c["object"][0].isdigit() else c["object"] for c in cases}))}), '
             f'every grasp at 5 positions a few mm apart. Success = {crit}. Success rates:',
             '- finger set (tilt 0, height M): '+', '.join(f'{s}: {_pct(by(lambda p, s=s: p.finger_set == s and p.tilt == 0 and p.height == "M"))}' for s in sets),
             '- tilt (all finger sets, height M): '+', '.join(f'tilt {L.TILT_SIGN.get(t, t)}: {_pct(by(lambda p, t=t: p.tilt == t and p.height == "M"))}' for t in tilts),
             '- height (all finger sets, tilt 0): '+', '.join(f'height {h}: {_pct(by(lambda p, h=h: p.height == h and p.tilt == 0))}' for h in L.HEIGHTS),
             f'- tripod, tilt 0, height M with the grasp axis across the narrowest width {_pct(narrow)}, across the widest {_pct(wide)}']
    if detailed:
        yaws = sorted({L.parse_pid(k).yaw for c in cases for k in c['rates']})
        letter = dict(zip(yaws, L.DIRECTION_LETTERS))
        lines.append('- direction (the letters are the same directions relative to the robot for every object; all finger '
                     'sets, tilt 0, height M): '+', '.join(
                         f'{letter[y]}: {_pct(by(lambda p, y=y: p.yaw == y and p.tilt == 0 and p.height == "M"))}' for y in yaws))
        mean = {k: float(np.mean([c['rates'][k] for c in cases if k in c['rates']])) for k in cases[0]['rates']}
        top = sorted(mean, key=lambda k: -mean[k])[:5]
        lines.append('- the five grasps with the highest mean success over all these objects: '+'; '.join(
            f"{L.parse_pid(k).finger_set}, direction {letter[L.parse_pid(k).yaw]}, tilt "
            f"{L.TILT_SIGN.get(L.parse_pid(k).tilt, L.parse_pid(k).tilt)}, height {L.parse_pid(k).height}: {_pct([mean[k]])}"
            for k in top))
    lines.append('- best grasp per object (as placed; among equally good ones the simplest is named):')
    for c in sorted(cases, key=lambda c: (c['object'], c['placement'])):
        simple = lambda k: (c['rates'][k], L.parse_pid(k).tilt == 0, L.parse_pid(k).height == 'M',   # noqa: E731
                            L.parse_pid(k).finger_set == 'tripod', -abs(L.parse_pid(k).yaw))
        best = max(c['rates'], key=simple)
        f = c['features']
        head = (f"  {c['object']} turned {c['placement']} deg ({min(f['width_m'].values())*1000:.0f}-"
                f"{max(f['width_m'].values())*1000:.0f} mm wide, {f['height_m']*1000:.0f} mm high): ")
        lines.append(head+(f"{describe_prim(best, f)}: {_pct([c['rates'][best]])}" if c['rates'][best] > 0
                           else 'no grasp of the library held it'))
    lines.append('The object below is NOT one of these. Use this experience together with what you see.')
    return '\n'.join(lines)


def parse_choices(text: str, axes) -> list:
    """Primitive ids from an answer, best first, duplicates and unknown values dropped."""
    s = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip())
    try:
        d = json.loads(s)
    except json.JSONDecodeError:
        start = [m.start() for m in re.finditer(r'\{\s*"object"', s)]
        if not start:
            raise ValueError('no JSON object in the answer')
        d, _ = json.JSONDecoder().raw_decode(s[start[-1]:])
    lt = dict(zip(letters(axes), axes['yaws']))
    tilt = {L.TILT_SIGN.get(t, str(t)): t for t in axes['tilts']}
    out = []
    for c in d['choices']:
        try:
            p = L.pid(c['finger_set'], lt[str(c['direction']).strip().upper()], tilt[str(c['tilt']).strip()],
                      str(c['height']).strip().upper())
        except KeyError:
            continue
        if c['finger_set'] in axes['finger_sets'] and p not in out and str(c['height']).upper() in axes['heights']:
            out.append(p)
    return out


# ---------------------------------------------------------------- pictures
def hull2d(pts):
    """Convex hull (monotone chain) of 2-D points, counter-clockwise."""
    p = sorted(set(map(tuple, np.round(np.asarray(pts, float), 5))))
    if len(p) < 3:
        return np.array(p)

    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and cross(h[-2], h[-1], q) <= 0:
                h.pop()
            h.append(q)
        return h
    lo, up = half(p), half(p[::-1])
    return np.array(lo[:-1]+up[:-1])


def diagram(verts, axes, title=''):
    """PIL image of the top and side view for one placed object (verts: world orientation, centre at 0)."""
    from risk_mvp.viz import _plt
    from PIL import Image
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 4.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    fp = hull2d(verts[:, :2])
    ax.fill(fp[:, 0], fp[:, 1], color='#d9b36c', alpha=.8, zorder=2)
    base = -np.array(OBJECT_XY)
    base = base/np.linalg.norm(base)
    o = np.array([-.115, -.115])                       # compass in the lower-left corner
    ax.annotate('', xy=o+.03*base, xytext=o, arrowprops=dict(arrowstyle='->', color='k', lw=1.5))
    ax.text(o[0], o[1]-.012, 'toward the robot base', fontsize=7, va='top')
    for c, y in zip(letters(axes), axes['yaws']):
        prim = L.Primitive('tripod', y, 0, 'M')
        pose = L.palm_pose(prim, verts)
        u, w = pose['axis'], pose['offset'][:2]
        ext = pose['half_width']+.012
        ax.plot([-ext*u[0], ext*u[0]], [-ext*u[1], ext*u[1]], '--', color='tab:blue', lw=1, zorder=3)
        for sgn in (-1, 1):
            ax.text(*(sgn*(ext+.007)*u[:2]), c, ha='center', va='center', fontsize=7, color='tab:blue', zorder=5)
        ax.plot(*w, 's', ms=15, mfc='white', mec='tab:blue', zorder=4)
        ax.text(*w, c, ha='center', va='center', fontsize=9, weight='bold', zorder=5)
        for t in axes['tilts']:
            if t:
                wt = L.palm_pose(L.Primitive('tripod', y, t, 'M'), verts)['offset'][:2]
                ax.text(*wt, L.TILT_SIGN.get(t, str(t)), ha='center', va='center', fontsize=9, color='tab:red')
    ax.set_xlim(-.14, .14)
    ax.set_ylim(-.14, .14)
    ax.set_aspect('equal')
    ax.grid(alpha=.3)
    ax.set_title('top view (m)', fontsize=9)
    # side view across the robot-base direction
    perp = np.array([-base[1], base[0], 0.])
    side = hull2d(np.c_[verts@perp, verts[:, 2]])
    H = float(np.ptp(verts[:, 2]))
    bx.fill(side[:, 0], side[:, 1], color='#d9b36c', alpha=.8)
    bx.axhline(verts[:, 2].min(), color='k', lw=2)
    for h in axes['heights']:
        z = L.HEIGHT_LEVEL[h]*L.HEIGHT_FRAC*H
        bx.axhline(z, color='tab:blue', ls=':', lw=1)
        bx.text(.055, z, h, va='center', fontsize=10, weight='bold', color='tab:blue')
    bx.set_xlim(-.07, .07)
    bx.set_ylim(verts[:, 2].min()-.01, max(.06, verts[:, 2].max()+.02))
    bx.set_aspect('equal')
    bx.set_title('side view (m): palm height', fontsize=9)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.canvas.draw()
    im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return im


def sheet(diag, photos):
    """Diagram left, photos right (scaled to the diagram's height)."""
    from PIL import Image
    if photos is None:
        return diag
    ph = photos.resize((int(photos.width*diag.height/photos.height), diag.height))
    out = Image.new('RGB', (diag.width+ph.width, diag.height), (255, 255, 255))
    out.paste(diag, (0, 0))
    out.paste(ph, (diag.width, 0))
    return out


class NoRegions:
    """A partition with no regions: appearance.render_variants then draws no numbers."""
    k = 0

    def region_of(self, pts):
        return np.zeros(len(pts), int)


# ---------------------------------------------------------------- codex
def ask_json(codex, flags, image: Path, text: str, sch: dict, model=None, effort=None, timeout=600, log: Path = None):
    """vlm_query.ask with this module's schema (same flags handling)."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cmd = [codex, 'exec']
        if '--skip-git-repo-check' in flags:
            cmd.append('--skip-git-repo-check')
        if '--sandbox' in flags:
            cmd += ['--sandbox', 'read-only']
        if model and ('--model' in flags or '-m' in flags):
            cmd += ['--model', model] if '--model' in flags else ['-m', model]
        if effort and ('--config' in flags or '-c' in flags):
            cmd += ['-c', f'model_reasoning_effort="{effort}"']
        cmd += ['--image' if '--image' in flags else '-i', str(image.resolve())]
        out_file = td/'last.txt'
        if '--output-last-message' in flags:
            cmd += ['--output-last-message', str(out_file)]
        if '--output-schema' in flags:
            (td/'schema.json').write_text(json.dumps(sch))
            cmd += ['--output-schema', str(td/'schema.json')]
        cmd.append(text)
        log = log or td/'codex.log'
        with open(log, 'w') as fh:
            fh.write(' '.join(cmd[:-1])+' <prompt>\n\n')
            fh.flush()
            try:
                r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True, timeout=timeout, cwd=td,
                                   stdin=subprocess.DEVNULL)
            except subprocess.TimeoutExpired:
                raise RuntimeError(f'codex did not answer within {timeout} s (see {log})')
        if out_file.exists() and out_file.read_text().strip():
            return out_file.read_text()
        t = Path(log).read_text()
        if r.returncode != 0:
            raise RuntimeError(f'codex exit {r.returncode}: {t[-1500:]}')
        return t


# ---------------------------------------------------------------- main
def cases(ids, placements):
    from risk_mvp import objects as O
    out = []
    for oid in ids:
        v = np.asarray(O.load(oid)['mesh'].convex_hull.vertices)
        for p in placements:
            out.append((oid, int(p), L.world_verts(v, p)))
    return out


def cmd_render(a, ids):
    from risk_mvp import objects as O
    from risk_mvp.appearance import render_variants
    (a.out/'photos').mkdir(parents=True, exist_ok=True)
    O.download(ids)
    with tempfile.TemporaryDirectory() as td:
        render_variants([(oid, NoRegions(), {'plain': str(O.mesh_path(oid))}) for oid in ids], Path(td), backend=a.backend)
        for oid in ids:
            shutil.copy(Path(td)/f'{oid}_plain.png', a.out/'photos'/f'{oid}.png')
    print('WROTE', a.out/'photos')


def cmd_ask(a, ids):
    from PIL import Image
    from risk_mvp import objects as O
    from risk_mvp.vlm_query import codex_flags, preflight
    O.download(ids)
    axes = L.describe(L.library(a.sets, a.yaws, a.tilts, a.heights))
    for d in ('sheets', 'answers', 'logs'):
        (a.out/d).mkdir(parents=True, exist_ok=True)
    exp_text, train = None, []
    if 'exp' in a.variants or 'exp2' in a.variants:
        from risk_mvp.grasp.eval import TRAIN, load_gt
        if a.experience is None:
            raise SystemExit('--variants exp needs --experience <sweep dir>')
        train = TRAIN
        exp_gt = load_gt(a.experience, a.criterion)
        exp_text = {v: experience_text(exp_gt, train, a.criterion, detailed=v == 'exp2')
                    for v in ('exp', 'exp2') if v in a.variants}
        for v, t in exp_text.items():
            (a.out/('experience.txt' if v == 'exp' else f'experience_{v}.txt')).write_text(t+'\n')
            print(t, flush=True)
    jobs = []
    for oid, pl, verts in cases(ids, a.placements):
        photo = a.out/'photos'/f'{oid}.png'
        photos = Image.open(photo).convert('RGB') if photo.exists() else None
        if photos is None:
            print(f'  {oid}: no photo ({photo}), the sheet has the diagram only', flush=True)
        feats = L.geometry_features(verts, axes['yaws'])
        diag = diagram(verts, axes, title=f'object as placed (turned {pl} deg)')
        case = f'{oid}@{pl}'
        for variant in a.variants:
            if variant in ('exp', 'exp2') and oid in train:
                print(f'  {oid}: training object, not asked with its own experience', flush=True)
                continue
            img = a.out/'sheets'/f'{case}_{variant}.png'
            sheet(diag, photos).save(img)
            text = prompt(axes, feats if variant in ('dims', 'exp', 'exp2') else None,
                          exp_text.get(variant) if exp_text else None)
            (a.out/'sheets'/f'{case}_{variant}.txt').write_text(text)
            for r in range(a.repeats):
                jobs.append((case, variant, r, img, text))
    choices_path = a.out/'choices.json'
    choices = json.loads(choices_path.read_text()) if choices_path.exists() else {}
    if a.dry:
        print(f'dry run: {len(jobs)} questions prepared in {a.out/"sheets"}')
        return
    codex = shutil.which(a.codex) or a.codex
    flags = codex_flags(codex)
    preflight(codex, flags, a.model, a.effort, log=a.out/'logs'/'preflight.log')
    sch = schema(axes)

    def run(job):
        case, variant, r, img, text = job
        dst = a.out/'answers'/f'{case}_{variant}_r{r}.json'
        if dst.exists() and not a.redo:
            return job, json.loads(dst.read_text())
        t0 = time.time()
        raw = ask_json(codex, flags, img, text, sch, a.model, a.effort, a.timeout,
                       log=a.out/'logs'/f'{case}_{variant}_r{r}.log')
        try:
            ids_ = parse_choices(raw, axes)
            err = None
        except Exception as exc:                       # noqa: BLE001
            ids_, err = [], f'{type(exc).__name__}: {exc}'
        res = dict(case=case, variant=variant, repeat=r, choices=ids_, error=err, raw=raw, seconds=time.time()-t0)
        dst.write_text(json.dumps(res, indent=1)+'\n')
        return job, res

    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(run, j) for j in jobs]):
            try:
                (case, variant, r, _, _), res = fut.result()
            except Exception as exc:                   # noqa: BLE001
                print('  FAILED', exc, flush=True)
                continue
            lst = choices.setdefault(case, {}).setdefault(variant, [])
            while len(lst) <= r:
                lst.append([])
            lst[r] = res['choices']
            print(f'  {case} {variant} r{r}: {res["choices"]} {res["error"] or ""}', flush=True)
            choices_path.write_text(json.dumps(choices, indent=1)+'\n')
    print('WROTE', choices_path)


def main():
    from risk_mvp.grasp.sweep import DEFAULT_OBJECTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['render', 'ask'])
    ap.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/grasp_vlm')
    ap.add_argument('--objects', nargs='*', default=None)
    ap.add_argument('--placements', type=float, nargs='+', default=[0, 90])
    ap.add_argument('--sets', nargs='+', default=list(L.FINGER_SETS))
    ap.add_argument('--yaws', type=int, nargs='+', default=list(L.YAWS))
    ap.add_argument('--tilts', type=int, nargs='+', default=list(L.TILTS))
    ap.add_argument('--heights', nargs='+', default=list(L.HEIGHTS))
    ap.add_argument('--variants', nargs='+', default=['plain', 'dims'], choices=['plain', 'dims', 'exp', 'exp2'])
    ap.add_argument('--experience', type=Path, default=None, help='sweep dir whose TRAIN-object results go into exp')
    ap.add_argument('--criterion', default='held', help='success criterion of the experience (held or strict)')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--codex', default='codex')
    from risk_mvp.astra_model import EFFORT as ASTRA_EFFORT, MODEL as ASTRA_MODEL
    ap.add_argument('--model', default=ASTRA_MODEL, help='default: risk_mvp/astra_model.py')
    ap.add_argument('--effort', default=ASTRA_EFFORT, help='default: risk_mvp/astra_model.py')
    ap.add_argument('--timeout', type=int, default=600)
    ap.add_argument('--redo', action='store_true', help='ask again even where an answer file exists')
    ap.add_argument('--dry', action='store_true', help='write sheets and prompts only')
    ap.add_argument('--backend', default='gpu')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ids = a.objects or DEFAULT_OBJECTS
    (cmd_render if a.cmd == 'render' else cmd_ask)(a, ids)


if __name__ == '__main__':
    main()
