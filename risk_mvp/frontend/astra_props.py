"""Astra's estimate of each object's mass and safe fingertip force, for the force module (task grasp-H, 5090).

One image per object (four photos, plain texture, appearance.render_variants as grasp/vlm_select.py render) and its
measured size (bounding box, mm: what the depth camera gives). Astra answers name, material, mass in grams and the
fingertip force range in newtons it expects the object to take without damage. Asked --repeats times; the estimate
is the median mass and the geometric mean of each bound over the repeats.

  python risk_mvp/frontend/astra_props.py render --out outputs/risk_mvp/frontend/astra    # photos (Genesis)
  python risk_mvp/frontend/astra_props.py ask --out outputs/risk_mvp/frontend/astra       # codex exec
Writes photos/<oid>.png, answers/<oid>_r<k>.json and outputs/risk_mvp/frontend/astra_props.json
({oid: {mass_kg, safe_force_N: [lo, hi], name, material, answers}}), which eval_stages.py --astra reads.
Nothing in render / ask reads the object's catalogue mass or category. `truth` (task grasp-I, reference run only)
writes the same file format from the truth instead: catalogue mass and the category's damage range.

  python risk_mvp/frontend/astra_props.py truth --props outputs/risk_mvp/frontend_I/truth_props.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.frontend import harness as H  # noqa: E402

PROMPT = """You are helping a robot hand pick up an object without letting it slip and without crushing or bruising it.

The image shows ONE object from four directions (2x2 grid, the camera circles the object, 35 degrees above the
table). Its measured bounding box as it stands on the table is {dims} mm (length x width x height).

Judge from what you see (shape, material, wall thickness, colour, texture) and from the size:
1. its mass in grams;
2. the fingertip force (newtons, one fingertip pressing on it) it can take without being damaged (crushed, dented,
   bruised, cracked), as a range [low, high]; a sturdy object that no robot fingertip could damage may get a high
   range.
Decide from what you see; do not default to round middle values.

Answer with JSON only, no other text, exactly this shape:
{{"name": "<what the object is>", "material": "<material>", "mass_g": <number>,
  "safe_force_N": [<low>, <high>], "confidence": <0-1>}}"""

SCHEMA = {'type': 'object', 'additionalProperties': False,
          'required': ['name', 'material', 'mass_g', 'safe_force_N', 'confidence'],
          'properties': {'name': {'type': 'string'}, 'material': {'type': 'string'}, 'mass_g': {'type': 'number'},
                         'safe_force_N': {'type': 'array', 'items': {'type': 'number'}},
                         'confidence': {'type': 'number'}}}


def all_objects():
    return list(dict.fromkeys(o for s in ('train', 'holdout', 'extra') for o in H.SPLITS[s]))


def dims_mm(oid) -> str:
    from risk_mvp import objects as O
    e = sorted((float(x)*1000 for x in O.load(oid)['extent_m'][:2]), reverse=True)
    h = float(O.load(oid)['extent_m'][2])*1000
    return f'{e[0]:.0f} x {e[1]:.0f} x {h:.0f}'


def parse(raw: str) -> dict:
    t = raw.strip()
    i, j = t.find('{'), t.rfind('}')
    d = json.loads(t[i:j+1])
    lo, hi = sorted(float(x) for x in d['safe_force_N'][:2])
    return dict(name=str(d['name']), material=str(d['material']), mass_g=float(d['mass_g']),
                safe_force_N=[lo, hi], confidence=float(d['confidence']))


def combine(answers) -> dict:
    ok = [a for a in answers if a]
    if not ok:
        raise ValueError('no usable answer')
    lo = float(np.exp(np.mean([np.log(max(a['safe_force_N'][0], 1e-3)) for a in ok])))
    hi = float(np.exp(np.mean([np.log(max(a['safe_force_N'][1], 1e-3)) for a in ok])))
    return dict(mass_kg=float(np.median([a['mass_g'] for a in ok]))/1000, safe_force_N=[lo, hi],
                name=ok[0]['name'], material=ok[0]['material'], answers=len(ok))


def cmd_render(a, ids):
    from risk_mvp.grasp.vlm_select import cmd_render as render
    render(a, ids)


def cmd_ask(a, ids):
    from risk_mvp.grasp.vlm_select import ask_json
    from risk_mvp.vlm_query import codex_flags, preflight
    for d in ('answers', 'logs'):
        (a.out/d).mkdir(parents=True, exist_ok=True)
    codex = shutil.which(a.codex) or a.codex
    flags = codex_flags(codex)
    preflight(codex, flags, a.model, a.effort, log=a.out/'logs'/'preflight.log')
    texts = {oid: PROMPT.format(dims=dims_mm(oid)) for oid in ids}
    for oid in ids:
        if not (a.out/'photos'/f'{oid}.png').exists():
            sys.exit(f'no photo for {oid}: run render first')

    def run(job):
        oid, r = job
        dst = a.out/'answers'/f'{oid}_r{r}.json'
        if dst.exists() and not a.redo:
            return job, json.loads(dst.read_text())
        raw = ask_json(codex, flags, a.out/'photos'/f'{oid}.png', texts[oid], SCHEMA, a.model, a.effort,
                       a.timeout, log=a.out/'logs'/f'{oid}_r{r}.log')
        try:
            ans, err = parse(raw), None
        except Exception as exc:                       # noqa: BLE001
            ans, err = None, f'{type(exc).__name__}: {exc}'
        res = dict(object=oid, repeat=r, answer=ans, error=err, raw=raw, prompt=texts[oid])
        dst.write_text(json.dumps(res, indent=1)+'\n')
        return job, res

    got = {oid: [] for oid in ids}
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(run, (o, r)) for o in ids for r in range(a.repeats)]):
            (oid, r), res = fut.result()
            got[oid].append(res['answer'])
            print(f'  {oid} r{r}: {res["answer"]} {res["error"] or ""}', flush=True)
    props = json.loads(a.props.read_text()) if a.props.exists() else {}
    for oid in ids:
        props[oid] = combine(got[oid])
        print(f'{oid:28s} mass {props[oid]["mass_kg"]*1000:6.1f} g  safe force '
              f'{props[oid]["safe_force_N"][0]:.1f}-{props[oid]["safe_force_N"][1]:.1f} N  ({props[oid]["name"]})')
    a.props.parent.mkdir(parents=True, exist_ok=True)
    a.props.write_text(json.dumps(props, indent=1)+'\n')
    print('WROTE', a.props)


def truth_props(ids) -> dict:
    from risk_mvp import objects as O
    return {o: dict(mass_kg=float(O.CATALOG[o]['mass_kg']), safe_force_N=[float(x) for x in
                                                                          O.CATEGORIES[O.CATALOG[o]['category']]],
                    name=o, material=O.CATALOG[o]['category'], answers=0) for o in ids}


def cmd_truth(a, ids):
    a.props.parent.mkdir(parents=True, exist_ok=True)
    a.props.write_text(json.dumps(truth_props(ids), indent=1)+'\n')
    print('WROTE', a.props)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('render', 'ask', 'truth'))
    ap.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/frontend/astra')
    ap.add_argument('--props', type=Path, default=ROOT/'outputs/risk_mvp/frontend/astra_props.json')
    ap.add_argument('--objects', nargs='*')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--backend', default='gpu')
    ap.add_argument('--codex', default='codex')
    from risk_mvp.astra_model import EFFORT as ASTRA_EFFORT, MODEL as ASTRA_MODEL
    ap.add_argument('--model', default=ASTRA_MODEL, help='default: risk_mvp/astra_model.py')
    ap.add_argument('--effort', default=ASTRA_EFFORT, help='default: risk_mvp/astra_model.py')
    ap.add_argument('--timeout', type=int, default=600)
    ap.add_argument('--redo', action='store_true')
    a = ap.parse_args()
    ids = a.objects or all_objects()
    if a.cmd == 'truth':
        return cmd_truth(a, ids)
    from risk_mvp import objects as O
    O.download(ids)
    (cmd_render if a.cmd == 'render' else cmd_ask)(a, ids)


if __name__ == '__main__':
    main()
