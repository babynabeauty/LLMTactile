"""Check that the new grasp episode reproduces pregrasp_search on the template pose (CPU, reads two result dirs).

Run pregrasp_search (old code, default grid) and grasp/sweep.py with the template primitive and `--jitter old`
on the same objects, then:
  python risk_mvp/grasp/regress.py --old outputs/risk_mvp/grasp_regress/old --new outputs/risk_mvp/grasp_regress/new
Pairs the envs by their grid offset and reports, per object: successes old / new, the fraction of envs with the
same success flag, and the largest lift / drift difference. Pass: same count within 2 and >= 90 % agreement
(the GPU solver is not bit-exact between two runs). Writes regress.json into --new and exits 1 on a failure.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def compare(old: dict, new_rows: list) -> dict:
    key = lambda v: tuple(round(x*1000, 1) for x in v)            # noqa: E731  offset in mm
    new = {key(r['jitter_m']): r for r in new_rows if r['prim'] == 'tripod_y0_t0_M'}
    pairs = [(e, new.get(key(e['offset_m']))) for e in old['envs']]
    missing = sum(n is None for _, n in pairs)
    pairs = [(o, n) for o, n in pairs if n is not None]
    agree = sum(o['success'] == n['success'] for o, n in pairs)/max(len(pairs), 1)
    so, sn = sum(o['success'] for o, _ in pairs), sum(n['success'] for _, n in pairs)
    return dict(old_success=so, new_success=sn, envs=len(pairs), unmatched=missing, agreement=round(agree, 3),
                max_lift_diff_mm=round(max((abs(o['lift_m']-n['lift_m'])*1000 for o, n in pairs), default=0), 2),
                max_drift_diff_mm=round(max((abs(o['drift_mm']-n['drift_mm']) for o, n in pairs), default=0), 2),
                passed=bool(missing == 0 and abs(so-sn) <= 2 and agree >= .9))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--old', type=Path, required=True)
    ap.add_argument('--new', type=Path, required=True)
    a = ap.parse_args()
    res = {}
    for f in sorted(a.new.glob('*.json')):
        if f.name in ('gt.json', 'summary.json', 'regress.json') or not (a.old/f.name).exists():
            continue
        res[f.stem] = compare(json.loads((a.old/f.name).read_text()), json.loads(f.read_text())['rows'])
        print(f.stem, res[f.stem], flush=True)
    ok = bool(res) and all(r['passed'] for r in res.values())
    (a.new/'regress.json').write_text(json.dumps(dict(passed=ok, objects=res), indent=1)+'\n')
    print('REGRESSION', 'PASSED' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
