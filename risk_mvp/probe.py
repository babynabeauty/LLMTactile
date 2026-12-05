"""Touch probe (docs/touch_probe_design.md): a light squeeze before the grasp reads each touched region's stiffness,
which - as in real materials - carries information about the region's damage threshold.

Rigid objects do not deform in the simulator, so the reading comes from a SENSOR MODEL, generated when the dataset is
built (no new simulation; any rho can be generated from the same data):
    z      = (log base_N - centre_m) / sd_m           the instance's strength within its material (base_N is drawn
                                                      log-uniform in the category range: centre, sd of that range)
    log k  = log k_m + rho beta_m sd_k,m z + sqrt(1 - (rho beta_m)^2) sd_k,m e      (object stiffness, e ~ N(0,1))
    k_r    = k * coeff_r^(rho gamma_m)                region r (coeff_r: the region's threshold factor, a weak spot
                                                      0.3-0.6 -> a softer spot, gamma = 1 for fruit)
    reading_r = k_r * exp(N(0, 0.1))                  per grasp, only on the regions a finger touches
rho = 0 reproduces data without any strength information in touch. The values below are order-of-magnitude
settings (design doc, section 2), reported with a sensitivity sweep over rho.
"""
from __future__ import annotations

import hashlib

import numpy as np

# category: (typical stiffness k_m N/mm, sd_k (log), beta_m: stiffness-strength correlation, gamma_m: region exponent)
MATERIAL = {
    'soft_fruit': (2., .3, .8, 1.),       # firmness predicts bruise susceptibility; a bruise feels softer
    'firm_fruit': (4., .3, .8, 1.),
    'paper_cup': (.5, .3, .9, .9),        # wall thickness: stiffness ~ t^3, crush force ~ t^2
    'thin_cup': (1., .3, .8, .8),
    'glass': (60., .15, .2, .2),          # strength set by flaws, barely by stiffness
    'porcelain': (90., .15, .2, .2),
    'bulb': (40., .15, .2, .2),
    'tofu': (.5, .3, .8, .8),
    'sturdy': (2., .3, .3, .3),           # tennis ball, foam brick: the hand does not break them
    'egg': (60., .2, .7, .7),             # eggshell stiffness vs breaking force
    'goose_egg': (60., .2, .7, .7),
    'heavy_rigid': (150., .2, .1, .1),    # never damaged
}
SENSOR_SIGMA = .1
SCALE = 1/3.          # the card holds log(reading / 1 N/mm) * SCALE (log k spans about -1 ... 5)


def _rng(*key) -> np.random.Generator:
    h = hashlib.sha256('/'.join(map(str, key)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], 'little'))


def region_stiffness(rec: dict, oid: str, rho: float) -> np.ndarray:
    """(k,) true stiffness N/mm of every region of one instance (deterministic per instance and rho)."""
    from risk_mvp import objects as O
    cat = O.CATALOG[oid]['category']
    k_m, sd_k, beta, gamma = MATERIAL[cat]
    lo, hi = np.log(O.CATEGORIES[cat])
    coeff = np.asarray(rec.get('coeff') or np.ones(len(rec['thresholds_N'])), float)
    base = float(rec.get('base_N') or np.exp(np.mean(np.log(np.asarray(rec['thresholds_N'])/coeff))))
    z = (np.log(base)-(lo+hi)/2)/max((hi-lo)/np.sqrt(12), 1e-6)
    c = float(np.clip(rho*beta, 0, .999))
    e = _rng('probe', oid, rec.get('instance'), rec.get('variant')).normal()       # the same e for every rho
    log_k = np.log(k_m)+c*sd_k*z+np.sqrt(1-c*c)*sd_k*e
    return np.exp(log_k)*coeff**(rho*gamma)


def readings(rec: dict, oid: str, rho: float, regions, grasp_key) -> dict:
    """{region: scaled log reading} for the touched regions of one grasp (sensor noise per grasp)."""
    k = region_stiffness(rec, oid, rho)
    rng = _rng('noise', oid, rec.get('instance'), rec.get('variant'), grasp_key)
    return {int(r): float(np.log(k[int(r)]*np.exp(rng.normal(0, SENSOR_SIGMA)))*SCALE) for r in sorted(set(regions))}
