"""CensorBayes checks: the untrained model IS the group-prior Bayes baseline; training runs and reduces the loss."""
import numpy as np
import torch

from risk_mvp import bayes_prior as BP
from risk_mvp import censor_bayes as CB


def _rows(rng, k):
    rows = []
    for _ in range(rng.integers(0, 6)):
        r = int(rng.integers(0, k))
        lo = float(np.exp(rng.uniform(np.log(.5), np.log(20))))
        if rng.random() < .3:
            rows.append(dict(region=r, broke=True, lower=lo, upper=lo*1.05, max_force=lo, hist=None))
        else:
            rows.append(dict(region=r, broke=False, lower=lo, upper=np.inf, max_force=lo, hist=None))
    return rows


def test_untrained_equals_group_prior_bayes():
    rng = np.random.default_rng(0)
    for _ in range(5):
        k = int(rng.integers(1, 5))
        m, so, sr = float(np.exp(rng.uniform(0, 3))), float(rng.uniform(.2, .6)), float(rng.uniform(.03, .2))
        rows = _rows(rng, k)
        ref = BP.median_threshold({}, {'safe_force_N': [m, m], 'confidence': 1.}, k, rows, sigma_obj=so, sigma_region=sr)
        gp = torch.tensor([[np.log(m), so, sr]], dtype=torch.float32)
        mu_s, sd_s, mu_d, sd_d = CB.base_params(gp, k)
        lp = CB.posterior(mu_s, sd_s, mu_d, sd_d, CB.rows_loglik([rows], k), torch.ones(1, k, dtype=torch.bool))
        med = CB.median_of(lp)[0].numpy()
        assert np.all(np.abs(np.log(med/ref)) < .06), (med, ref)


def test_training_reduces_loss_and_hazard_shape():
    rng = np.random.default_rng(1)
    D, K = 12, 3
    samples = []
    for o in range(8):                     # the card's first column says the object's log strength
        ls = rng.uniform(0, 3)
        for i in range(10):
            thr = np.exp(ls+rng.normal(0, .1, K))
            cards = np.zeros((K, D), np.float32)
            cards[:, 0] = ls
            f = float(np.exp(rng.uniform(-1, 3.5)))
            r = int(rng.integers(0, K))
            row = dict(region=r, broke=bool(f > thr[r]), lower=min(f, thr[r]), upper=thr[r]*1.02 if f > thr[r] else np.inf,
                       max_force=f, hist=None)
            samples.append(dict(obj=dict(oid=f'o{o}', variant='plain', group='g', thr=thr), cards=cards, rows=[row],
                                arc_rows=[]))
    gpri = {'g': dict(median_N=float(np.exp(1.5)), sigma_obj=.9, sigma_region=.05)}
    ens = CB.train(samples, gpri, members=2, steps=150, seed=0)
    H = ens.hazard(samples[:4], K)
    assert H.shape == (4, K, len(CB.GRID)) and torch.all(H[..., 0] == 0)
    lp, w = ens.logpost(samples, K)
    err = np.abs(np.log(CB.median_of(lp).numpy()/np.stack([s['obj']['thr'] for s in samples]))).mean()
    lp0 = CB.posterior(*CB.base_params(torch.tensor([[1.5, .9, .05]]*len(samples)), K), torch.zeros(len(samples), K, len(CB.X)),
                       torch.ones(len(samples), K, dtype=torch.bool))
    err0 = np.abs(np.log(CB.median_of(lp0).numpy()/np.stack([s['obj']['thr'] for s in samples]))).mean()
    assert err < err0, (err, err0)


def test_probe_coupling_follows_rho():
    """The probe's stiffness tracks the instance strength as rho * beta (paper cup, beta 0.9) and not at rho 0;
    a weak spot reads softer for fruit."""
    from risk_mvp import objects as O
    from risk_mvp import probe as PR
    rng = np.random.default_rng(0)
    lo, hi = O.CATEGORIES['paper_cup']
    for rho, lo_c, hi_c in ((0., -.15, .15), (.9, .7, .9)):
        base = np.exp(rng.uniform(np.log(lo), np.log(hi), 400))
        k = [PR.region_stiffness(dict(base_N=b, coeff=[1.], thresholds_N=[b], instance=i, variant='plain'), 'paper_cup', rho)[0]
             for i, b in enumerate(base)]
        c = np.corrcoef(np.log(base), np.log(k))[0, 1]
        assert lo_c < c < hi_c, (rho, c)
    rec = dict(base_N=1., coeff=[1., .4, 1.], thresholds_N=[1., .4, 1.], instance=0, variant='hidden')
    k = PR.region_stiffness(rec, '012_strawberry', .9)
    assert k[1] < .5*k[0]


def test_linear_prior_runs():
    from risk_mvp.risk_model import GEOM_DIM, N_LABELS
    rng = np.random.default_rng(2)
    tact0, D, K = N_LABELS+1+4+GEOM_DIM, N_LABELS+1+4+GEOM_DIM+3+2, 2
    samples = []
    for i in range(40):
        ls = rng.uniform(0, 2)
        cards = np.zeros((K, D), np.float32)
        cards[:, tact0+1] = 1.
        cards[:, tact0+2] = ls/3+rng.normal(0, .02, K)              # the probe tells the strength
        samples.append(dict(obj=dict(oid='o', group='g', thr=np.exp(ls+rng.normal(0, .05, K)), vlm_object={}),
                            cards=cards, rows=[], arc_rows=[]))
    lin = CB.LinearPrior(samples, None, tact0)
    H = lin.hazard(samples[:5], K)
    assert H.shape == (5, K, len(CB.GRID))
    S = torch.exp(-H)
    med = np.array([[float(CB.GRID[torch.searchsorted(-S[b, r].contiguous(), torch.tensor([-.5]))[0].clamp(max=len(CB.GRID)-1)])
                     for r in range(K)] for b in range(5)])
    true = np.stack([s['obj']['thr'] for s in samples[:5]])
    assert np.median(np.abs(np.log(med/true))) < .3


def test_restricted_prior_learns_from_censored_rows_only():
    """The censored-fit group prior recovers the group's median threshold from survived / broke rows alone."""
    from risk_mvp.risk_model import GEOM_DIM, N_LABELS
    rng = np.random.default_rng(3)
    tact0, D, K = N_LABELS+1+4+GEOM_DIM, N_LABELS+1+4+GEOM_DIM+3, 1
    samples = []
    for i in range(300):
        thr = float(np.exp(np.log(8.)+rng.normal(0, .3)))
        f = float(np.exp(rng.uniform(np.log(2), np.log(25))))
        row = dict(region=0, broke=f > thr, lower=min(f, thr*.98), upper=thr*1.02 if f > thr else np.inf, max_force=f, hist=None)
        samples.append(dict(obj=dict(oid=f'o{i}', group='g', thr=np.array([thr])), cards=np.zeros((K, D), np.float32),
                            rows=[row], arc_rows=[]))
    m = CB.fit_restricted(samples, 'grp', tact0, None, steps=400)
    med = m.group_prior_dict()['g']['median_N']
    assert abs(np.log(med/8.)) < .15, med
