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
