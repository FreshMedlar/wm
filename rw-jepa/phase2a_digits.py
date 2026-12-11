"""Phase 2a: digits protocol (spec section 6 / Appendix B).

Two views = independent +-1px wraparound shifts + 0.15 Gaussian noise on
8x8 digits. Probe: frozen-embedding logistic on unaugmented images,
stratified 80/20 split (random_state=0). Configs A / B / C(sigma=0.5).

Assumption not pinned down by the spec: images are scaled to [0,1] (/16)
before augmentation, so '0.15 noise' is relative to unit pixel scale.
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from phase1 import MLP, cf_pen

D_Z = 16


def make_views(X, idx, rng):
    """Return x1, x2 for the sampled row indices: each view independently
    shifted by (s0, s1) in {-1,0,1} px per axis (wraparound) + 0.15 noise."""
    ims = X[idx]                                   # [n, 64]
    n = len(idx)
    views = []
    for _ in range(2):
        out = np.empty_like(ims)
        s0 = rng.integers(-1, 2, size=n)
        s1 = rng.integers(-1, 2, size=n)
        for i in range(n):
            im = ims[i].reshape(8, 8)
            out[i] = np.roll(np.roll(im, s0[i], axis=0), s1[i], axis=1).ravel()
        views.append(out + 0.15 * rng.normal(size=ims.shape))
    return views[0], views[1]


def train(cfg, X, steps=4000, seed=0, n=256, lr=1e-3, log_every=250):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_in = X.shape[1]
    enc = MLP([d_in, 128, 128, D_Z], seed=seed)
    pred = MLP([D_Z, 128, 128, D_Z], seed=seed + 1)
    opt = torch.optim.Adam(list(enc.parameters()) + list(pred.parameters()), lr=lr)
    lam_m, lam_r, lam_mu = cfg.get("lam_m", 0.0), cfg.get("lam_r", 0.0), cfg.get("lam_mu", 1.0)
    sigma, mse_w = cfg.get("sigma", 0.5), cfg.get("mse_w", 0.0)
    log = []
    for t in range(1, steps + 1):
        idx = rng.integers(0, len(X), size=n)
        x1, x2 = make_views(X, idx, rng)
        x1 = torch.from_numpy(x1).float()
        x2 = torch.from_numpy(x2).float()
        z1, z2, zh = enc(x1), enc(x2), None
        r = z2 - pred(z1)
        loss = z1.new_zeros(())
        rec = {}
        if mse_w:
            mse = (r ** 2).mean()
            loss = loss + mse_w * mse
            rec["mse"] = float(mse)
        if lam_m:
            pm = cf_pen(z1, 1.0) + cf_pen(z2, 1.0)
            loss = loss + lam_m * pm
            rec["pen_m"] = float(pm)
        if lam_r:
            pr = cf_pen(r, sigma)
            loss = loss + lam_r * pr
            rec["pen_r"] = float(pr)
            if lam_mu:
                loss = loss + lam_mu * (r.mean(0) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if t % log_every == 0 or t == 1:
            rec.update(step=t, var_z1=float(z1.var()), var_z2=float(z2.var()),
                       var_r=float(r.var()))
            log.append(rec)
    return enc, pred, log


def evaluate(enc, pred, X, y, sigma, seed=777, n_pairs=4096):
    enc.eval(); pred.eval()
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        Z = enc(torch.from_numpy(X).float()).numpy()
    # linear probe on unaugmented images, stratified 80/20
    ztr, zte, ytr, yte = train_test_split(Z, y, test_size=0.2, stratify=y, random_state=0)
    acc = LogisticRegression(max_iter=4000).fit(ztr, ytr).score(zte, yte)
    # distributional metrics on augmented pairs
    idx = rng.integers(0, len(X), size=n_pairs)
    x1, x2 = make_views(X, idx, rng)
    with torch.no_grad():
        z1 = enc(torch.from_numpy(x1).float()).numpy()
        z2 = enc(torch.from_numpy(x2).float()).numpy()
        r = z2 - pred(torch.from_numpy(z1).float()).numpy()
    ev = np.linalg.eigvalsh(np.cov(z1.T))
    return dict(
        probe_acc=float(acc),
        var_z1=float(z1.var()), var_z2=float(z2.var()),
        var_r=float(r.var()), sigma2=sigma * sigma,
        eff_rank=float(ev.sum() ** 2 / (ev ** 2).sum()),
        explained_var_frac=float(1 - (r ** 2).mean() / (z2 ** 2).mean()),
    )


CONFIGS = {
    "A_mse_only":     dict(mse_w=1.0),
    "B_mse_marginal": dict(mse_w=1.0, lam_m=10.0),
    "C_sigma0.5":     dict(lam_m=10.0, lam_r=10.0, sigma=0.5, lam_mu=1.0),
    "C_sigma0.8":     dict(lam_m=10.0, lam_r=10.0, sigma=0.8, lam_mu=1.0),  # F7 diagnostic
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    data = load_digits()
    X = data.data / 16.0        # [0,16] -> [0,1]
    y = data.target
    names = list(CONFIGS) if args.configs == "all" else args.configs.split(",")
    for name in names:
        cfg = CONFIGS[name]
        enc, pred, log = train(cfg, X, seed=args.seed)
        ev = evaluate(enc, pred, X, y, cfg.get("sigma", 0.5))
        out = {"config": name, "cfg": cfg, "eval": ev, "train_log": log}
        (outdir / f"digits_{name}_seed{args.seed}.json").write_text(json.dumps(out, indent=2))
        print("digits", name, json.dumps(ev))


if __name__ == "__main__":
    main()
