"""Phase 1: PyTorch replication of the Residual-Whitening JEPA synthetic suite.

Implements the spec (two-pin objective, per-view marginal pins = F4 fix,
mean guard, no MSE / stop-grad / EMA) and evaluates the acceptance criteria
of section 5.4. Generator logic ported from Appendix A.
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge, LogisticRegression

FREQS = (0.25, 0.5, 1.0, 1.5, 2.5, 4.0)
D_IN, D_Z = 32, 16

# ---------------------------------------------------------------- data (App. A)

_drng = np.random.default_rng(999)
WV = [_drng.normal(size=(12, D_IN)) / np.sqrt(12.0) for _ in range(2)]

def make_batch(n, rng):
    sc = rng.normal(size=(n, 4))
    c = rng.integers(0, 8, size=n)
    sd = np.eye(8)[c] * 2 - 0.25
    sh = np.concatenate([sc, sd], axis=1)
    x1 = sh @ WV[0] + 0.4 * rng.normal(size=(n, D_IN))
    x2 = sh @ WV[1] + 0.4 * rng.normal(size=(n, D_IN))
    return x1, x2, sc, c, sh

# ---------------------------------------------------------------- cf penalty

def cf_pen(T: torch.Tensor, sigma: float, R: int = 8, freqs=FREQS) -> torch.Tensor:
    """Differentiable Epps-Pulley-style penalty between the empirical
    distribution of 1-D sketches of T (shape [n, d]) and N(0, sigma^2 I)."""
    n, d = T.shape
    W = torch.randn(R, d, device=T.device, dtype=T.dtype)
    W = W / W.norm(dim=1, keepdim=True)
    ts = (T @ W.T) / sigma
    pen = T.new_zeros(())
    for u in freqs:
        re = torch.cos(u * ts).mean(0) - math.exp(-u * u / 2)
        im = torch.sin(u * ts).mean(0)
        pen = pen + (re * re + im * im).sum()
    return pen

# ---------------------------------------------------------------- model

class MLP(nn.Module):
    """tanh MLP with the Appendix-A init: W ~ N(0, sqrt(2*gain/n_in)), b=0,
    gain=0.3 on the output layer, 1.0 elsewhere."""
    def __init__(self, dims, out_gain=0.3, seed=None):
        super().__init__()
        g = torch.Generator()
        if seed is not None:
            g.manual_seed(seed)
        layers = []
        for i in range(len(dims) - 1):
            lin = nn.Linear(dims[i], dims[i + 1])
            gain = out_gain if i == len(dims) - 2 else 1.0
            with torch.no_grad():
                lin.weight.normal_(0.0, math.sqrt(2.0 * gain / dims[i]), generator=g)
                lin.bias.zero_()
            layers.append(lin)
        self.lins = nn.ModuleList(layers)

    def forward(self, x):
        h = x
        for i, lin in enumerate(self.lins):
            h = lin(h)
            if i < len(self.lins) - 1:
                h = torch.tanh(h)
        return h

# ---------------------------------------------------------------- training

def train(cfg, steps=4000, seed=0, n=512, lr=1e-3, log_every=250, device="cpu"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = MLP([D_IN, 128, 128, D_Z], seed=seed).to(device)
    pred = MLP([D_Z, 128, 128, D_Z], seed=seed + 1).to(device)
    opt = torch.optim.Adam(list(enc.parameters()) + list(pred.parameters()), lr=lr)
    lam_m, lam_r, lam_mu = cfg.get("lam_m", 0.0), cfg.get("lam_r", 0.0), cfg.get("lam_mu", 1.0)
    sigma = cfg.get("sigma", 0.8)
    mse_w = cfg.get("mse_w", 0.0)
    log = []
    t0 = time.time()
    for t in range(1, steps + 1):
        x1, x2, _, _, _ = make_batch(n, rng)
        x1 = torch.from_numpy(x1).float().to(device)
        x2 = torch.from_numpy(x2).float().to(device)
        z1 = enc(x1)
        z2 = enc(x2)
        zh = pred(z1)
        r = z2 - zh
        loss = z1.new_zeros(())
        rec = {}
        if mse_w:
            mse = (r ** 2).mean()
            loss = loss + mse_w * mse
            rec["mse"] = float(mse)
        if lam_m:
            pm1 = cf_pen(z1, 1.0)     # PER-VIEW pins (F4 fix)
            pm2 = cf_pen(z2, 1.0)
            loss = loss + lam_m * (pm1 + pm2)
            rec["pen_m"] = float(pm1 + pm2)
        if lam_r:
            pr = cf_pen(r, sigma)
            loss = loss + lam_r * pr
            rec["pen_r"] = float(pr)
            if lam_mu:
                mu_pen = (r.mean(0) ** 2).sum()
                loss = loss + lam_mu * mu_pen
                rec["pen_mu"] = float(mu_pen)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t % log_every == 0 or t == 1:
            rec.update(step=t,
                       var_z1=float(z1.var()), var_z2=float(z2.var()),
                       var_r=float(r.var()),
                       abs_r_mean=float(r.mean(0).abs().max()))
            log.append(rec)
    return enc, pred, log, time.time() - t0

# ---------------------------------------------------------------- evaluation

def evaluate(enc, pred, sigma, seed=777, n=8192, device="cpu"):
    rng = np.random.default_rng(seed)
    x1, x2, sc, c, sh = make_batch(n, rng)
    enc.eval(); pred.eval()
    with torch.no_grad():
        z1 = enc(torch.from_numpy(x1).float().to(device)).cpu().numpy()
        z2 = enc(torch.from_numpy(x2).float().to(device)).cpu().numpy()
        r = z2 - pred(torch.from_numpy(z1).float().to(device)).cpu().numpy()
    ev = np.linalg.eigvalsh(np.cov(z1.T))
    kurt = float(((r - r.mean()) ** 4).mean() / r.var() ** 2 - 3.0)
    res = dict(
        var_z1=float(z1.var()), var_z2=float(z2.var()),
        var_r=float(r.var()), sigma2=sigma * sigma,
        eff_rank=float(ev.sum() ** 2 / (ev ** 2).sum()),
        R2_factors=float(Ridge(alpha=1.0).fit(z1[: n // 2], sc[: n // 2])
                         .score(z1[n // 2:], sc[n // 2:])),
        disc_acc=float(LogisticRegression(max_iter=4000)
                        .fit(z1[: n // 2], c[: n // 2]).score(z1[n // 2:], c[n // 2:])),
        explained_var_frac=float(1 - (r ** 2).mean() / (z2 ** 2).mean()),
        resid_excess_kurt=kurt,
        abs_r_mean_max=float(np.abs(r.mean(0)).max()),
    )
    e1 = (x1 - sh @ WV[0]) / 0.4
    res["R2_viewnoise"] = float(Ridge(alpha=1.0).fit(z1[: n // 2], e1[: n // 2])
                                .score(z1[n // 2:], e1[n // 2:]))
    return res

CONFIGS = {
    "A_mse_only":      dict(mse_w=1.0),
    "F_marginal_only": dict(lam_m=10.0),
    "D_residual_only": dict(lam_r=10.0, sigma=0.8),
    "B_mse_marginal":  dict(mse_w=1.0, lam_m=10.0),
    "C_sigma0.8":      dict(lam_m=10.0, lam_r=10.0, sigma=0.8, lam_mu=1.0),
    "C_sigma0.5":      dict(lam_m=10.0, lam_r=10.0, sigma=0.5, lam_mu=1.0),
    "C_sigma0.25":     dict(lam_m=10.0, lam_r=10.0, sigma=0.25, lam_mu=1.0),
}

# ---------------------------------------------------------------- unit test

def unit_test():
    """Reproduce the sanity values of section 5.1 (n=4096, d=16, R=8, sigma=1)."""
    torch.manual_seed(0)
    n, d, R = 4096, 16, 8
    def p(T):
        return float(cf_pen(torch.as_tensor(T, dtype=torch.float32), 1.0, R=R))
    cases = {}
    cases["true_gaussian"] = p(torch.randn(n, d))
    cases["var_0.64"] = p(0.8 * torch.randn(n, d))
    cases["constant"] = p(torch.zeros(n, d))
    cases["mean_shift_0.5_all_dims"] = p(0.5 + torch.randn(n, d))
    # Reference list ("Laplace 0.71") matches a 1-D batch: with d=16 the sketch
    # is a sum of 16 iid Laplaces and CLT makes it ~Gaussian (verified: ~0.02).
    cases["laplace_var1_1d"] = p(torch.distributions.Laplace(
        0.0, 1.0 / math.sqrt(2.0)).sample((n, 1)))
    T2 = torch.zeros(n, d); T2[:, :2] = torch.randn(n, 2)
    cases["two_active_dims_raw"] = p(T2)
    cases["bimodal_pm1_1d"] = p(torch.where(torch.rand(n, 1) < 0.5, -1.0, 1.0))
    expected = {"true_gaussian": 0.007, "var_0.64": 0.41, "constant": 20.3,
                "mean_shifted(ref)": 2.88, "laplace_var1": 0.71,
                "two_active_dims_raw": 1.80, "bimodal_pm1": 16.6}
    return cases, expected

# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unittest", action="store_true")
    ap.add_argument("--configs", default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    if args.unittest:
        cases, expected = unit_test()
        print(json.dumps({"cases": cases, "expected": expected}, indent=2))
        return

    names = list(CONFIGS) if args.configs == "all" else args.configs.split(",")
    for name in names:
        cfg = CONFIGS[name]
        enc, pred, log, secs = train(cfg, steps=args.steps, seed=args.seed)
        ev = evaluate(enc, pred, cfg.get("sigma", 0.8), seed=777)
        ev["train_seconds"] = round(secs, 1)
        out = {"config": name, "cfg": cfg, "eval": ev, "train_log": log}
        path = outdir / f"{name}_seed{args.seed}.json"
        path.write_text(json.dumps(out, indent=2))
        print(name, json.dumps(ev))

if __name__ == "__main__":
    main()
