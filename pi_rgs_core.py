"""Core logic of Pi-RGS: benefit-aware release gate, execution layer, conformal intervals.

Inputs are the outputs of any pair of trained forecasters: the anchor forecast A and the
residual correction r_hat. The forecasting networks, data and experiment scripts are not
part of this file. Equation numbers refer to the paper.

  1. Gate features      residual_features, recent_skill_features       Eqs. (4)-(6)
  2. Gain and scorer    gain, GainScorer (boosted trees + Platt)       Eqs. (8)-(10)
  3. Release rate       select_rate                                    Eq. (11)
  4. Execution layer    ema, rolling_quantile_threshold,
                        enforce_dwell, execute, blend                  Eqs. (12)-(14), (1)
  5. Intervals          Mondrian2D, aci                                Eqs. (17)-(20)

Run `python pi_rgs_core.py` for a short check on random numbers.
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression


@dataclass
class Config:
    margin_frac: float = 0.0065                                  # label margin, share of capacity
    rates: Tuple[float, ...] = (0.15, 0.20, 0.25, 0.30, 0.40)    # candidates for r*
    ema_beta: float = 0.80
    temp: float = 0.15
    tau_window: int = 288
    min_on: int = 2
    min_off: int = 2
    alpha: float = 0.10
    bins_p: int = 5
    bins_v: int = 5
    sigma_q: float = 0.90
    min_bin_2d: int = 30
    min_bin_1d: int = 50


# ====================================================================
# Execution layer
# ====================================================================
def ema(p, beta):
    p = np.clip(np.asarray(p, np.float64).reshape(-1), 0.0, 1.0)
    out = np.empty_like(p)
    e = p[0] if p.size else 0.0
    for i, x in enumerate(p):
        e = x if i == 0 else beta * e + (1.0 - beta) * x
        out[i] = e
    return out


def rolling_quantile_threshold(x, rate, window=288, active=None, min_count=32):
    """tau_t = Q_{1-rate} of the active scores in (t - window, t]; a milder quantile
    (at most Q0.90) is used while fewer than `min_count` active scores are available."""
    x = np.asarray(x, np.float64).reshape(-1)
    m = np.ones(x.size, bool) if active is None else np.asarray(active).reshape(-1) > 0.5
    q = float(np.clip(1.0 - rate, 0.0, 1.0))
    warm_q = min(0.90, max(q, 0.50))
    tau = np.ones(x.size)
    for t in range(x.size):
        lo = max(0, t - max(int(window), 8) + 1)
        ref = x[lo:t + 1][m[lo:t + 1]]
        if ref.size:
            tau[t] = np.quantile(ref, q if ref.size >= min_count else warm_q)
    return np.clip(tau, 0.0, 1.0)


def enforce_dwell(state, min_on=0, min_off=0):
    """A switch is allowed only after the current state has lasted min_on (open) or
    min_off (closed) steps."""
    s = (np.asarray(state).reshape(-1) > 0.5).astype(np.float32)
    if s.size == 0 or (min_on <= 1 and min_off <= 1):
        return s
    out = np.empty_like(s)
    cur, run = s[0], 1
    out[0] = cur
    for t in range(1, s.size):
        if s[t] == cur:
            run += 1
        elif run >= max(min_on if cur > 0.5 else min_off, 1):
            cur, run = s[t], 1
        else:
            run += 1
        out[t] = cur
    return out


def execute(p, day, rate, beta=0.80, temp=0.15, window=288, min_on=2, min_off=2):
    """Returns the release weight g_t and the binary state s_t."""
    p = np.clip(np.asarray(p, np.float32).reshape(-1), 0.0, 1.0)
    active = np.asarray(day).reshape(-1) > 0.5
    if rate <= 0 or p.size == 0:
        z = np.zeros(p.size, np.float32)
        return z, z
    p = np.where(active, p, 0.0)
    p_aux = ema(p, beta)
    tau = rolling_quantile_threshold(p_aux, rate, window, active)
    s = enforce_dwell((p_aux > tau) & active, min_on, min_off)
    s = np.where(active, s, 0.0)
    z = np.clip((p_aux - tau) / max(temp, 1e-6), -60, 60)
    g = s / (1.0 + np.exp(-z))
    return g.astype(np.float32), s.astype(np.float32)


def blend(A, r, g, cap):
    """Final forecast y_hat = clip(A + g * r_hat, 0, C)."""
    return np.clip(A + g * r, 0.0, cap)


# ====================================================================
# Gate features, scorer, release rate
# ====================================================================
RES_NAMES = ["r", "|r|", "sgn r", "r/C", "r^2/C", "A/C", "|r|/max(A,0.1C)", "gap/C", "|gap|/C"]


def residual_features(r_hat, A, p_cs, cap) -> np.ndarray:
    r, a, p = (np.asarray(v, np.float32).reshape(-1) for v in (r_hat, A, p_cs))
    cap = max(float(cap), 1e-6)
    denom = np.maximum(np.abs(a), 0.10 * cap)
    gap = a - p
    return np.column_stack([
        r, np.abs(r), np.sign(r), np.clip(r / cap, -2, 2), np.clip(r * r / cap, 0, 2 * cap),
        np.clip(a / cap, 0, 1.5), np.clip(np.abs(r) / (denom + 1e-6), 0, 4),
        np.clip(gap / cap, -2, 2), np.clip(np.abs(gap) / cap, 0, 2)]).astype(np.float32)


def gain(y, A, r, cap):
    """Counterfactual gain of releasing the full residual, normalised by capacity."""
    return (np.abs(y - A) - np.abs(y - blend(A, r, 1.0, cap))) / cap


def recent_skill_features(parts: Dict[str, Dict[str, np.ndarray]], horizon: int, cap: float, margin_frac: float,
                          windows: Sequence[int] = (4, 16, 96)) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """parts: {name: dict(t, y, A, r, day)} on one common time index (decision times t).

    The realised gain of a daytime sample is placed at its observation time t + h; the
    rolling statistics read at index t therefore use observed targets only."""
    n = int(max(p["t"].max() for p in parts.values())) + horizon + 1
    ben, err_a = np.full(n, np.nan), np.full(n, np.nan)
    for p in parts.values():
        d = p["day"] > 0.5
        tau = (p["t"] + horizon)[d]
        ben[tau] = gain(p["y"], p["A"], p["r"], cap)[d]
        err_a[tau] = (np.abs(p["y"] - p["A"]) / cap)[d]
    B, E = pd.Series(ben), pd.Series(err_a)
    pos = pd.Series(np.where(np.isnan(ben), np.nan, (ben > margin_frac).astype(float)))
    cols = {}
    for w in windows:
        cols[f"rec_gain_{w}"] = B.rolling(w, min_periods=1).mean()
        cols[f"rec_pos_{w}"] = pos.rolling(w, min_periods=1).mean()
    for w in windows[:2]:
        cols[f"rec_errA_{w}"] = E.rolling(w, min_periods=1).mean()
    cols[f"rec_cover_{windows[-1]}"] = B.notna().astype(float).rolling(windows[-1], min_periods=1).mean()
    F = pd.DataFrame(cols).fillna(0.0).to_numpy(np.float32)
    return {k: F[p["t"]] for k, p in parts.items()}, list(cols)


class GainScorer:
    """Gradient-boosted gain regression with Platt calibration."""

    def __init__(self, X_tr, gain_tr, X_va, gain_va, margin_frac: float, seed: int = 0):
        lo, hi = np.quantile(gain_tr, [0.01, 0.99])
        self.reg = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
                                                 min_samples_leaf=50, l2_regularization=1.0, early_stopping=True,
                                                 validation_fraction=0.15, n_iter_no_change=20, random_state=seed)
        self.reg.fit(X_tr, np.clip(gain_tr, lo, hi))
        lab_va = (gain_va > margin_frac).astype(int)
        s_va = self.reg.predict(X_va)
        self.platt = LogisticRegression(C=1e4).fit(s_va.reshape(-1, 1), lab_va) if 0 < lab_va.mean() < 1 else None
        self.m = margin_frac
        self.s = max(float(np.std(self.reg.predict(X_tr))), 1e-6)

    def __call__(self, X) -> np.ndarray:
        s = self.reg.predict(X)
        if self.platt is not None:
            return self.platt.predict_proba(s.reshape(-1, 1))[:, 1].astype(np.float32)
        return (1.0 / (1.0 + np.exp(-(s - self.m) / self.s))).astype(np.float32)


def gated_forecast(scorer, X, A, r, day, cap, rate, cfg):
    g, s = execute(scorer(X), day, rate, cfg.ema_beta, cfg.temp, cfg.tau_window, cfg.min_on, cfg.min_off)
    return blend(A, r, g, cap), g, s


def select_rate(scorer, X_va, A_va, r_va, day_va, y_va, cap, cfg) -> Tuple[float, Dict[float, float]]:
    """r* = argmin over cfg.rates of the gated-forecast RMSE on the gate-validation block."""
    scores = {}
    for rate in cfg.rates:
        yhat, _, _ = gated_forecast(scorer, X_va, A_va, r_va, day_va, cap, rate, cfg)
        scores[rate] = float(np.sqrt(np.mean((yhat - y_va) ** 2)))
    return min(cfg.rates, key=lambda k: scores[k]), scores


# ====================================================================
# Conformal intervals
# ====================================================================
# ---------------------------------------------------------------- binning
def edges_quantile(x, n_bins):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.linspace(0.0, 1.0, n_bins + 1)
    e = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    for i in range(1, len(e)):
        e[i] = max(e[i], e[i - 1] + 1e-6)
    return e


def edges_day_night(x, n_bins, night_thr):
    """Bin 0 holds night (x <= night_thr); the other n_bins - 1 bins split daytime values
    into roughly equal counts."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    xmin, xmax = float(x.min()), float(x.max())
    thr = float(np.clip(night_thr, xmin, xmax))
    n_day = max(1, n_bins - 1)
    xs = np.sort(x[x > thr])
    if xs.size < max(10, 3 * n_day):
        return edges_quantile(x, n_bins)
    bounds = []
    for i in range(1, n_day):
        k = min(max(int(round(i * xs.size / n_day)), 1), xs.size - 1)
        bounds.append(0.5 * (xs[k - 1] + xs[k]))
    e = np.array([xmin, thr] + bounds + [xmax], float)
    eps = 1e-6 * max(1.0, xmax - xmin)
    for j in range(1, e.size):
        e[j] = max(e[j], e[j - 1] + eps)
    e[-1] = max(e[-1], xmax + eps)
    return e


def assign(x, edges):
    return np.clip(np.digitize(np.asarray(x, float), edges) - 1, 0, len(edges) - 2).astype(int)


# ---------------------------------------------------------------- fitting
def _lookup(table2d, table1d, glob, b1, bid):
    out = np.full(b1.size, glob, float)
    m2 = np.isfinite(table2d[bid])
    out[m2] = table2d[bid][m2]
    m1 = ~m2 & np.isfinite(table1d[b1])
    out[m1] = table1d[b1][m1]
    return np.maximum(out, 1e-6)


def fit_scale(y, yhat, b1, n1, b2, n2, q=0.90, min_2d=30, min_1d=50, floor=0.0, clip=None, smooth_1d=0.10):
    """Local scale sigma_hat per cell (2D, 1D p_cs bins, global)."""
    r = np.abs(np.asarray(y) - np.asarray(yhat))
    ok = np.isfinite(r)
    glob = max(float(np.quantile(r[ok], q)), floor)
    s1 = np.full(n1, glob)
    for i in range(n1):
        m = (b1 == i) & ok
        if m.sum() >= min_1d:
            s1[i] = np.quantile(r[m], q)
    s1 = np.maximum(s1, floor)
    if clip:
        s1 = np.minimum(s1, clip)
    if smooth_1d and n1 >= 2:
        sm = s1.copy()
        for i in range(n1):
            left, right = sm[max(i - 1, 0)], sm[min(i + 1, n1 - 1)]
            s1[i] = (1 - smooth_1d) * sm[i] + 0.5 * smooth_1d * (left + right)
    s2 = np.full(n1 * n2, np.nan)
    bid = b1 * n2 + b2
    for k in range(n1 * n2):
        m = (bid == k) & ok
        if m.sum() >= min_2d:
            s2[k] = np.quantile(r[m], q)
    s2 = np.where(np.isfinite(s2), np.maximum(s2, floor), s2)
    if clip:
        s2 = np.where(np.isfinite(s2), np.minimum(s2, clip), s2)
    return dict(s2=s2, s1=s1, glob=glob)


def _conformal_quantile(s, alpha):
    n = s.size
    level = min(max(math.ceil((n + 1) * (1 - alpha)) / n, 0.0), 1.0)
    return float(np.quantile(s, level, method="higher"))


def fit_quantile(y, yhat, b1, n1, b2, n2, scale, alpha=0.10, min_2d=30, min_1d=50):
    """Conformal quantile q_hat of the normalised score per cell."""
    bid = b1 * n2 + b2
    e = np.abs(np.asarray(y) - np.asarray(yhat))
    s = e / _lookup(scale["s2"], scale["s1"], scale["glob"], b1, bid)
    ok = np.isfinite(s)
    glob = float(np.quantile(s[ok], 1 - alpha))
    q1 = np.full(n1, glob)
    for i in range(n1):
        m = (b1 == i) & ok
        if m.sum() >= min_1d:
            q1[i] = _conformal_quantile(s[m], alpha)
    q2 = np.full(n1 * n2, np.nan)
    for k in range(n1 * n2):
        m = (bid == k) & ok
        if m.sum() >= min_2d:
            q2[k] = _conformal_quantile(s[m], alpha)
    return dict(q2=q2, q1=q1, glob=glob)


def interval(yhat, b1, b2, n2, scale, quant, cap):
    bid = b1 * n2 + b2
    half = (_lookup(scale["s2"], scale["s1"], scale["glob"], b1, bid)
            * _lookup(quant["q2"], quant["q1"], quant["glob"], b1, bid))
    return np.clip(yhat - half, 0, cap), np.clip(yhat + half, 0, cap)


class Mondrian2D:
    """Edges from the gate-train + gate-val reference, scale from the hold-out block,
    quantiles from the calibration block."""

    def __init__(self, pcs_ref, v_ref, cap, cfg):
        self.cap, self.cfg = cap, cfg
        night = 0.01 * cap
        self.e_p = edges_day_night(pcs_ref, cfg.bins_p, night)
        dm = pcs_ref > night
        self.e_v = edges_quantile(v_ref[dm] if dm.sum() >= max(50, 5 * cfg.bins_v) else v_ref, cfg.bins_v)

    def _bins(self, pcs, v):
        return assign(pcs, self.e_p), assign(v, self.e_v)

    def fit(self, hold, cal):
        """hold / cal: dicts with y, yhat, pcs, v."""
        c = self.cfg
        b1, b2 = self._bins(hold["pcs"], hold["v"])
        self.scale = fit_scale(hold["y"], hold["yhat"], b1, c.bins_p, b2, c.bins_v, q=c.sigma_q, min_2d=c.min_bin_2d,
                               min_1d=c.min_bin_1d, floor=0.02 * self.cap, clip=0.50 * self.cap)
        b1, b2 = self._bins(cal["pcs"], cal["v"])
        self.quant = fit_quantile(cal["y"], cal["yhat"], b1, c.bins_p, b2, c.bins_v, self.scale, alpha=c.alpha,
                                  min_2d=c.min_bin_2d, min_1d=c.min_bin_1d)
        return self

    def predict(self, yhat, pcs, v):
        b1, b2 = self._bins(pcs, v)
        return interval(yhat, b1, b2, self.cfg.bins_v, self.scale, self.quant, self.cap)


# ---------------------------------------------------------------- online correction
def aci(y, yhat, lo, hi, day, horizon, cap, alpha=0.10, gamma=0.01, window=672, warm=96):
    """Adaptive conformal inference on the daytime stream in time order. The miss of a
    forecast issued at t is revealed at t + h; the half-width is rescaled by the
    (1 - alpha_t) quantile of |y - y_hat| / half over the last `window` revealed daytime
    samples, and alpha_t <- alpha_t + gamma (alpha - miss). Night intervals are unchanged."""
    y, f = np.asarray(y, float), np.asarray(yhat, float)
    half0 = np.maximum((np.asarray(hi) - np.asarray(lo)) / 2, 1e-3)
    score = np.abs(y - f) / half0
    lo, hi = np.array(lo, float), np.array(hi, float)
    idx = np.flatnonzero(np.asarray(day) > 0.5)
    a_t, n_rev, miss = alpha, 0, {}
    for k, t in enumerate(idx):
        while n_rev < k and idx[n_rev] <= t - horizon:
            a_t += gamma * (alpha - miss[idx[n_rev]])
            n_rev += 1
        pool = score[idx[max(0, n_rev - window):n_rev]]
        if pool.size >= warm:
            lev = np.clip(1 - a_t, 0.0, 1.0)
            q = max(np.quantile(pool, lev) if lev < 1 else pool.max() * 1.5, 0.0)
        else:
            q = 1.0
        lo[t], hi[t] = max(f[t] - q * half0[t], 0.0), min(f[t] + q * half0[t], cap)
        miss[t] = float(not lo[t] <= y[t] <= hi[t])
    return lo, hi


if __name__ == "__main__":
    rng, n, cap, cfg = np.random.default_rng(0), 6000, 20.0, Config()
    t = np.arange(n)
    pcs = cap * np.clip(np.sin(2 * np.pi * (t % 96 - 24) / 96), 0, None)      # clear-sky power
    day, v = (pcs > 0.05 * cap).astype(float), rng.gamma(2, 0.05, n)          # daytime flag, k_cs volatility
    y = np.clip(pcs * (1 - v) + rng.normal(0, 0.5, n) * day, 0, cap)
    A = np.clip(y + rng.normal(0, 1.5, n) * day, 0, cap)                      # toy anchor forecast
    r = 0.5 * (y - A) + rng.normal(0, 1.0, n) * day                           # toy residual correction
    i = dict(train=t[:2500], val=t[2500:3100], hold=t[3100:3700], cal=t[3700:4800], test=t[4800:])
    rec, _ = recent_skill_features({"all": dict(t=t, y=y, A=A, r=r, day=day)}, 1, cap, cfg.margin_frac)
    X = np.hstack([np.column_stack([pcs, v]), residual_features(r, A, pcs, cap), rec["all"]])
    g, d = gain(y, A, r, cap), day > 0.5
    tr, va = i["train"][d[i["train"]]], i["val"][d[i["val"]]]
    scorer = GainScorer(X[tr], g[tr], X[va], g[va], cfg.margin_frac)
    j = i["val"]
    rate, _ = select_rate(scorer, X[j], A[j], r[j], day[j], y[j], cap, cfg)
    f = {k: gated_forecast(scorer, X[i[k]], A[i[k]], r[i[k]], day[i[k]], cap, rate, cfg)[0]
         for k in ("hold", "cal", "test")}
    part = lambda k: dict(y=y[i[k]], yhat=f[k], pcs=pcs[i[k]], v=v[i[k]])
    ref, te = t[:3100], i["test"]
    lo, hi = Mondrian2D(pcs[ref], v[ref], cap, cfg).fit(part("hold"), part("cal")).predict(f["test"], pcs[te], v[te])
    lo, hi = aci(y[te], f["test"], lo, hi, day[te], 1, cap, cfg.alpha)
    dt = day[te] > 0.5
    print(f"r* = {rate}, daytime coverage = {np.mean((y[te] >= lo) & (y[te] <= hi), where=dt):.3f}")
