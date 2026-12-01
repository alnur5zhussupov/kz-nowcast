"""Mixed-frequency Bayesian VAR in the spirit of Schorfheide and Song (2015).

Written from the paper rather than from the Empirical Macro Toolbox. Model, in
monthly time with a latent monthly vector y_t:

    y_t = c + A_1 y_{t-1} + ... + A_p y_{t-p} + s_t u_t,   u_t ~ N(0, Sigma)

Monthly series are observed directly. Quarterly log GDP is observed in the third
month of each quarter as the average of its latent monthly log values. The Gibbs
sampler alternates between (c, A, Sigma | y) with a Minnesota prior implemented
by dummy observations, and (y | c, A, Sigma) with the Durbin-Koopman simulation
smoother. s_t is a fixed scale used to downweight the 2020 pandemic months.
"""
import os

import numpy as np

JITTER = 1e-9
# Largest root allowed in a parameter draw. Above 1 the VAR is explosive, and a large
# out-of-sample shock such as April 2020 can then produce absurd nowcasts.
MAX_ROOT = float(os.environ.get("MAX_ROOT", 1.005))


class StateSpace:
    def __init__(self, n, p, q_idx):
        self.n, self.p, self.k = n, p, n * p
        self.q_idx = q_idx

    def matrices(self, c, A, Sigma):
        """A has shape (n, n*p)."""
        n, k = self.n, self.k
        T = np.zeros((k, k))
        T[:n, :] = A
        if k > n:
            T[n:, :-n] = np.eye(k - n)
        C = np.zeros(k)
        C[:n] = c
        return C, T, Sigma

    def z_rows(self, obs_row):
        """Measurement rows for the entries of obs_row that are observed."""
        n, k = self.n, self.k
        idx = np.where(~np.isnan(obs_row))[0]
        Z = np.zeros((len(idx), k))
        for r, i in enumerate(idx):
            if i == self.q_idx:
                for lag in range(3):
                    Z[r, i + lag * n] = 1 / 3
            else:
                Z[r, i] = 1.0
        return idx, Z


def kalman_cov(ss, Yobs, C, T, Sigma, scale, a0, P0):
    """Forward pass. Returns everything needed for any number of backward passes."""
    n, k = ss.n, ss.k
    nT = Yobs.shape[0]
    a, P = a0.copy(), P0.copy()
    store = []
    for t in range(nT):
        idx, Z = ss.z_rows(Yobs[t])
        Pt = P
        at = a
        if len(idx):
            v = Yobs[t, idx] - Z @ at
            F = Z @ Pt @ Z.T + JITTER * np.eye(len(idx))
            Fi = np.linalg.inv(F)
            PZ = Pt @ Z.T
            K = T @ PZ @ Fi
            L = T - K @ Z
            a = C + T @ at + K @ v
            P = T @ Pt @ L.T
        else:
            v, Fi, K = np.zeros(0), np.zeros((0, 0)), np.zeros((k, 0))
            L = T
            a = C + T @ at
            P = T @ Pt @ T.T
        P[:n, :n] += Sigma * scale[t] ** 2
        P = 0.5 * (P + P.T)
        store.append((idx, Z, at, Pt, v, Fi, K, L))
    return store


def backward_mean(store, k):
    """Mean smoother of the state, returns (T, k)."""
    nT = len(store)
    out = np.zeros((nT, k))
    r = np.zeros(k)
    for t in range(nT - 1, -1, -1):
        idx, Z, at, Pt, v, Fi, K, L = store[t]
        r = (Z.T @ (Fi @ v) if len(idx) else 0) + L.T @ r
        out[t] = at + Pt @ r
    return out


def kalman_zero_mean(store, ystar, T):
    """Filter a zero-mean pseudo-observation, reusing the stored gains."""
    nT = len(store)
    k = T.shape[0]
    a = np.zeros(k)
    new = []
    for t in range(nT):
        idx, Z, _, Pt, _, Fi, K, L = store[t]
        if len(idx):
            v = ystar[t][idx] - Z @ a
            at = a
            a = T @ at + K @ v
        else:
            v = np.zeros(0)
            at = a
            a = T @ at
        new.append((idx, Z, at, Pt, v, Fi, K, L))
    return new


def smooth(ss, Yobs, c, A, Sigma, scale, a0, P0):
    """Conditional mean of the latent monthly data. Returns (T, n)."""
    C, T, S = ss.matrices(c, A, Sigma)
    store = kalman_cov(ss, Yobs, C, T, S, scale, a0, P0)
    return backward_mean(store, ss.k)[:, : ss.n]


def simulate(ss, Yobs, c, A, Sigma, scale, a0, P0, rng):
    """One Durbin-Koopman draw of the latent monthly data. Returns (T, n)."""
    n, k = ss.n, ss.k
    nT = Yobs.shape[0]
    C, T, S = ss.matrices(c, A, Sigma)
    store = kalman_cov(ss, Yobs, C, T, S, scale, a0, P0)
    chol_s = np.linalg.cholesky(S + JITTER * np.eye(n))
    chol_p = np.linalg.cholesky(P0 + JITTER * np.eye(k))
    alpha = a0 + chol_p @ rng.standard_normal(k)
    sim = np.zeros((nT, k))
    ystar = [None] * nT
    for t in range(nT):
        sim[t] = alpha
        idx, Z = store[t][0], store[t][1]
        y = np.full(Yobs.shape[1], np.nan)
        if len(idx):
            y[idx] = Yobs[t, idx] - Z @ alpha
        ystar[t] = y
        e = chol_s @ rng.standard_normal(n) * scale[t]
        alpha = C + T @ alpha
        alpha[:n] += e
    corr = backward_mean(kalman_zero_mean(store, ystar, T), k)
    return (sim + corr)[:, :n]


def minnesota_dummies(sig, p, lam, mu, kappa=10.0):
    """Dummy observations: Litterman tightness, lag decay, and sum of coefficients."""
    n = len(sig)
    D = np.diag(sig)
    k = n * p + 1
    Yd, Xd = [], []
    # Own first lag = 1, shrinkage tightening with lag.
    Xl = np.zeros((n * p, k))
    Yl = np.zeros((n * p, n))
    for l in range(p):
        Xl[l * n : (l + 1) * n, l * n : (l + 1) * n] = D * (l + 1) / lam
    Yl[: n, : n] = D / lam
    Yd.append(Yl)
    Xd.append(Xl)
    # Prior on Sigma.
    Yd.append(D)
    Xd.append(np.zeros((n, k)))
    # Nearly flat prior on the constant.
    Yd.append(np.zeros((1, n)))
    x = np.zeros((1, k))
    x[0, -1] = 1e-3
    Xd.append(x)
    # Sum of coefficients, scaled in units of each series' own volatility.
    if mu is not None:
        ybar = np.diag(kappa * sig / mu)
        x = np.zeros((n, k))
        for l in range(p):
            x[:, l * n : (l + 1) * n] = ybar
        Yd.append(ybar)
        Xd.append(x)
    return np.vstack(Yd), np.vstack(Xd)


def make_xy(y, p):
    Y = y[p:]
    X = np.hstack([y[p - l - 1 : -l - 1 if l + 1 else None] for l in range(p)])
    X = np.hstack([X, np.ones((X.shape[0], 1))])
    return Y, X


def draw_params(y, scale, p, Yd, Xd, rng, max_tries=100):
    """Normal-inverse-Wishart posterior, with s_t acting as weights."""
    from scipy.stats import invwishart

    Y, X = make_xy(y, p)
    w = 1 / scale[p:]
    Y, X = Y * w[:, None], X * w[:, None]
    Yt, Xt = np.vstack([Y, Yd]), np.vstack([X, Xd])
    XXi = np.linalg.inv(Xt.T @ Xt)
    B = XXi @ Xt.T @ Yt
    E = Yt - Xt @ B
    S = E.T @ E
    df = Yt.shape[0] - Xt.shape[1]
    n = y.shape[1]
    cX = np.linalg.cholesky(XXi + 1e-12 * np.eye(XXi.shape[0]))
    for _ in range(max_tries):
        Sigma = np.atleast_2d(invwishart.rvs(df=df, scale=S, random_state=rng))
        Bd = B + cX @ rng.standard_normal(B.shape) @ np.linalg.cholesky(Sigma).T
        A = Bd[:-1].T  # (n, n*p)
        k = A.shape[1]
        T = np.zeros((k, k))
        T[:n] = A
        if k > n:
            T[n:, :-n] = np.eye(k - n)
        if np.max(np.abs(np.linalg.eigvals(T))) < MAX_ROOT:
            return Bd[-1], A, Sigma
    return Bd[-1], A, Sigma


class MFBVAR:
    def __init__(self, n, q_idx, p=6, lam=0.2, mu=1.0, seed=1):
        self.n, self.q_idx, self.p, self.lam, self.mu = n, q_idx, p, lam, mu
        self.ss = StateSpace(n, p, q_idx)
        self.rng = np.random.default_rng(seed)
        self.draws = []

    def prior_scale(self, Yobs):
        sig = np.zeros(self.n)
        for i in range(self.n):
            s = Yobs[:, i]
            s = s[~np.isnan(s)]
            d = np.diff(s)
            sig[i] = np.std(d) / (np.sqrt(3) if i == self.q_idx else 1)
        self.sig = np.maximum(sig, 1e-3)

    def init_state(self, Yobs):
        """Initial state: first values of each series, with wide variance."""
        first = np.zeros(self.n)
        for i in range(self.n):
            s = Yobs[:, i]
            first[i] = s[~np.isnan(s)][0]
        a0 = np.tile(first, self.p)
        P0 = np.diag(np.tile((10 * self.sig) ** 2 + 25, self.p))
        return a0, P0

    def fit(self, Yobs, scale, n_iter=3000, burn=1000, thin=4, verbose=False):
        n, p = self.n, self.p
        self.prior_scale(Yobs)
        a0, P0 = self.init_state(Yobs)
        Yd, Xd = minnesota_dummies(self.sig, p, self.lam, self.mu)
        # Start from linear interpolation of the observed data.
        y = np.zeros_like(Yobs)
        for i in range(n):
            s = Yobs[:, i]
            ok = ~np.isnan(s)
            y[:, i] = np.interp(np.arange(len(s)), np.where(ok)[0], s[ok])
        self.draws = []
        for it in range(n_iter):
            c, A, Sigma = draw_params(y, scale, p, Yd, Xd, self.rng)
            y = simulate(self.ss, Yobs, c, A, Sigma, scale, a0, P0, self.rng)
            if it >= burn and (it - burn) % thin == 0:
                self.draws.append((c, A, Sigma))
            if verbose and (it + 1) % 500 == 0:
                print(f"  iter {it + 1}/{n_iter}", flush=True)
        self.a0, self.P0 = a0, P0
        return self

    def nowcast_paths(self, Yobs, scale, n_draws=None, simulate_paths=True):
        """Latent monthly paths for held-fixed parameter draws, (draws, T, n)."""
        d = self.draws if n_draws is None else self.draws[:: max(1, len(self.draws) // n_draws)]
        fn = simulate if simulate_paths else None
        out = []
        for c, A, Sigma in d:
            if simulate_paths:
                out.append(fn(self.ss, Yobs, c, A, Sigma, scale, self.a0, self.P0, self.rng))
            else:
                out.append(smooth(self.ss, Yobs, c, A, Sigma, scale, self.a0, self.P0))
        return np.stack(out)
