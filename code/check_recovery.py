"""Correctness check: does the sampler recover a known latent monthly series?

Simulate a VAR(2), hide the monthly values of the first series, observe only its
quarterly averages, and compare the estimated monthly path with the truth. Also
check that the second series, kept observed, is reproduced exactly.
"""
import numpy as np

from mfbvar import MFBVAR

rng = np.random.default_rng(7)
T, n = 240, 3
A1 = np.array([[0.75, 0.25, 0.0], [0.05, 0.7, 0.1], [0.0, 0.1, 0.6]])
y = np.zeros((T, n))
for t in range(1, T):
    y[t] = A1 @ y[t - 1] + rng.standard_normal(n)

obs = y.copy()
obs[:, 0] = np.nan
for t in range(2, T, 3):
    obs[t, 0] = y[t - 2 : t + 1, 0].mean()
scale = np.ones(T)
m = MFBVAR(n, 0, p=3, lam=0.5, mu=None, seed=1)
m.fit(obs, scale, n_iter=1500, burn=500, thin=5)
paths = m.nowcast_paths(obs, scale, n_draws=200)
est = paths.mean(axis=0)
A = np.mean([d[1][:, :n] for d in m.draws], axis=0)

print("corr(estimated, true) hidden monthly series:", round(np.corrcoef(est[3:, 0], y[3:, 0])[0, 1], 3))
print("corr(interpolated, true) benchmark:", round(np.corrcoef(
    np.interp(np.arange(T), np.arange(2, T, 3), y[2::3, 0])[3:], y[3:, 0])[0, 1], 3))
print("max abs error, observed series:", round(np.abs(est[:, 1] - y[:, 1]).max(), 6))
q_err = max(abs(paths[0, t - 2 : t + 1, 0].mean() - obs[t, 0]) for t in range(2, T, 3))
print("max abs quarterly aggregation error, one draw:", round(q_err, 6))
print("true A1:\n", A1, "\nposterior mean A1:\n", A.round(2))
