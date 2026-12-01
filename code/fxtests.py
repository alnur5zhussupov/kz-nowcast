"""Small test helpers shared by the USD/KZT scripts."""
import numpy as np


def nw_se(u, Z, lags):
    """Newey-West standard errors of OLS coefficients."""
    n = len(u)
    S = Z * u[:, None]
    V_ = S.T @ S
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = S[l:].T @ S[:-l]
        V_ += w * (G + G.T)
    Bread = np.linalg.inv(Z.T @ Z)
    return np.sqrt(np.diag(Bread @ V_ @ Bread)) * np.sqrt(n / max(n - Z.shape[1], 1))


def dm(e_model, e_base, h):
    """Harvey-Leybourne-Newbold corrected DM test on absolute errors. Negative favours the model."""
    d = np.abs(e_model) - np.abs(e_base)
    n = len(d)
    u = d - d.mean()
    v = u @ u / n
    for l in range(1, h):
        v += 2 * (1 - l / h) * (u[l:] @ u[:-l]) / n
    stat = d.mean() / np.sqrt(v / n) if v > 0 else np.nan
    return stat * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
