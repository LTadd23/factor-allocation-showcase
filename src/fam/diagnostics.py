import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2


def ols_table(R, F):
    # asset-by-asset OLS on the factors with White (HC0) standard errors: R2, coefficients and t-stats
    X = sm.add_constant(F)
    rows = {}
    for a in R.columns:
        fit = sm.OLS(R[a], X).fit(cov_type="HC0")
        rows[a] = {"R2": fit.rsquared}
        for f in F.columns:
            rows[a][f"b_{f}"] = fit.params[f]
            rows[a][f"t_{f}"] = fit.tvalues[f]
    return pd.DataFrame(rows).T


def format_ols(tab, factors):
    # "coef (t)" strings for display; t is omitted when the fit is exact (R2 = 1)
    exact = tab["R2"] > 1 - 1e-10
    out = pd.DataFrame({"R2": tab["R2"].round(3)})
    for f in factors:
        out[f] = [f"{b:.3f} (-)" if e else f"{b:.3f} ({t:.2f})"
                  for b, t, e in zip(tab[f"b_{f}"], tab[f"t_{f}"], exact)]
    return out


def ols_aggregate(R, F):
    # per factor: mean multivariate R2, R2 lost when the factor is dropped, assets with |t| >= 1.96 univariate
    r2 = ols_table(R, F)["R2"].mean()
    rows = {}
    for f in F.columns:
        t_uni = ols_table(R, F[[f]])[f"t_{f}"]
        rows[f] = {"Mean R2": r2, "dR2 incr.": r2 - ols_table(R, F.drop(columns=f))["R2"].mean(),
                   "N |t|>=1.96 uni": int((t_uni.abs() >= 1.96).sum())}
    return pd.DataFrame(rows).T.astype({"N |t|>=1.96 uni": int})


def asymptotic_pcs(R, L):
    # Connor and Korajczyk (1988): first L eigenvectors of R R'/T, scaled by sqrt(T)
    X = R - R.mean(axis=0)
    T = len(X)
    vals, vecs = np.linalg.eigh(X @ X.T / T)
    return vecs[:, ::-1][:, :L] * np.sqrt(T)


def canonical_correlations(F, E):
    # singular values of Qf'Qe, with Qf and Qe orthonormal bases of the centred F and E;
    # returns rho in decreasing order and the canonical variates on the E side
    Qf, _ = np.linalg.qr(F - F.mean(axis=0))
    Qe, _ = np.linalg.qr(E - E.mean(axis=0))
    _, rho, Vt = np.linalg.svd(Qf.T @ Qe)
    return rho, Qe @ Vt.T


def bartlett_pvalues(rho, T, K, L):
    # sequential chi-square tests of rho_k = ... = rho_min(K,L) = 0
    n = len(rho)
    coef = T - 1 - (K + L + 1) / 2
    stat = [-coef * np.sum(np.log(np.clip(1 - rho[k:] ** 2, 1e-12, None))) for k in range(n)]
    dof = [(K - k) * (L - k) for k in range(n)]
    return chi2.sf(stat, dof)


def prs_necessary(R, F, n_sub=5, L=5):
    # necessary condition of Pukthuanthong, Roll and Subrahmanyam (2019): a genuine factor must be
    # related to the systematic part of the return covariance. On each sub-period the significant
    # canonical variates of the PCs are regressed on the factors; a factor passes if its mean |t| >= 1.96
    K = F.shape[1]
    tstats = {f: [] for f in F.columns}
    for R_sub, F_sub in zip(np.array_split(R.values, n_sub), np.array_split(F.values, n_sub)):
        rho, V = canonical_correlations(F_sub, asymptotic_pcs(R_sub, L))
        sig = bartlett_pvalues(rho, len(R_sub), K, L) < 0.05
        X = sm.add_constant(F_sub)
        for k in np.where(sig)[0]:
            t = sm.OLS(V[:, k], X).fit().tvalues[1:]
            for f, tk in zip(F.columns, t):
                tstats[f].append(abs(tk))
    rows = {}
    for f, t in tstats.items():
        t = np.array(t)
        rows[f] = {"N sig. CC": len(t), "Mean |t|": t.mean(), "N |t|>=2.5": int((t >= 2.5).sum()),
                   "PASS": bool(t.mean() >= 1.96)}
    return pd.DataFrame(rows).T
