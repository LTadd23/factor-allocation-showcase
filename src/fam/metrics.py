import numpy as np
import pandas as pd

from fam.universe import RISKY


def rf_monthly(rf_d):
    return (1 + rf_d).groupby(rf_d.index.to_period("M")).prod() - 1


def backtest(weights, R_d):
    # buy-and-hold between rebalances: weights set at the close of t earn returns from the next day
    # up to and including the next rebalance date; returns the daily return series
    dates, cols = weights.index, list(weights.columns)
    paths, level = [], 1.0
    for i, t in enumerate(dates):
        t1 = dates[i + 1] if i + 1 < len(dates) else R_d.index[-1]
        chunk = R_d.loc[(R_d.index > t) & (R_d.index <= t1), cols]
        if len(chunk) == 0:
            continue
        path = level * ((1 + chunk).cumprod() * weights.loc[t].values).sum(axis=1)
        paths.append(path)
        level = path.iloc[-1]
    wealth = pd.concat(paths)
    return (wealth / wealth.shift(1).fillna(1) - 1).rename(None)


def monthly_returns(ret_d):
    return (1 + ret_d).groupby(ret_d.index.to_period("M")).prod() - 1


def trades(weights, R_d):
    # sum of |w_t - w_drifted| at each rebalance after the first (buys plus sells)
    dates, out = weights.index, {}
    for t0, t1 in zip(dates[:-1], dates[1:]):
        chunk = R_d.loc[(R_d.index > t0) & (R_d.index <= t1), weights.columns]
        held = weights.loc[t0] * (1 + chunk).prod()
        out[t1] = (weights.loc[t1] - held / held.sum()).abs().sum()
    return pd.Series(out, dtype=float)


def apply_costs(ret_m, trade, c):
    # a cost c per unit traded is subtracted from the return of the month after the rebalance
    net = ret_m.copy()
    for t, d in trade.items():
        m = t.to_period("M") + 1
        if m in net.index:
            net.loc[m] -= c * d
    return net


def active_share(weights, w_bench):
    # half the L1 distance from the benchmark at each rebalance, averaged over time, in pp
    return float((weights[RISKY] - w_bench[RISKY]).abs().sum(axis=1).mean() / 2 * 100)


def summary(ret_m, rf_m, bench_m=None):
    # ret_m, rf_m and bench_m are indexed by calendar month; annualization: mean x 12, std x sqrt(12)
    ex = ret_m - rf_m.reindex(ret_m.index)
    assert ex.notna().all()
    down = np.sqrt((ex.clip(upper=0) ** 2).mean() * 12)
    var = np.percentile(ret_m, 5)
    out = {"AnnRet (%)": ret_m.mean() * 1200, "AnnStd (%)": ret_m.std() * np.sqrt(12) * 100,
           "Sharpe": ex.mean() * 12 / (ex.std() * np.sqrt(12)), "Sortino": ex.mean() * 12 / down,
           "VaR 95% (%)": var * 100, "CVaR 95% (%)": ret_m[ret_m <= var].mean() * 100,
           "Hit rate (%)": (ret_m > 0).mean() * 100}
    if bench_m is not None:
        d = ret_m - bench_m.reindex(ret_m.index)
        assert d.notna().all()
        er, te = d.mean() * 12, d.std() * np.sqrt(12)
        out.update({"Excess (%)": er * 100, "TEV (%)": te * 100, "IR": er / te})
    return out


def max_drawdown(ret_d):
    # on the daily wealth path, in %
    wealth = np.concatenate([[1.0], (1 + ret_d).cumprod().values])
    return float((wealth / np.maximum.accumulate(wealth) - 1).min() * 100)


def evaluate(weights, R_d, rf_d, period, bench_m=None, w_bench=None, cost=0.0):
    # full row of metrics for the months in period = (first, last)
    first, last = pd.Period(period[0], "M"), pd.Period(period[1], "M")
    ret_d = backtest(weights, R_d)
    trade = trades(weights, R_d)
    ret_m = apply_costs(monthly_returns(ret_d), trade, cost).loc[first:last]
    months = ret_d.index.to_period("M")
    in_period = weights.index.to_period("M") + 1
    out = summary(ret_m, rf_monthly(rf_d), bench_m)
    out["Max DD (%)"] = max_drawdown(ret_d[(months >= first) & (months <= last)])
    k = trade.index.to_period("M") + 1
    out["Turnover (%)"] = float(trade[(k >= first) & (k <= last)].sum() / (len(ret_m) / 12) * 100)
    if w_bench is not None:
        out["Active Share (pp)"] = active_share(weights[(in_period >= first) & (in_period <= last)], w_bench)
    return out
