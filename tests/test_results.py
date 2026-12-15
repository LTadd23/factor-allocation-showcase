from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fam.diagnostics import ols_table, prs_necessary
from fam.factors import macro_factors
from fam.metrics import (active_share, apply_costs, backtest, evaluate, max_drawdown, monthly_returns,
                         rf_monthly, summary, trades)
from fam.universe import ASSETS, RISKY

NAMES = ["KR", "TAA", "Bench"]


@pytest.fixture(scope="module")
def simulated():
    # three years of simulated daily returns and random long-only weights set at each month end
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", "2022-12-30")
    R = pd.DataFrame(rng.normal(0.0003, 0.01, (len(days), len(ASSETS))), index=days, columns=ASSETS)
    R["RF"] = 0.00005
    ends = pd.DatetimeIndex(days.to_series().groupby(days.to_period("M")).max())
    W = pd.DataFrame(rng.dirichlet(np.ones(len(RISKY)), len(ends)), index=ends, columns=RISKY)
    W["RF"] = 0.0
    return R, W


def test_weights_apply_from_the_next_day(simulated):
    R, W = simulated
    r = backtest(W, R)
    first = R.index[R.index > W.index[0]][0]
    assert r.index[0] == first
    assert r.iloc[0] == pytest.approx(R.loc[first] @ W.iloc[0])


def test_monthly_return_is_weighted_asset_return(simulated):
    R, W = simulated
    r, assets = monthly_returns(backtest(W, R)), monthly_returns(R)
    for t in W.index[:-1]:
        month = t.to_period("M") + 1
        assert r[month] == pytest.approx(assets.loc[month] @ W.loc[t])


def test_constant_single_asset_needs_no_trades(simulated):
    R, W = simulated
    single = W * 0.0
    single["AGG"] = 1.0
    assert trades(single, R).abs().max() < 1e-12


def test_costs_are_charged_in_the_following_month(simulated):
    R, W = simulated
    gross, trade = monthly_returns(backtest(W, R)), trades(W, R)
    drag = gross - apply_costs(gross, trade, 0.0019)
    assert drag.iloc[0] == 0
    for t in trade.index[:-1]:
        assert drag[t.to_period("M") + 1] == pytest.approx(0.0019 * trade[t])


def test_summary_against_definitions(simulated):
    R, W = simulated
    r, rf = monthly_returns(backtest(W, R)), rf_monthly(R["RF"])
    bench = monthly_returns(R[RISKY].mean(axis=1)).reindex(r.index)
    m, ex, active = summary(r, rf, bench), r - rf.reindex(r.index), r - bench
    assert m["Sharpe"] == pytest.approx(ex.mean() / ex.std() * np.sqrt(12))
    assert m["IR"] == pytest.approx(active.mean() / active.std() * np.sqrt(12))
    assert m["IR"] == pytest.approx(m["Excess (%)"] / m["TEV (%)"])


def test_turnover_is_per_year(simulated):
    R, W = simulated
    period = ("2020-03", "2022-02")
    trade = trades(W, R)
    k = trade.index.to_period("M") + 1
    inside = trade[(k >= pd.Period(period[0], "M")) & (k <= pd.Period(period[1], "M"))]
    assert evaluate(W, R, R["RF"], period)["Turnover (%)"] == pytest.approx(inside.sum() / 2 * 100)


def test_active_share_and_drawdown():
    bench = pd.Series(0.0, index=ASSETS)
    bench["R1000"] = 1.0
    other = pd.DataFrame([bench, bench], index=pd.to_datetime(["2020-01-31", "2020-02-28"]))
    assert active_share(other, bench) == 0
    other[["R1000", "AGG"]] = [0.0, 1.0]
    assert active_share(other, bench) == pytest.approx(100)
    assert max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-50)


def test_diagnostics_recover_the_factor_structure(simulated):
    R, _ = simulated
    F = macro_factors(R, R["R1000"])
    tab = ols_table(R[RISKY], F)
    assert tab.loc["TIPS", "R2"] == pytest.approx(1)
    assert tab.loc["AGG", ["b_INFLTN", "b_REAL"]].values == pytest.approx([1, 1])
    assert list(prs_necessary(R[RISKY], F).index) == ["GRWTH", "INFLTN", "REAL"]


def readme_table(heading):
    text = Path("README.md").read_text().split(f"{heading}\n")[1].split("\n#")[0]
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in text.splitlines() if line.startswith("|")]
    return {r[0]: [c.strip("%") for c in r[1:]] for r in rows[2:]}


def assert_rounded(shown, values):
    assert len(shown) == len(values)
    for text, v in zip(shown, values):
        if text == "-":
            assert np.isnan(v)
        else:
            digits = len(text.split(".")[1]) if "." in text else 0
            assert abs(float(text) - v) <= 0.5 * 10 ** -digits + 6e-4, (text, v)


def test_readme_performance_matches_csv():
    labels = ["AnnRet (%)", "AnnStd (%)", "Sharpe", "Max DD (%)", "Excess (%)", "TEV (%)", "IR",
              "Active Share (pp)", "Turnover (%)"]
    csv = pd.concat([pd.read_csv(f"results/{f}.csv", index_col=0, header=[0, 1]) for f in ["performance", "risk"]])
    for shown, label in zip(readme_table("### Bayesian extension").values(), labels, strict=True):
        assert_rounded(shown, csv["Full sample"].loc[label, NAMES].astype(float).values)


def test_readme_replication_and_costs_match_csv():
    replication = pd.read_csv("results/replication.csv", index_col=0)
    for shown, values in zip(readme_table("### Replication of the paper").values(), replication.values, strict=True):
        assert_rounded(shown, values)
    rows, grid = readme_table("### Transaction costs"), pd.read_csv("results/costs_grid.csv", index_col=[0, 1])
    for s in NAMES:
        assert_rounded(rows[f"Sharpe ratio, {s}"], grid.loc[("Sharpe net", s)].values)
    assert_rounded(rows["Information ratio vs Bench, KR"], grid.loc[("IR vs Bench", "KR")].values)
