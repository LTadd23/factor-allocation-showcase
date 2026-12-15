# Factor-based asset allocation: replication and a Bayesian extension

Code and results from the master's thesis *Allocazione dinamica multi-asset: un approccio Black-Litterman fattoriale con view walk-forward* (Leonardo Taddei, LUISS Guido Carli, Department of Economics and Finance, academic year 2025/2026; supervisor Prof. Hlafo Alfie Mimun, co-supervisor Prof. Valerio Marchisio).

The thesis replicates the factor allocation framework of Bender, Sun and Thomas (2019), in which a multi-asset portfolio is built by allocating to macro and style factors and then mapping the factor allocation back to assets. It then replaces the frequentist factor forecasts with the Bayesian model of Kolm and Ritter (2021), where the tactical factor views update a prior centred on the cap-weighted benchmark, and studies how both versions hold up once transaction costs are charged ex post or included in the optimizer as in DeMiguel, Martin-Utrera and Uppal (2024). The results cover January 2012 - December 2025 on daily data from Refinitiv, Bloomberg and FRED.

## Pipeline

```mermaid
flowchart LR
    D[1. Data<br/>asset and factor returns] --> B[2. Factor exposures<br/>rolling OLS betas, standardized]
    B --> P[3. Factor-mimicking portfolios<br/>GLS, zero investment]
    P --> Q[4. Factor forecasts<br/>mean and covariance of FMP returns]
    Q --> L[5. Factor allocation<br/>TAA, 12-month forecasts]
    L --> A[6. Implied asset alphas]
    A --> W[7. Asset allocation<br/>bounded mean-variance optimizer]
    Q --> KR[KR: benchmark prior<br/>updated with factor views]
    KR --> W
    W --> C[Transaction costs<br/>ex post and cost-aware]
```

Steps 1-7 are the seven steps of Bender et al. (2019). The KR branch replaces step 5 with the posterior expected returns of the Bayesian model and feeds them to the same asset optimizer.

## Data

Daily total returns in USD from 2007, nine risky asset classes plus cash:

| Asset class | Series | Source |
|---|---|---|
| US large cap equity | Russell 1000 | Refinitiv |
| US small cap equity | Russell 2000 | Refinitiv |
| US real estate | FTSE NAREIT, with distributions from VNQ | Refinitiv, Yahoo Finance |
| Emerging markets equity | MSCI Emerging Markets | Refinitiv |
| US aggregate bonds | 62% US Treasury, 38% US Corporate index | Bloomberg |
| US high yield | US Corporate High Yield index | Bloomberg |
| US inflation-linked bonds | iShares TIPS Bond ETF, with distributions | Refinitiv, Yahoo Finance |
| Gold | SPDR Gold Trust | Exchange closing prices |
| Commodities | iPath Bloomberg Commodity ETN | Refinitiv |
| Cash | 3-month T-bill | FRED |

The growth factor is the MSCI North America return.

## Main results

Portfolios are rebalanced monthly. TAA is the tactical factor portfolio of Bender et al. (2019), KR is the Bayesian extension, Bench is the cap-weighted portfolio of the nine asset classes with constant capitalisations, rebalanced annually. Weights set at a month-end close earn returns from the next trading day. Sharpe ratios are computed on returns in excess of the 3-month T-bill. The tables are in `results/`; they come from the current version of the data set and code, revised after the thesis was submitted, so they can differ from the printed tables.

### Replication of the paper

Exhibit 13 of Bender et al. (2019), January 2012 - September 2016:

| | TAA replica | TAA paper |
|---|---|---|
| Annualized return | 7.9% | 8% |
| Annualized volatility | 9.2% | 9% |
| Sharpe ratio | 0.85 | 0.87 |
| Turnover (one-way per year) | 260% | 229% |

Return, risk and Sharpe ratio are close to the published values, with a somewhat higher turnover.

### Bayesian extension

Full sample, January 2012 - December 2025:

| | KR | TAA | Bench |
|---|---|---|---|
| Annualized return (%) | 10.45 | 8.10 | 8.80 |
| Annualized volatility (%) | 8.86 | 11.43 | 8.93 |
| Sharpe ratio | 1.00 | 0.57 | 0.81 |
| Maximum drawdown (%, daily) | -18.6 | -31.7 | -21.2 |
| Excess return vs Bench (%) | 1.65 | -0.69 | - |
| Tracking error vs Bench (%) | 2.91 | 5.90 | - |
| Information ratio vs Bench | 0.57 | -0.12 | - |
| Active share (pp) | 38.8 | 61.6 | - |
| Turnover (%, two-way per year) | 382 | 625 | 7 |

KR has a higher Sharpe ratio than TAA and the benchmark, with a smaller drawdown than both. TAA trails the benchmark both in the paper window and after it.

![Cumulative wealth of KR, TAA and the benchmark](results/fig_wealth.png)

### Transaction costs

Proportional costs charged ex post on the amount traded, buys plus sells, for every portfolio:

| Cost per unit traded | 0% | 0.05% | 0.10% | 0.19% | 0.30% | 0.50% |
|---|---|---|---|---|---|---|
| Sharpe ratio, KR | 1.00 | 0.98 | 0.96 | 0.92 | 0.87 | 0.79 |
| Sharpe ratio, TAA | 0.57 | 0.54 | 0.51 | 0.47 | 0.41 | 0.29 |
| Sharpe ratio, Bench | 0.81 | 0.81 | 0.81 | 0.81 | 0.81 | 0.80 |
| Information ratio vs Bench, KR | 0.57 | 0.50 | 0.44 | 0.32 | 0.18 | -0.08 |

At 0.19% per unit traded, the baseline for a European retail investor, KR keeps a higher Sharpe ratio than the benchmark; at 0.50% it no longer does.

### Bootstrap

The whole pipeline is re-estimated on 300 synthetic histories drawn with a stationary block bootstrap, expected block length twelve months:

- KR has a higher Sharpe ratio than TAA in 89% of the histories, with a mean difference of 0.20 and a 90% interval of [-0.06, 0.44].
- KR has a higher Sharpe ratio than the benchmark in 68% of the histories; the mean difference is small, 0.04, with a 90% interval of [-0.09, 0.17].
- The mean Sharpe ratio is 0.68 for KR, 0.48 for TAA and 0.64 for the benchmark.

![Bootstrap distribution of the Sharpe ratio](results/fig_bootstrap.png)

## Repository

```
results/            tables and figures of the main results
src/fam/
  universe.py       asset classes
  factors.py        growth, inflation and real-rate factor series; momentum and volatility characteristics
  diagnostics.py    OLS with HC0 errors, necessary condition of Pukthuanthong, Roll and Subrahmanyam (2019)
  metrics.py        buy-and-hold backtest, performance, relative and risk metrics, ex-post costs
  plots.py          wealth, weight and sensitivity plots
tests/              backtest, metrics and diagnostics on simulated data; README tables against the csv files
```

`pip install -r requirements.txt` and `pytest` from the repository root run the tests.

## Stack

- numpy: linear algebra of the exposures, mimicking portfolios and covariance matrices.
- pandas: daily and monthly return handling, rebalance calendars, result tables.
- scipy: constrained optimisation in the private pipeline; chi-square distribution for the Bartlett test here.
- statsmodels: OLS with White standard errors in the diagnostics.
- joblib: parallel bootstrap (private pipeline).
- matplotlib: figures.
- pytest: tests.

## What is not included

The Refinitiv and Bloomberg series are licensed, so the results are published as tables and figures and cannot be recomputed from this repository. The functions that compute the metrics are included and tested on simulated data.

The model itself is not published: estimation of the factor exposures and of the factor-mimicking portfolios, the factor forecasts and their covariance, the factor allocation and the implied asset alphas, the asset optimizer, the Bayesian model with its calibration, and the cost-aware optimizer. That code produces investment decisions and stays private. Estimation windows and weight bounds follow the paper.

## References

- Bender, J., Sun, J. L. and Thomas, R. (2019). Asset Allocation vs. Factor Allocation - Can We Build a Unified Method? *Journal of Portfolio Management*, 45(2), 9-22.
- Kolm, P. N. and Ritter, G. (2021). Factor Investing with Black-Litterman-Bayes: Incorporating Factor Views and Priors in Portfolio Construction. *Journal of Portfolio Management*, 47(2), 113-126.
- DeMiguel, V., Martin-Utrera, A. and Uppal, R. (2024). A Multifactor Perspective on Volatility-Managed Portfolios. *Journal of Finance*, 79(6), 3859-3891.
- Pukthuanthong, K., Roll, R. and Subrahmanyam, A. (2019). A Protocol for Factor Identification. *Review of Financial Studies*, 32(4), 1573-1607.
- Connor, G. and Korajczyk, R. A. (1988). Risk and Return in an Equilibrium APT: Application of a New Test Methodology. *Journal of Financial Economics*, 21(2), 255-289.

## License

All rights reserved. The material may be read and cited with attribution; it may not be redistributed or used commercially without written permission. See `LICENSE`. Nothing here is investment advice.

Author: Leonardo Taddei
