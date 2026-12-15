import numpy as np
import pandas as pd


def macro_factors(R, market):
    # Bender et al. (2019): growth = equity market, inflation = nominal minus real bonds, real rates = TIPS
    return pd.DataFrame({"GRWTH": market, "INFLTN": R["AGG"] - R["TIPS"], "REAL": R["TIPS"]})


def momentum(R, window=252):
    # trailing 12-month compound return of each asset
    return np.exp(np.log1p(R).rolling(window).sum()) - 1


def volatility(R, window=252):
    # trailing 1-year standard deviation of daily returns
    return R.rolling(window).std()
