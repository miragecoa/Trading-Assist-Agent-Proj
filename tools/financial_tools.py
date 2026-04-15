"""
Financial calculation tools for the Trading Assist Agent.
All tools operate on historical annual/quarterly data — no real-time or tick-level data.

Tool list:
  - get_annual_returns       : fetch unadjusted annual price returns from yfinance
  - compute_correlation_matrix: Pearson correlation matrix from return series
  - compute_portfolio_variance: w^T * Sigma * w using sample covariance
  - compute_sharpe_ratio     : (mean_return - rf) / sample_std_dev
  - compute_portfolio_return : weighted sum of individual returns for one year
"""

import numpy as np
import yfinance as yf
from langchain_core.tools import tool


def _extract_return(val):
    """Extract return_pct from either new dict format or legacy float format."""
    if isinstance(val, dict) and "return_pct" in val:
        return val["return_pct"]
    return val


# ---------------------------------------------------------------------------
# 1. get_annual_returns
# ---------------------------------------------------------------------------

@tool
def get_annual_returns(tickers: list[str], start_year: int, end_year: int) -> dict:
    """
    Fetch unadjusted annual price returns (close-to-close) for a list of tickers.

    Args:
        tickers:    List of ticker symbols, e.g. ["AAPL", "MSFT", "NVDA"]
        start_year: First year of returns, e.g. 2019
        end_year:   Last year of returns, e.g. 2023

    Returns:
        dict mapping ticker -> {year: {return_pct, start_price, end_price}, ...}
        Return is ((year_end_close - prev_year_end_close) / prev_year_end_close) * 100
        rounded to 2 decimal places.

    Example:
        get_annual_returns(["AAPL"], 2022, 2022)
        -> {"AAPL": {"2022": {"return_pct": -26.42, "start_price": 173.80, "end_price": 127.88}}}
    """
    fetch_start = f"{start_year - 1}-12-01"
    fetch_end   = f"{end_year}-12-31"

    result = {}
    for ticker in tickers:
        try:
            raw = yf.download(ticker, start=fetch_start, end=fetch_end,
                              auto_adjust=True, progress=False)
            if raw.empty:
                result[ticker] = {"error": "no data returned"}
                continue

            # Flatten MultiIndex columns if present (yfinance 1.x returns (Price, Ticker))
            if isinstance(raw.columns, __import__("pandas").MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            # Keep only December year-end closes (split/dividend-adjusted)
            raw.index = raw.index.tz_localize(None) if raw.index.tzinfo else raw.index
            raw["year"] = raw.index.year
            raw["month"] = raw.index.month

            year_ends = (
                raw[raw["month"] == 12]
                .groupby("year")["Close"]
                .last()
            )

            returns = {}
            years = range(start_year, end_year + 1)
            for yr in years:
                if yr in year_ends.index and (yr - 1) in year_ends.index:
                    p0 = float(year_ends[yr - 1])
                    p1 = float(year_ends[yr])
                    returns[str(yr)] = {
                        "return_pct": round((p1 - p0) / p0 * 100, 2),
                        "start_price": round(p0, 2),
                        "end_price": round(p1, 2),
                    }
                else:
                    returns[str(yr)] = None

            result[ticker] = returns

        except Exception as e:
            result[ticker] = {"error": str(e)}

    return result


# ---------------------------------------------------------------------------
# 2. compute_correlation_matrix
# ---------------------------------------------------------------------------

@tool
def compute_correlation_matrix(returns_dict: dict) -> dict:
    """
    Compute the pairwise Pearson sample correlation matrix from annual return series.

    Args:
        returns_dict: Output of get_annual_returns, e.g.
                      {"AAPL": {"2019": 88.98, "2020": 82.14, ...},
                       "MSFT": {"2019": 57.74, "2020": 42.55, ...}}
                      All tickers must share the same years; None values are dropped.

    Returns:
        {
          "tickers": ["AAPL", "MSFT", ...],
          "matrix":  [[1.0, 0.84, ...], [0.84, 1.0, ...], ...],   # rounded to 4 dp
          "pairs":   {"AAPL-MSFT": 0.84, ...}                      # all unique pairs
        }
    """
    tickers = list(returns_dict.keys())
    if len(tickers) < 2:
        return {"error": "Need at least 2 tickers"}

    # Align years across all tickers
    all_years = sorted(
        set.intersection(*[
            {yr for yr, v in series.items() if _extract_return(v) is not None}
            for series in returns_dict.values()
        ])
    )
    if len(all_years) < 2:
        return {"error": "Need at least 2 overlapping years with non-null returns"}

    matrix_data = np.array([
        [_extract_return(returns_dict[t][yr]) for yr in all_years]
        for t in tickers
    ], dtype=float)

    n = matrix_data.shape[1]
    means = matrix_data.mean(axis=1, keepdims=True)
    deviations = matrix_data - means
    cov_matrix = (deviations @ deviations.T) / (n - 1)
    std_devs = np.sqrt(np.diag(cov_matrix))
    corr_matrix = cov_matrix / np.outer(std_devs, std_devs)
    corr_matrix = np.clip(np.round(corr_matrix, 4), -1.0, 1.0)

    pairs = {}
    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            key = f"{tickers[i]}-{tickers[j]}"
            pairs[key] = round(float(corr_matrix[i, j]), 2)

    return {
        "tickers": tickers,
        "years_used": all_years,
        "matrix": [[round(float(v), 4) for v in row] for row in corr_matrix],
        "pairs": pairs,
    }


# ---------------------------------------------------------------------------
# 3. compute_portfolio_variance
# ---------------------------------------------------------------------------

@tool
def compute_portfolio_variance(weights: dict, returns_dict: dict) -> dict:
    """
    Compute portfolio variance using the full sample covariance matrix: w^T * Sigma * w.

    Args:
        weights:      {ticker: weight}, e.g. {"AAPL": 0.20, "MSFT": 0.20, ...}
                      Weights must sum to 1.0 (±0.01 tolerance).
        returns_dict: Output of get_annual_returns for the same tickers.

    Returns:
        {
          "portfolio_variance":  <float, %-squared, 4 dp>,
          "portfolio_std_dev":   <float, %, 4 dp>,
          "covariance_matrix":   {ticker: {ticker: value, ...}, ...},
          "years_used":          [...]
        }
    """
    tickers = list(weights.keys())
    weight_sum = sum(weights.values())
    if abs(weight_sum - 1.0) > 0.01:
        return {"error": f"Weights sum to {weight_sum:.4f}, must be 1.0 ± 0.01"}

    all_years = sorted(
        set.intersection(*[
            {yr for yr, v in returns_dict[t].items() if _extract_return(v) is not None}
            for t in tickers
        ])
    )
    if len(all_years) < 2:
        return {"error": "Need at least 2 overlapping years with non-null returns"}

    ret_matrix = np.array([
        [_extract_return(returns_dict[t][yr]) for yr in all_years]
        for t in tickers
    ], dtype=float)

    n = ret_matrix.shape[1]
    means = ret_matrix.mean(axis=1, keepdims=True)
    deviations = ret_matrix - means
    cov_matrix = (deviations @ deviations.T) / (n - 1)

    w = np.array([weights[t] for t in tickers])
    portfolio_variance = float(w @ cov_matrix @ w)
    portfolio_std_dev  = float(np.sqrt(portfolio_variance))

    cov_dict = {
        tickers[i]: {tickers[j]: round(float(cov_matrix[i, j]), 4) for j in range(len(tickers))}
        for i in range(len(tickers))
    }

    return {
        "portfolio_variance": round(portfolio_variance, 4),
        "portfolio_std_dev":  round(portfolio_std_dev, 4),
        "covariance_matrix":  cov_dict,
        "years_used":         all_years,
    }


# ---------------------------------------------------------------------------
# 4. compute_sharpe_ratio
# ---------------------------------------------------------------------------

@tool
def compute_sharpe_ratio(returns: list[float], risk_free_rate: float = 2.0) -> dict:
    """
    Compute the Sharpe ratio from a list of annual returns.

    Args:
        returns:         List of annual returns in %, e.g. [88.98, 82.14, 34.79, -26.42, 49.01]
        risk_free_rate:  Annual risk-free rate in %, default 2.0

    Returns:
        {
          "mean_return":    <float, %>,
          "std_dev":        <float, %, sample std dev>,
          "excess_return":  <float, %>,
          "sharpe_ratio":   <float, 2 dp>
        }
    """
    if len(returns) < 2:
        return {"error": "Need at least 2 return observations"}

    arr = np.array(returns, dtype=float)
    mean_ret   = float(arr.mean())
    std_dev    = float(arr.std(ddof=1))          # sample std dev (ddof=1)
    excess_ret = mean_ret - risk_free_rate
    sharpe     = excess_ret / std_dev if std_dev > 0 else None

    return {
        "mean_return":   round(mean_ret, 4),
        "std_dev":       round(std_dev, 4),
        "excess_return": round(excess_ret, 4),
        "sharpe_ratio":  round(sharpe, 2) if sharpe is not None else None,
    }


# ---------------------------------------------------------------------------
# 5. compute_portfolio_return
# ---------------------------------------------------------------------------

@tool
def compute_portfolio_return(weights: dict, annual_returns: dict) -> dict:
    """
    Compute weighted portfolio return for a single year.

    Args:
        weights:        {ticker: weight}, e.g. {"AAPL": 0.20, "MSFT": 0.20, ...}
        annual_returns: {ticker: return_pct}, e.g. {"AAPL": -26.42, "MSFT": -28.00, ...}

    Returns:
        {
          "portfolio_return": <float, %, 2 dp>,
          "contributions":    {ticker: contribution_pct, ...}
        }
    """
    missing = [t for t in weights if t not in annual_returns]
    if missing:
        return {"error": f"Missing returns for: {missing}"}

    contributions = {
        t: round(weights[t] * annual_returns[t], 4)
        for t in weights
    }
    total = sum(contributions.values())

    return {
        "portfolio_return": round(total, 2),
        "contributions": contributions,
    }


# ---------------------------------------------------------------------------
# Tool registry (for LangChain agent)
# ---------------------------------------------------------------------------

TOOLS = [
    get_annual_returns,
    compute_correlation_matrix,
    compute_portfolio_variance,
    compute_sharpe_ratio,
    compute_portfolio_return,
]
