"""
Unit tests for financial_tools.py.
Validates each tool against ground truth from dataset_numerical_accuracy.json.
Run: python -m pytest tools/test_tools.py -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from tools.financial_tools import (
    get_annual_returns,
    compute_correlation_matrix,
    compute_portfolio_variance,
    compute_sharpe_ratio,
    compute_portfolio_return,
)

TOLERANCE = 0.5   # ±0.5 percentage points for return figures
RATIO_TOL = 0.02  # ±0.02 for ratios and correlations

# Ground truth from computations_reference.json
GROUND_TRUTH_RETURNS = {
    "AAPL": {"2019": 88.98, "2020": 82.14, "2021": 34.79, "2022": -26.42, "2023": 49.01},
    "MSFT": {"2019": 57.74, "2020": 42.55, "2021": 52.40, "2022": -28.00, "2023": 58.19},
    "NVDA": {"2019": 77.04, "2020": 122.18,"2021": 125.50,"2022": -50.27, "2023": 238.97},
    "SPY":  {"2019": 31.23, "2020": 18.32, "2021": 28.72, "2022": -18.16, "2023": 26.18},
    "BND":  {"2019": 8.84,  "2020": 7.51,  "2021": -2.00, "2022": -13.08, "2023": 5.64},
}

PORTFOLIO_WEIGHTS = {"AAPL": 0.20, "MSFT": 0.20, "NVDA": 0.20, "SPY": 0.25, "BND": 0.15}


# ---------------------------------------------------------------------------
# compute_sharpe_ratio (pure math — no network, fast)
# ---------------------------------------------------------------------------

def test_sharpe_aapl():
    """N11-style: AAPL 2019-2023, rf=2.0% -> mean=45.70, std=46.18, sharpe=~0.95"""
    aapl = list(GROUND_TRUTH_RETURNS["AAPL"].values())
    result = compute_sharpe_ratio.invoke({"returns": aapl, "risk_free_rate": 2.0})
    assert "sharpe_ratio" in result
    assert abs(result["mean_return"] - 45.70) < TOLERANCE
    assert abs(result["sharpe_ratio"] - 0.95) < RATIO_TOL, f"Got {result['sharpe_ratio']}"

def test_sharpe_nvda():
    """N11: NVDA 2019-2023, rf=2.0% -> sharpe=0.97"""
    nvda = list(GROUND_TRUTH_RETURNS["NVDA"].values())
    result = compute_sharpe_ratio.invoke({"returns": nvda, "risk_free_rate": 2.0})
    assert abs(result["sharpe_ratio"] - 0.97) < RATIO_TOL, f"Got {result['sharpe_ratio']}"

def test_sharpe_requires_2_observations():
    result = compute_sharpe_ratio.invoke({"returns": [5.0], "risk_free_rate": 2.0})
    assert "error" in result


# ---------------------------------------------------------------------------
# compute_portfolio_return (pure math — no network, fast)
# ---------------------------------------------------------------------------

def test_portfolio_return_2022():
    """N17: weighted return for 2022 -> -27.44%"""
    returns_2022 = {t: GROUND_TRUTH_RETURNS[t]["2022"] for t in PORTFOLIO_WEIGHTS}
    result = compute_portfolio_return.invoke({
        "weights": PORTFOLIO_WEIGHTS,
        "annual_returns": returns_2022,
    })
    assert abs(result["portfolio_return"] - (-27.44)) < TOLERANCE, f"Got {result['portfolio_return']}"

def test_portfolio_return_2023():
    """N18: weighted return for 2023 -> +76.63%"""
    returns_2023 = {t: GROUND_TRUTH_RETURNS[t]["2023"] for t in PORTFOLIO_WEIGHTS}
    result = compute_portfolio_return.invoke({
        "weights": PORTFOLIO_WEIGHTS,
        "annual_returns": returns_2023,
    })
    assert abs(result["portfolio_return"] - 76.63) < TOLERANCE, f"Got {result['portfolio_return']}"

def test_portfolio_return_missing_ticker():
    result = compute_portfolio_return.invoke({
        "weights": {"AAPL": 1.0},
        "annual_returns": {"MSFT": 10.0},
    })
    assert "error" in result


# ---------------------------------------------------------------------------
# compute_correlation_matrix (pure math — no network, fast)
# ---------------------------------------------------------------------------

def test_correlation_aapl_msft():
    """N15: AAPL-MSFT correlation 2019-2023 -> 0.84"""
    subset = {t: GROUND_TRUTH_RETURNS[t] for t in ["AAPL", "MSFT"]}
    result = compute_correlation_matrix.invoke({"returns_dict": subset})
    assert "pairs" in result
    corr = result["pairs"]["AAPL-MSFT"]
    assert abs(corr - 0.84) < RATIO_TOL, f"Got {corr}"

def test_correlation_highest_lowest():
    """N16: highest = MSFT-SPY (0.99), lowest = AAPL-NVDA (0.56)"""
    result = compute_correlation_matrix.invoke({"returns_dict": GROUND_TRUTH_RETURNS})
    pairs = result["pairs"]
    highest_pair = max(pairs, key=pairs.get)
    lowest_pair  = min(pairs, key=pairs.get)
    assert highest_pair == "MSFT-SPY",  f"Expected MSFT-SPY, got {highest_pair}"
    assert lowest_pair  == "AAPL-NVDA", f"Expected AAPL-NVDA, got {lowest_pair}"
    assert abs(pairs["MSFT-SPY"]  - 0.99) < RATIO_TOL
    assert abs(pairs["AAPL-NVDA"] - 0.56) < RATIO_TOL


# ---------------------------------------------------------------------------
# compute_portfolio_variance (pure math — no network, fast)
# ---------------------------------------------------------------------------

def test_portfolio_variance():
    """N19: full 5-asset portfolio variance 2019-2023 -> 1596.71 %-squared"""
    result = compute_portfolio_variance.invoke({
        "weights": PORTFOLIO_WEIGHTS,
        "returns_dict": GROUND_TRUTH_RETURNS,
    })
    assert "portfolio_variance" in result
    assert abs(result["portfolio_variance"] - 1596.71) < 5.0, f"Got {result['portfolio_variance']}"
    assert abs(result["portfolio_std_dev"] - 39.96) < TOLERANCE

def test_portfolio_variance_bad_weights():
    result = compute_portfolio_variance.invoke({
        "weights": {"AAPL": 0.5, "MSFT": 0.3},
        "returns_dict": GROUND_TRUTH_RETURNS,
    })
    assert "error" in result


# ---------------------------------------------------------------------------
# get_annual_returns (network — tests real yfinance fetch)
# ---------------------------------------------------------------------------

def test_get_annual_returns_aapl_2022():
    """N01: AAPL 2022 return -> -26.42% (±0.5%)"""
    result = get_annual_returns.invoke({
        "tickers": ["AAPL"],
        "start_year": 2022,
        "end_year": 2022,
    })
    assert "AAPL" in result
    assert "error" not in result["AAPL"]
    ret = result["AAPL"]["2022"]
    assert abs(ret - (-26.42)) < TOLERANCE, f"Got {ret}"

def test_get_annual_returns_nvda_2023():
    """N02: NVDA 2023 return -> +238.97% (±0.5%)"""
    result = get_annual_returns.invoke({
        "tickers": ["NVDA"],
        "start_year": 2023,
        "end_year": 2023,
    })
    ret = result["NVDA"]["2023"]
    assert abs(ret - 238.97) < TOLERANCE, f"Got {ret}"

def test_get_annual_returns_multi_ticker():
    """N05-style: MSFT 2019-2023 all 5 returns within tolerance"""
    result = get_annual_returns.invoke({
        "tickers": ["MSFT"],
        "start_year": 2019,
        "end_year": 2023,
    })
    msft = result["MSFT"]
    for yr, expected in GROUND_TRUTH_RETURNS["MSFT"].items():
        assert abs(msft[yr] - expected) < TOLERANCE, f"MSFT {yr}: got {msft[yr]}, expected {expected}"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
