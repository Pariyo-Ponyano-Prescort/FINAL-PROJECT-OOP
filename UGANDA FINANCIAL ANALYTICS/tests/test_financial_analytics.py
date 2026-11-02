"""Tests for the FinancialAnalyzer class using Uganda Financial Data.xlsx.

Course: CSC8101 – Object-Oriented Programming with Python
Project: Financial Performance Analytics Dashboard
Author: Pariyo Ponyano Prescort
Institution: Uganda Christian University
Access No: B38640
Registration No: S26M19/019
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.financial_analytics import FinancialAnalyzer


EXCEL_FILENAME = "Uganda Financial Data.xlsx"


def find_excel_file() -> Path:
    """Find the supplied Uganda financial workbook in common project locations."""
    project_root = Path(__file__).resolve().parents[1]

    candidates = [
        project_root / EXCEL_FILENAME,
        project_root / "data" / EXCEL_FILENAME,
        project_root / "datasets" / EXCEL_FILENAME,
    ]

    for path in candidates:
        if path.exists():
            return path

    pytest.fail(
        f"Could not find {EXCEL_FILENAME}. Place it in the project root "
        "or in the data/ or datasets/ folder."
    )


@pytest.fixture
def raw_financial_data() -> pd.DataFrame:
    """Load the actual Excel data and validate its expected structure."""
    data = pd.read_excel(find_excel_file())

    expected_metadata = [
        "Country Name",
        "Country Code",
        "Indicator Name",
        "Indicator Code",
    ]

    for column in expected_metadata:
        assert column in data.columns

    assert len(data) == 5
    assert data["Country Name"].eq("Uganda").all()
    assert data["Indicator Name"].is_unique

    return data


@pytest.fixture
def analyzer(raw_financial_data) -> FinancialAnalyzer:
    """Create an analyzer from the original wide-format Excel data."""
    return FinancialAnalyzer(raw_financial_data)


@pytest.fixture
def annual_data(raw_financial_data) -> pd.DataFrame:
    """Convert indicators in rows into variables in columns by year."""
    data = raw_financial_data.set_index("Indicator Name")

    year_columns = [
        column for column in data.columns
        if str(column).isdigit() and 1960 <= int(column) <= 2025
    ]

    annual = data[year_columns].T
    annual.index = annual.index.astype(int)
    annual.index.name = "Year"

    # Convert the transposed indicator values to numeric data.
    annual = annual.apply(pd.to_numeric, errors="coerce")

    return annual


# --------------------------------------------------
# Excel data validation
# --------------------------------------------------

def test_excel_data_has_expected_indicators(raw_financial_data):
    """Confirm the workbook contains the five expected indicators."""
    expected_indicators = {
        "Domestic credit to private sector (% of GDP)",
        "Inflation, consumer prices (annual %)",
        "Tax revenue (% of GDP)",
        "Bank concentration (%)",
        "Bank return on assets (%, after tax)",
    }

    assert set(raw_financial_data["Indicator Name"]) == expected_indicators


def test_excel_data_contains_years_1960_to_2025(raw_financial_data):
    """Confirm annual columns cover 1960 through 2025."""
    year_columns = [
        int(column)
        for column in raw_financial_data.columns
        if str(column).isdigit()
    ]

    assert min(year_columns) == 1960
    assert max(year_columns) == 2025
    assert len(year_columns) == 66


def test_excel_data_has_missing_values(raw_financial_data):
    """Confirm the workbook's unavailable historical values remain missing."""
    year_columns = [
        column
        for column in raw_financial_data.columns
        if str(column).isdigit()
    ]

    assert raw_financial_data[year_columns].isna().sum().sum() > 0


# --------------------------------------------------
# FinancialAnalyzer initialization
# --------------------------------------------------

def test_initialization(raw_financial_data):
    """Check that the analyzer retains a copy of the input DataFrame."""
    analyzer = FinancialAnalyzer(raw_financial_data)

    pd.testing.assert_frame_equal(analyzer.data, raw_financial_data)
    assert analyzer.data is not raw_financial_data


# --------------------------------------------------
# Descriptive statistics
# --------------------------------------------------

def test_descriptive_statistics(analyzer, raw_financial_data):
    """Check descriptive statistics for the numeric year columns."""
    result = analyzer.descriptive_statistics()

    year_columns = [
        column
        for column in raw_financial_data.columns
        if str(column).isdigit()
    ]

    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(year_columns)

    # The 2011 column has four available observations in this workbook.
    assert result.loc["2011", "count"] == 4

    # The 2015 column has five available observations.
    assert result.loc["2015", "count"] == 5

    # No values are available for 1960 in the source workbook.
    assert result.loc["1960", "count"] == 0


def test_descriptive_statistics_without_numeric_columns():
    """Check that descriptive statistics raise an error for text-only data."""
    data = pd.DataFrame(
        {
            "institution": ["Bank A", "Bank B"],
            "sector": ["Commercial", "Microfinance"],
        }
    )

    analyzer = FinancialAnalyzer(data)

    with pytest.raises(
        ValueError,
        match="No numeric columns available for analysis.",
    ):
        analyzer.descriptive_statistics()


# --------------------------------------------------
# Correlation analysis
# --------------------------------------------------

def test_correlations(analyzer, raw_financial_data):
    """Check correlation output dimensions and numeric year labels."""
    result = analyzer.correlations()

    year_columns = [
        str(column)
        for column in raw_financial_data.columns
        if str(column).isdigit()
    ]

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (66, 66)
    assert list(result.index) == year_columns
    assert list(result.columns) == year_columns


def test_correlations_without_numeric_columns():
    """Check that correlation raises an error for text-only data."""
    data = pd.DataFrame(
        {
            "institution": ["Bank A", "Bank B"],
        }
    )

    analyzer = FinancialAnalyzer(data)

    with pytest.raises(
        ValueError,
        match="No numeric columns available for correlation.",
    ):
        analyzer.correlations()


# --------------------------------------------------
# Regression analysis using the actual indicators
# --------------------------------------------------

def test_regression_using_real_financial_indicators(annual_data):
    """Test regression using bank ROA and private-sector credit data."""
    target = "Bank return on assets (%, after tax)"
    feature = "Domestic credit to private sector (% of GDP)"

    analyzer = FinancialAnalyzer(annual_data)

    result = analyzer.regression(
        target=target,
        features=[feature],
    )

    # Independently calculate expected OLS coefficients from complete rows.
    sample = annual_data[[target, feature]].dropna()

    y = sample[target].to_numpy(dtype=float)
    x = sample[feature].to_numpy(dtype=float)

    design_matrix = np.column_stack([np.ones(len(x)), x])

    expected_coefficients, _, _, _ = np.linalg.lstsq(
        design_matrix,
        y,
        rcond=None,
    )

    expected_predictions = design_matrix @ expected_coefficients

    residual_sum_squares = np.sum(
        (y - expected_predictions) ** 2
    )

    total_sum_squares = np.sum(
        (y - y.mean()) ** 2
    )

    expected_r_squared = (
        1 - residual_sum_squares / total_sum_squares
        if total_sum_squares > 0
        else float("nan")
    )

    assert result["features"] == ["intercept", feature]

    np.testing.assert_allclose(
        result["coefficients"],
        expected_coefficients,
        rtol=1e-7,
        atol=1e-8,
    )

    assert result["r_squared"] == pytest.approx(
        expected_r_squared,
        rel=1e-7,
        abs=1e-8,
    )

    assert result["observations"] == len(sample)
    assert result["observations"] > 3


def test_regression_multiple_real_indicators(annual_data):
    """Test regression with credit and inflation as explanatory features."""
    target = "Bank return on assets (%, after tax)"

    features = [
        "Domestic credit to private sector (% of GDP)",
        "Inflation, consumer prices (annual %)",
    ]

    analyzer = FinancialAnalyzer(annual_data)

    result = analyzer.regression(
        target=target,
        features=features,
    )

    sample = annual_data[[target] + features].dropna()

    assert result["features"] == ["intercept"] + features
    assert len(result["coefficients"]) == 3
    assert result["observations"] == len(sample)
    assert result["observations"] > len(features) + 1
    assert np.isfinite(result["coefficients"]).all()


# --------------------------------------------------
# Regression validation and exception handling
# --------------------------------------------------

def test_regression_without_features(annual_data):
    """Check that an empty feature list raises a ValueError."""
    analyzer = FinancialAnalyzer(annual_data)

    with pytest.raises(
        ValueError,
        match="At least one explanatory feature is required.",
    ):
        analyzer.regression(
            target="Bank return on assets (%, after tax)",
            features=[],
        )


def test_regression_with_missing_column(annual_data):
    """Check that an unknown indicator raises a ValueError."""
    analyzer = FinancialAnalyzer(annual_data)

    with pytest.raises(
        ValueError,
        match="Missing columns:",
    ):
        analyzer.regression(
            target="Bank return on assets (%, after tax)",
            features=["Unknown financial indicator"],
        )


def regression(self, target, features):

    if not features:
        raise ValueError(
            "At least one explanatory feature is required."
        )

    missing_columns = [
        col for col in [target] + features
        if col not in self.data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    sample = self.data[[target] + features].dropna()

    # Check for sufficient observations
    if len(sample) <= len(features) + 1:
        raise ValueError(
            "Insufficient complete observations."
        )

    


def test_regression_excludes_missing_observations():
    """Check that rows with missing values are excluded from regression."""
    data = pd.DataFrame(
        {
            "credit": [100, 200, 300, 400, 500],
            "profit": [200, 400, np.nan, 800, 1000],
        }
    )

    analyzer = FinancialAnalyzer(data)

    result = analyzer.regression(
        target="profit",
        features=["credit"],
    )

    assert result["observations"] == 4
    assert result["coefficients"][1] == pytest.approx(2.0)
    assert result["r_squared"] == pytest.approx(1.0)


def test_regression_rejects_infinite_values():
    """Check that infinite values raise a ValueError."""
    data = pd.DataFrame(
        {
            "credit": [100, 200, 300, 400, np.inf],
            "profit": [200, 400, 600, 800, 1000],
        }
    )

    analyzer = FinancialAnalyzer(data)

    with pytest.raises(
        ValueError,
        match="Data contains non-finite values.",
    ):
        analyzer.regression(
            target="profit",
            features=["credit"],
        )


def test_regression_constant_target_returns_nan_r_squared():
    """Check that a constant target produces a NaN R-squared."""
    data = pd.DataFrame(
        {
            "credit": [100, 200, 300, 400, 500],
            "profit": [500, 500, 500, 500, 500],
        }
    )

    analyzer = FinancialAnalyzer(data)

    result = analyzer.regression(
        target="profit",
        features=["credit"],
    )

    assert result["observations"] == 5
    assert np.isnan(result["r_squared"])
