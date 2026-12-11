
"""Financial analytics tools for Uganda.

Course: CSC8101 – Object-Oriented Programming with Python
Project: Financial Performance Analytics Dashboard
Author: Pariyo Ponyano Prescort
Institution: Uganda Christian University
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod

# ==========================================================
# 1. ABSTRACTION
# ==========================================================

class FinancialAnalysis(ABC):
    """Abstract base class for financial analysis."""

    @abstractmethod
    def analyze(self):
        """Define the analysis operation for subclasses."""
        pass

# ==========================================================
# 2. ENCAPSULATION
# ==========================================================

class FinancialAnalyzer(FinancialAnalysis):
    """Analyse financial performance and economic indicators.

    Attributes:
        data: DataFrame containing annual financial indicators.
    """

    def __init__(self, data: pd.DataFrame) -> None:
        """Initialize the analyzer with financial data."""
        self.__data = data.copy()

    @property
    def data(self) -> pd.DataFrame:
        """Provide controlled access to a copy of the data."""
        return self.__data.copy()

    def analyze(self):
        """Implement the general financial analysis operation."""
        return self.descriptive_statistics()

    def descriptive_statistics(self) -> pd.DataFrame:
        """Return descriptive statistics for numeric columns."""
        numeric_data = self.__data.select_dtypes(include="number")

        if numeric_data.empty:
            raise ValueError("No numeric columns available for analysis.")

        return numeric_data.describe().T

    def correlations(self) -> pd.DataFrame:
        """Calculate Pearson correlations between numeric indicators."""
        numeric_data = self.__data.select_dtypes(include="number")

        if numeric_data.empty:
            raise ValueError("No numeric columns available for correlation.")

        return numeric_data.corr(method="pearson")

    def regression(
        self,
        target: str,
        features: list[str],
    ) -> dict:
        """Fit an exploratory ordinary least-squares regression."""

        if not features:
            raise ValueError("At least one explanatory feature is required.")

        columns = [target] + features
        missing = set(columns) - set(self.__data.columns)

        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        sample = self.__data[columns].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()

        if not np.isfinite(sample.to_numpy(dtype=float)).all():
            raise ValueError("Data contains non-finite values.")

        if len(sample) <= len(features) + 1:
            raise ValueError("Insufficient complete observations.")

        y = sample[target].to_numpy(dtype=float)
        x = sample[features].to_numpy(dtype=float)

        x = np.column_stack([np.ones(len(x)), x])

        coefficients, _, _, _ = np.linalg.lstsq(
            x, y, rcond=None
        )

        predictions = x @ coefficients
        residual_sum_squares = np.sum((y - predictions) ** 2)
        total_sum_squares = np.sum((y - y.mean()) ** 2)

        r_squared = (
            1 - residual_sum_squares / total_sum_squares
            if total_sum_squares > 0
            else float("nan")
        )

        return {
            "features": ["intercept"] + features,
            "coefficients": coefficients.tolist(),
            "r_squared": float(r_squared),
            "observations": len(sample),
        }

# ==========================================================
# 3. INHERITANCE
# ==========================================================

class BankFinancialAnalyzer(FinancialAnalyzer):
    """Specialized analyzer for commercial bank performance."""

    def bank_average_roa(self, roa_column="ROA"):
        """Calculate average return on assets."""
        if roa_column not in self.data.columns:
            raise ValueError(f"Missing column: {roa_column}")

        return self.data[roa_column].mean()

class EconomicFinancialAnalyzer(FinancialAnalyzer):
    """Specialized analyzer for economic indicators."""

    def economic_average(self, indicator):
        """Calculate the average of an economic indicator."""
        if indicator not in self.data.columns:
            raise ValueError(f"Missing column: {indicator}")

        return self.data[indicator].mean()

# ==========================================================
# 4. POLYMORPHISM
# ==========================================================

class BankAnalysisReport(BankFinancialAnalyzer):
    """Provide bank-specific financial analysis."""

    def analyze(self):
        return {
            "analysis_type": "Bank financial analysis",
            "average_roa": self.bank_average_roa(),
            "statistics": self.descriptive_statistics()
        }

class EconomicAnalysisReport(EconomicFinancialAnalyzer):
    """Provide economic indicator analysis."""

    def analyze(self):
        return {
            "analysis_type": "Economic indicator analysis",
            "statistics": self.descriptive_statistics(),
            "correlations": self.correlations()
        }