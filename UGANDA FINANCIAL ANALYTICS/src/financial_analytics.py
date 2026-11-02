
"""Financial analytics tools for Uganda.

Course: CSC8101 – Object-Oriented Programming with Python
Project: Financial Performance Analytics Dashboard
Author: Pariyo Ponyano Prescort
Institution: Uganda Christian University
Access No: B38640
Registration No: S26M19/019
"""

import numpy as np
import pandas as pd


class FinancialAnalyzer:
    """Analyse financial performance and economic indicators.

    Attributes:
        data: DataFrame containing annual financial indicators.
    """

    def __init__(self, data: pd.DataFrame) -> None:
        """Initialize the analyzer with financial data."""
        self.data = data.copy()

    def descriptive_statistics(self) -> pd.DataFrame:
        """Return descriptive statistics for numeric columns."""
        numeric_data = self.data.select_dtypes(include="number")

        if numeric_data.empty:
            raise ValueError("No numeric columns available for analysis.")

        return numeric_data.describe().T

    def correlations(self) -> pd.DataFrame:
        """Calculate Pearson correlations between numeric indicators."""
        numeric_data = self.data.select_dtypes(include="number")

        if numeric_data.empty:
            raise ValueError("No numeric columns available for correlation.")

        return numeric_data.corr(method="pearson")

    def regression(
        self,
        target: str,
        features: list[str],
    ) -> dict:
        """Fit an exploratory ordinary least-squares regression.

        Args:
            target: Name of the dependent variable.
            features: Names of explanatory variables.

        Returns:
            A dictionary containing coefficients, R-squared,
            and the number of complete observations.

        Raises:
            ValueError: If columns are missing or observations
                are insufficient for the requested model.
        """
        if not features:
            raise ValueError("At least one explanatory feature is required.")

        columns = [target] + features
        missing = set(columns) - set(self.data.columns)

        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        sample = self.data[columns].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()

        if not np.isfinite(sample.to_numpy(dtype=float)).all():
            raise ValueError("Data contains non-finite values.")

        if len(sample) <= len(features) + 1:
            raise ValueError("Insufficient complete observations.")

        y = sample[target].to_numpy(dtype=float)
        x = sample[features].to_numpy(dtype=float)

        # Include an intercept in the regression model.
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
