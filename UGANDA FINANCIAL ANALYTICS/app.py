"""
UGANDA FINANCIAL PERFORMANCE ANALYTICS DASHBOARD

Student: Pariyo Ponyano Prescort
Course: CSC8101 – Object-Oriented Programming with Python
Institution: Uganda Christian University
Registration Number: S26M19/019
Access Number: B38640

Study period: 2015–2021
Data source: World Bank Financial and Economic Indicators
"""

from pathlib import Path
from io import BytesIO
import sys

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Uganda Financial Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.financial_analytics import FinancialAnalyzer
except ImportError as exc:
    st.error(
        "Could not import FinancialAnalyzer. "
        "Check that src/financial_analytics.py exists "
        "and contains the FinancialAnalyzer class."
    )
    st.exception(exc)
    st.stop()

# --------------------------------------------------
# 2. CONSTANTS
# --------------------------------------------------

DATA_FILENAME = "Uganda Financial Data.xlsx"
STUDY_YEARS = list(range(2015, 2022))

INDICATOR_MAP = {
    "FS.AST.PRVT.GD.ZS": "Credit",
    "FP.CPI.TOTL.ZG": "Inflation",
    "GC.TAX.TOTL.GD.ZS": "Tax",
    "GFDD.OI.01": "Concentration",
    "GFDD.EI.05": "ROA",
}

INDICATOR_COLUMNS = [
    "ROA",
    "Credit",
    "Inflation",
    "Tax",
    "Concentration",
]

INDICATOR_LABELS = {
    "ROA": "Bank Return on Assets (%)",
    "Credit": "Domestic Credit to Private Sector (% of GDP)",
    "Inflation": "Inflation (Annual %)",
    "Tax": "Tax Revenue (% of GDP)",
    "Concentration": "Bank Concentration (%)",
}

COLORS = {
    "ROA": "#16A34A",
    "Credit": "#2563EB",
    "Inflation": "#DC2626",
    "Tax": "#9333EA",
    "Concentration": "#EA580C",
}

# --------------------------------------------------
# 3. PAGE STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
    .main-title {
        font-size: 32px;
        font-weight: 800;
        color: #174A7E;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 15px;
        color: #64748b;
        margin-bottom: 25px;
    }

    .student-info {
        background-color: rgba(37, 99, 235, 0.08);
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# 4. DATA LOCATION
# --------------------------------------------------

def find_excel_file():
    """Find the original financial workbook."""

    candidates = [
        PROJECT_ROOT / DATA_FILENAME,
        PROJECT_ROOT / "data" / DATA_FILENAME,
        PROJECT_ROOT / "datasets" / DATA_FILENAME,
    ]

    for path in candidates:
        if path.exists():
            return path

    return None


# --------------------------------------------------
# 5. LOAD AND CLEAN EXCEL DATA
# --------------------------------------------------

@st.cache_data(show_spinner="Loading Uganda financial data...")
def load_financial_data(file_bytes):
    """Load, validate, and reshape the Uganda financial workbook."""

    excel = pd.ExcelFile(
        BytesIO(file_bytes),
        engine="openpyxl",
    )

    raw = pd.read_excel(
        BytesIO(file_bytes),
        sheet_name=excel.sheet_names[0],
        engine="openpyxl",
    )

    raw.columns = [str(column).strip() for column in raw.columns]
    raw = raw.dropna(how="all").dropna(axis=1, how="all")

    # Standardise metadata column names.
    rename_map = {
        column: column.strip().title()
        for column in raw.columns
        if column.strip().lower()
        in {
            "country name",
            "country code",
            "indicator name",
            "indicator code",
        }
    }
    raw = raw.rename(columns=rename_map)

    required_metadata = [
        "Country Name",
        "Country Code",
        "Indicator Name",
        "Indicator Code",
    ]

    missing = [
        column for column in required_metadata
        if column not in raw.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required Excel columns: {missing}"
        )

    # Identify year columns.
    year_columns = {}

    for column in raw.columns:
        try:
            year = int(str(column).strip())
            if 1960 <= year <= 2100:
                year_columns[year] = column
        except (ValueError, TypeError):
            continue

    missing_years = sorted(set(STUDY_YEARS) - set(year_columns))

    if missing_years:
        raise ValueError(
            f"Missing study year columns: {missing_years}"
        )

    # Standardise metadata.
    for column in required_metadata:
        raw[column] = raw[column].astype("string").str.strip()

    raw["Indicator Code"] = raw["Indicator Code"].str.upper()

    # Select Uganda.
    uganda = raw[
        raw["Country Name"].str.casefold().eq("uganda")
    ].copy()

    selected = uganda[
        uganda["Indicator Code"].isin(INDICATOR_MAP)
    ].copy()

    if selected.empty:
        raise ValueError(
            "No matching Uganda financial indicators "
            "were found in the workbook."
        )

    selected["Variable"] = selected["Indicator Code"].map(INDICATOR_MAP)

    # Check duplicate indicator records.
    if selected["Indicator Code"].duplicated().any():
        raise ValueError(
            "Duplicate Uganda indicator records detected."
        )

    # Convert wide-format data into annual records.
    records = []

    for _, row in selected.iterrows():
        for year in STUDY_YEARS:
            source_column = year_columns[year]

            value = pd.to_numeric(
                pd.Series([row[source_column]]),
                errors="coerce",
            ).iloc[0]

            records.append(
                {
                    "Year": year,
                    "Variable": row["Variable"],
                    "Value": value,
                }
            )

    long_data = pd.DataFrame(records)

    # Pivot into annual observations.
    cleaned = (
        long_data.pivot(
            index="Year",
            columns="Variable",
            values="Value",
        )
        .reset_index()
    )

    cleaned.columns.name = None

    # Ensure all five indicators are represented.
    for column in INDICATOR_COLUMNS:
        if column not in cleaned.columns:
            cleaned[column] = np.nan

    cleaned = cleaned[["Year"] + INDICATOR_COLUMNS]
    cleaned["Year"] = cleaned["Year"].astype(int)

    # Convert indicators to numeric values and remove infinities.
    for column in INDICATOR_COLUMNS:
        cleaned[column] = pd.to_numeric(
            cleaned[column],
            errors="coerce",
        )

        cleaned.loc[
            ~np.isfinite(cleaned[column]),
            column,
        ] = np.nan

    cleaned = cleaned.sort_values("Year").reset_index(drop=True)

    return cleaned


# --------------------------------------------------
# 6. HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">'
    "UGANDA FINANCIAL PERFORMANCE ANALYTICS"
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    "An Interactive Financial and Economic Performance Dashboard"
    "</div>",
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.markdown("### Researcher Information")

    col1, col2, col3 = st.columns(3)

    col1.markdown(
        "**Student**  \nPariyo Ponyano Prescort"
    )
    col2.markdown(
        "**Course**  \nCSC8101 – Object-Oriented Programming with Python"
    )
    col3.markdown(
        "**Institution**  \nUganda Christian University"
    )

    col1, col2 = st.columns(2)
    col1.markdown("**Registration Number:** S26M19/019")
    col2.markdown("**Access Number:** B38640")

st.divider()

# --------------------------------------------------
# 7. SIDEBAR
# --------------------------------------------------

st.sidebar.title("📊 Dashboard Controls")

st.sidebar.markdown(
    "Explore Uganda's financial performance "
    "using World Bank indicators."
)

st.sidebar.subheader("Study period")

selected_years = st.sidebar.slider(
    "Select year range",
    min_value=2015,
    max_value=2021,
    value=(2015, 2021),
    step=1,
)

st.sidebar.subheader("Financial indicators")

selected_indicators = st.sidebar.multiselect(
    "Choose indicators to display",
    options=INDICATOR_COLUMNS,
    default=INDICATOR_COLUMNS,
    format_func=lambda x: INDICATOR_LABELS[x],
)

st.sidebar.divider()
st.sidebar.caption(
    "Data source: World Bank Financial and Economic Indicators"
)
st.sidebar.caption(
    "Project: Financial Performance Analytics Dashboard"
)

# --------------------------------------------------
# 8. UPLOAD OR FIND WORKBOOK
# --------------------------------------------------

st.sidebar.subheader("Data source")

uploaded_file = st.sidebar.file_uploader(
    "Upload Uganda Financial Data.xlsx",
    type=["xlsx"],
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
else:
    excel_path = find_excel_file()

    if excel_path is None:
        st.error(
            "Uganda Financial Data.xlsx was not found. "
            "Place it in the data folder or upload it "
            "using the sidebar."
        )
        st.stop()

    file_bytes = excel_path.read_bytes()

# --------------------------------------------------
# 9. PROCESS DATA
# --------------------------------------------------

try:
    cleaned = load_financial_data(file_bytes)
except Exception as error:
    st.error("Unable to process the financial workbook.")
    st.exception(error)
    st.stop()

# Apply year filter.
filtered = cleaned[
    cleaned["Year"].between(selected_years[0], selected_years[1])
].copy()

if filtered.empty:
    st.warning("No observations available for this period.")
    st.stop()

# --------------------------------------------------
# 10. RESEARCH AIM
# --------------------------------------------------

with st.expander("Research aim and methodology", expanded=False):
    st.markdown(
        """
        **Aim**

        To examine the relationships between domestic credit,
        inflation, taxation, banking-sector concentration and
        bank return on assets in Uganda.

        **Study period:** 2015–2021.

        **Data source:** World Bank financial and economic indicators.

        **Methods**

        - Descriptive statistics.
        - Time-series analysis.
        - Pearson correlation.
        - Multiple linear regression.
        - Missing-value assessment.

        The analysis identifies statistical relationships.
        It does not establish causal effects.
        """
    )

# --------------------------------------------------
# 11. KEY PERFORMANCE INDICATORS
# --------------------------------------------------

st.subheader("Financial Performance Overview")

metric_columns = st.columns(4)

roa_values = filtered["ROA"].dropna()
credit_values = filtered["Credit"].dropna()
inflation_values = filtered["Inflation"].dropna()
tax_values = filtered["Tax"].dropna()

metrics = [
    (
        "Average Bank ROA",
        roa_values.mean() if not roa_values.empty else np.nan,
        "%",
    ),
    (
        "Average Domestic Credit",
        credit_values.mean() if not credit_values.empty else np.nan,
        "%",
    ),
    (
        "Average Inflation",
        inflation_values.mean() if not inflation_values.empty else np.nan,
        "%",
    ),
    (
        "Average Tax Revenue",
        tax_values.mean() if not tax_values.empty else np.nan,
        "%",
    ),
]

for column, (label, value, suffix) in zip(metric_columns, metrics):
    if pd.notna(value):
        column.metric(label, f"{value:.2f}{suffix}")
    else:
        column.metric(label, "N/A")

st.caption(
    f"Selected period: {selected_years[0]}–{selected_years[1]} "
    f"| Annual observations: {len(filtered)}"
)

# --------------------------------------------------
# 12. DATASET EXPLORER
# --------------------------------------------------

st.divider()
st.subheader("1. Financial Dataset Explorer")

st.markdown(
    "The following table presents the cleaned annual "
    "financial indicators for Uganda."
)

display_data = filtered.rename(columns=INDICATOR_LABELS)

st.dataframe(
    display_data,
    use_container_width=True,
    hide_index=True,
)

st.download_button(
    label="⬇ Download Cleaned Financial Data",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="Uganda_Financial_Data_2015_2021.csv",
    mime="text/csv",
)

# --------------------------------------------------
# 13. MISSING VALUE ANALYSIS
# --------------------------------------------------

st.divider()
st.subheader("2. Missing Value Analysis")

missing_summary = pd.DataFrame(
    {
        "Indicator": INDICATOR_COLUMNS,
        "Missing Values": [
            filtered[column].isna().sum()
            for column in INDICATOR_COLUMNS
        ],
        "Available Values": [
            filtered[column].notna().sum()
            for column in INDICATOR_COLUMNS
        ],
    }
)

missing_summary["Missing Percentage"] = (
    missing_summary["Missing Values"] / len(filtered) * 100
).round(2)

col1, col2 = st.columns(2)

with col1:
    st.dataframe(
        missing_summary,
        use_container_width=True,
        hide_index=True,
    )

with col2:
    fig_missing = px.bar(
        missing_summary,
        x="Indicator",
        y="Missing Percentage",
        color="Indicator",
        title="Missing Financial Observations (%)",
        text="Missing Percentage",
    )

    fig_missing.update_layout(
        showlegend=False,
        xaxis_title="Financial Indicator",
        yaxis_title="Missing Values (%)",
    )

    st.plotly_chart(
        fig_missing,
        use_container_width=True,
    )

# --------------------------------------------------
# 14. DESCRIPTIVE STATISTICS
# --------------------------------------------------

st.divider()
st.subheader("3. Descriptive Statistical Analysis")

available_descriptive = [
    column for column in INDICATOR_COLUMNS
    if column in selected_indicators
]

if available_descriptive:
    descriptive = filtered[available_descriptive].describe().T

    descriptive["Median"] = filtered[available_descriptive].median()
    descriptive["Variance"] = filtered[available_descriptive].var()
    descriptive["Skewness"] = filtered[available_descriptive].skew()
    descriptive["Kurtosis"] = filtered[available_descriptive].kurtosis()

    descriptive.index.name = "Indicator"

    st.dataframe(
        descriptive.round(4),
        use_container_width=True,
    )
else:
    st.info("Select at least one indicator in the sidebar.")

# --------------------------------------------------
# 15. FINANCIAL TIME-SERIES ANALYSIS
# --------------------------------------------------

st.divider()
st.subheader("4. Financial Indicator Trends")

if selected_indicators:
    trend_data = filtered[
        ["Year"] + selected_indicators
    ].melt(
        id_vars="Year",
        var_name="Indicator",
        value_name="Value",
    )

    trend_data = trend_data.dropna()

    if not trend_data.empty:
        fig_trends = px.line(
            trend_data,
            x="Year",
            y="Value",
            color="Indicator",
            markers=True,
            title="Uganda Financial Indicators: Annual Trends",
            color_discrete_map=COLORS,
            hover_data={"Value": ":.3f"},
        )

        fig_trends.update_layout(
            xaxis_title="Year",
            yaxis_title="Indicator Value",
            hovermode="x unified",
            legend_title="Financial Indicator",
        )

        st.plotly_chart(
            fig_trends,
            use_container_width=True,
        )
    else:
        st.warning(
            "No available values for the selected indicators."
        )
else:
    st.info("Select indicators to display their trends.")

# --------------------------------------------------
# 16. BANK PROFITABILITY ANALYSIS
# --------------------------------------------------

st.divider()
st.subheader("5. Banking Sector Profitability")

roa_data = filtered[["Year", "ROA"]].dropna()

if not roa_data.empty:
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average ROA",
        f"{roa_data['ROA'].mean():.3f}%",
    )
    col2.metric(
        "Highest ROA",
        f"{roa_data['ROA'].max():.3f}%",
    )
    col3.metric(
        "Lowest ROA",
        f"{roa_data['ROA'].min():.3f}%",
    )

    fig_roa = go.Figure()

    fig_roa.add_trace(
        go.Scatter(
            x=roa_data["Year"],
            y=roa_data["ROA"],
            mode="lines+markers",
            name="Bank ROA",
            line=dict(color="#16A34A", width=3),
            marker=dict(size=9),
        )
    )

    fig_roa.add_hline(
        y=roa_data["ROA"].mean(),
        line_dash="dash",
        line_color="red",
        annotation_text="Average ROA",
    )

    fig_roa.update_layout(
        title="Uganda Banking Sector Return on Assets",
        xaxis_title="Year",
        yaxis_title="Return on Assets (%)",
    )

    st.plotly_chart(
        fig_roa,
        use_container_width=True,
    )
else:
    st.warning("No ROA observations are available.")

# --------------------------------------------------
# 17. CORRELATION ANALYSIS
# --------------------------------------------------

st.divider()
st.subheader("6. Pearson Correlation Analysis")

correlation_variables = [
    column for column in selected_indicators
    if column in INDICATOR_COLUMNS
]

if len(correlation_variables) >= 2:
    correlation_matrix = filtered[
        correlation_variables
    ].corr(
        method="pearson",
        min_periods=3,
    )

    col1, col2 = st.columns([1.5, 1])

    with col1:
        fig_corr = px.imshow(
            correlation_matrix,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title="Financial Indicators Correlation Matrix",
        )

        st.plotly_chart(
            fig_corr,
            use_container_width=True,
        )

    with col2:
        st.markdown("**Correlation interpretation**")
        st.markdown(
            """
            - +1: Perfect positive correlation.
            - 0: No linear correlation.
            - -1: Perfect negative correlation.
            """
        )

        st.dataframe(
            correlation_matrix.round(3),
            use_container_width=True,
        )
else:
    st.info(
        "Select at least two financial indicators "
        "to calculate correlations."
    )

# --------------------------------------------------
# 18. SCATTER PLOT ANALYSIS
# --------------------------------------------------

st.divider()
st.subheader("7. Relationships Between Financial Indicators")

col1, col2 = st.columns(2)

with col1:
    x_variable = st.selectbox(
        "Select explanatory indicator",
        options=[
            "Credit",
            "Inflation",
            "Tax",
            "Concentration",
        ],
        format_func=lambda x: INDICATOR_LABELS[x],
    )

with col2:
    y_variable = st.selectbox(
        "Select outcome indicator",
        options=INDICATOR_COLUMNS,
        index=0,
        format_func=lambda x: INDICATOR_LABELS[x],
    )

scatter_data = filtered[
    [x_variable, y_variable, "Year"]
].dropna()

if len(scatter_data) >= 3:
    fig_scatter = px.scatter(
        scatter_data,
        x=x_variable,
        y=y_variable,
        hover_data=["Year"],
        trendline="ols",
        title=(
            f"{INDICATOR_LABELS[y_variable]} "
            f"versus {INDICATOR_LABELS[x_variable]}"
        ),
    )

    st.plotly_chart(
        fig_scatter,
        use_container_width=True,
    )

    r, p_value = stats.pearsonr(
        scatter_data[x_variable],
        scatter_data[y_variable],
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Pearson Correlation", f"{r:.4f}")
    col2.metric("P-value", f"{p_value:.4f}")
    col3.metric("Paired Observations", len(scatter_data))

    if r > 0:
        interpretation = "Positive linear association"
    elif r < 0:
        interpretation = "Negative linear association"
    else:
        interpretation = "No linear association"

    st.info(
        f"Interpretation: {interpretation}. "
        "This is an association and does not establish causation."
    )
else:
    st.warning(
        "At least three paired observations are required "
        "for Pearson correlation."
    )

# --------------------------------------------------
# 19. MULTIPLE LINEAR REGRESSION
# --------------------------------------------------

st.divider()
st.subheader("8. Multiple Linear Regression Analysis")

st.markdown(
    """
    The regression model examines the statistical association
    between bank Return on Assets (ROA) and selected
    explanatory financial indicators.

    **Dependent variable:** Bank Return on Assets (ROA).
    """
)

regression_features = st.multiselect(
    "Choose explanatory variables",
    options=[
        "Credit",
        "Inflation",
        "Tax",
        "Concentration",
    ],
    default=["Credit"],
    format_func=lambda x: INDICATOR_LABELS[x],
    key="regression_features",
)

if regression_features:
    regression_sample = filtered[
        ["ROA"] + regression_features
    ].dropna()

    required_observations = len(regression_features) + 2

    st.write(
        f"Complete observations: {len(regression_sample)}"
    )
    st.write(
        f"Minimum required observations: "
        f"{required_observations}"
    )

    if (
        len(regression_sample) >= required_observations
        and all(
            regression_sample[column].nunique() > 1
            for column in regression_features
        )
    ):
        try:
            financial_analyzer = FinancialAnalyzer(
                filtered[
                    ["Year"] + INDICATOR_COLUMNS
                ].set_index("Year")
            )

            regression_results = financial_analyzer.regression(
                target="ROA",
                features=regression_features,
            )

            coefficients = pd.DataFrame(
                {
                    "Variable": regression_results["features"],
                    "Coefficient": regression_results["coefficients"],
                }
            )

            col1, col2, col3 = st.columns(3)
            r_squared = regression_results["r_squared"]

            col1.metric(
                "R-squared",
                f"{r_squared:.4f}"
                if np.isfinite(r_squared)
                else "N/A",
            )
            col2.metric(
                "Observations",
                regression_results["observations"],
            )
            col3.metric(
                "Explanatory Variables",
                len(regression_features),
            )

            st.markdown("**Regression coefficients**")
            st.dataframe(
                coefficients.round(5),
                use_container_width=True,
                hide_index=True,
            )

            fig_coef = px.bar(
                coefficients[
                    coefficients["Variable"] != "intercept"
                ],
                x="Variable",
                y="Coefficient",
                color="Coefficient",
                color_continuous_scale="RdBu",
                title="Estimated Regression Coefficients",
            )

            st.plotly_chart(
                fig_coef,
                use_container_width=True,
            )

            st.markdown("**Interpretation**")

            for _, row in coefficients.iterrows():
                if row["Variable"] == "intercept":
                    continue

                if row["Coefficient"] > 0:
                    direction = "positive"
                elif row["Coefficient"] < 0:
                    direction = "negative"
                else:
                    direction = "zero"

                st.write(
                    f"- {row['Variable']}: {direction} "
                    f"estimated association with ROA "
                    f"(coefficient = {row['Coefficient']:.5f})."
                )

            if np.isfinite(r_squared):
                st.info(
                    f"The model R-squared is {r_squared:.4f}. "
                    f"It accounts for approximately "
                    f"{r_squared * 100:.2f}% of the sample "
                    "variation in ROA."
                )

            st.download_button(
                "⬇ Download Regression Coefficients",
                data=coefficients.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="Uganda_Regression_Results.csv",
                mime="text/csv",
            )

            st.caption(
                "The regression is exploratory. A small annual "
                "sample and missing observations limit inference. "
                "The estimates do not establish causation."
            )

        except (ValueError, np.linalg.LinAlgError) as error:
            st.warning(
                f"Regression could not be completed: {error}"
            )
    else:
        st.warning(
            "Insufficient complete observations or a constant "
            "explanatory variable. Reduce the number of selected "
            "features or choose a different study period."
        )
else:
    st.info(
        "Select at least one explanatory variable "
        "to perform regression analysis."
    )

# --------------------------------------------------
# 20. RESEARCH FINDINGS
# --------------------------------------------------

st.divider()
st.subheader("9. Research Findings and Limitations")

with st.expander("View automatically generated findings"):
    if not roa_values.empty:
        st.markdown(
            f"""
            **Bank profitability**

            The average bank Return on Assets over the selected
            period was {roa_values.mean():.3f}%.

            The highest observed ROA was
            {roa_values.max():.3f}%, while the lowest was
            {roa_values.min():.3f}%.
            """
        )
    else:
        st.write(
            "ROA findings cannot be generated because data is missing."
        )

    if (
        "Credit" in filtered.columns
        and len(filtered[["Credit", "ROA"]].dropna()) >= 3
    ):
        pair = filtered[["Credit", "ROA"]].dropna()

        credit_r, credit_p = stats.pearsonr(
            pair["Credit"],
            pair["ROA"],
        )

        st.markdown(
            f"""
            **Domestic credit and profitability**

            The Pearson correlation between domestic credit
            and bank ROA was {credit_r:.4f}.

            The corresponding p-value was {credit_p:.4f}.
            """
        )

    st.markdown(
        """
        **Research limitations**

        - Missing observations may affect statistical comparisons.
        - National-level indicators do not capture individual bank differences.
        - Banking concentration is not a complete measure of competition.
        - Correlation does not establish causation.
        - Seven annual observations provide a very small sample
          for multivariable regression.
        - Regression coefficients should therefore be interpreted
          as exploratory estimates rather than causal effects.
        """
    )

# --------------------------------------------------
# 21. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748b; padding:15px;">
        <b>UGANDA FINANCIAL PERFORMANCE ANALYTICS</b>
        <br><br>
        Developed by Pariyo Ponyano Prescort
        <br>
        CSC8101 – Object-Oriented Programming with Python
        <br>
        Uganda Christian University
        <br><br>
        Data source: World Bank Financial and Economic Indicators
        <br>
        Study period: 2015–2021
    </div>
    """,
    unsafe_allow_html=True,
)
