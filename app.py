
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Indian Financial EWS",
    page_icon="📊",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
REPORTS = ROOT / "reports"

st.title("Indian Corporate Financial Early Warning System")
st.caption(
    "Financial distress screening using historical financial statements, "
    "a transparent rule-based risk score and machine learning."
)

def load_csv(path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

def find_col(df, candidates):
    lookup = {str(c).lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None

scored = load_csv(PROCESSED / "indian_ews_risk_scored.csv")
model_data = load_csv(PROCESSED / "indian_ews_modeling_dataset.csv")
rankings = load_csv(REPORTS / "indian_ews_all_company_rankings.csv")
alerts = load_csv(REPORTS / "indian_ews_top_20pct_alerts.csv")
robustness = load_csv(REPORTS / "indian_ews_robustness_summary.csv")
importance = load_csv(REPORTS / "indian_ews_feature_importance.csv")
company_audit = load_csv(REPORTS / "indian_ews_company_level_audit.csv")
rule_ml = load_csv(REPORTS / "indian_ews_rule_vs_ml_comparison.csv")

if scored.empty:
    st.error(
        "The risk-scored dataset is missing. "
        "Please ensure data/processed/indian_ews_risk_scored.csv exists."
    )
    st.stop()

company_col = find_col(scored, ["Company", "Source_Company"])
score_col = find_col(scored, ["EWS_Risk_Score", "Risk_Score", "EWS_Score"])
category_col = find_col(scored, ["EWS_Risk_Category", "Risk_Category"])
type_col = find_col(scored, ["Company_Type", "Peer_Status", "Company_Status"])
coverage_col = find_col(scored, ["EWS_Data_Coverage_Pct", "Data_Coverage_Pct"])
period_col = find_col(scored, ["Period_End", "Period_Label", "Period"])

if company_col is None or score_col is None:
    st.error("Could not identify the company or EWS score column.")
    st.write("Available columns:", list(scored.columns))
    st.stop()

scored[score_col] = pd.to_numeric(scored[score_col], errors="coerce")

# Normalize company classification for display
label_col = find_col(scored, ["Distress_Label"])

if label_col:
    labels = pd.to_numeric(scored[label_col], errors="coerce")
    scored["Display_Type"] = labels.map({
        1: "Distressed",
        0: "Non-Distressed Peer"
    }).fillna("Unspecified")
elif type_col:
    def classify_company(value):
        value = str(value).strip().lower()
        if "non-distressed" in value or "non distressed" in value or "peer" in value:
            return "Non-Distressed Peer"
        if "distressed" in value or value == "distress":
            return "Distressed"
        return "Unspecified"

    scored["Display_Type"] = scored[type_col].apply(classify_company)
else:
    scored["Display_Type"] = "Unspecified"

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------

st.sidebar.header("Dashboard Navigation")
page = st.sidebar.radio(
    "Select section",
    [
        "Overview",
        "Company Explorer",
        "Risk Rankings",
        "Model Performance",
        "Feature Importance",
        "Methodology & Limitations"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Research dataset: 40 Indian companies, 120 observations.")

# ------------------------------------------------------------
# OVERVIEW
# ------------------------------------------------------------

if page == "Overview":
    st.header("Project Overview")

    companies = scored[company_col].nunique()
    observations = len(scored)
    distressed = scored.loc[
        scored["Display_Type"] == "Distressed", company_col
    ].nunique()

    peers = scored.loc[
        scored["Display_Type"] == "Non-Distressed Peer", company_col
    ].nunique()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Companies", companies)
    c2.metric("Observations", observations)
    c3.metric("Distressed companies", distressed)
    c4.metric("Non-distressed peers", peers)

    st.subheader("Dataset composition")
    composition = pd.DataFrame({
        "Group": ["Distressed", "Non-distressed peers"],
        "Companies": [distressed, peers]
    })
    fig = px.bar(
        composition,
        x="Group",
        y="Companies",
        color="Group",
        title="Company composition"
    )
    st.plotly_chart(fig, width="stretch")

    if category_col:
        st.subheader("Observation-level EWS risk categories")
        category_counts = (
            scored[category_col]
            .fillna("Unclassified")
            .value_counts()
            .rename_axis("Risk Category")
            .reset_index(name="Observations")
        )
        fig = px.bar(
            category_counts,
            x="Risk Category",
            y="Observations",
            color="Risk Category",
            title="Distribution of risk categories"
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("Risk score comparison")
    fig = px.box(
        scored.dropna(subset=[score_col]),
        x="Display_Type",
        y=score_col,
        color="Display_Type",
        points="all",
        title="EWS scores: distressed companies vs peers"
    )
    st.plotly_chart(fig, width="stretch")

    st.info(
        "The EWS risk score is a transparent rule-based screening index. "
        "It is not a calibrated probability of bankruptcy."
    )

# ------------------------------------------------------------
# COMPANY EXPLORER
# ------------------------------------------------------------

elif page == "Company Explorer":
    st.header("Company-level Analysis")

    companies = sorted(scored[company_col].dropna().unique())
    selected = st.selectbox("Select a company", companies)

    company_df = scored[scored[company_col] == selected].copy()

    if type_col:
        company_type = company_df["Display_Type"].iloc[0]
    else:
        company_type = "Unspecified"

    st.subheader(selected)
    st.caption("Classification: " + company_type)

    avg_score = company_df[score_col].mean()
    max_score = company_df[score_col].max()

    a, b, c = st.columns(3)
    a.metric("Average EWS score", f"{avg_score:.2f}" if pd.notna(avg_score) else "NA")
    b.metric("Maximum EWS score", f"{max_score:.2f}" if pd.notna(max_score) else "NA")

    if coverage_col:
        avg_coverage = pd.to_numeric(
            company_df[coverage_col], errors="coerce"
        ).mean()
        c.metric(
            "Average data coverage",
            f"{avg_coverage:.1f}%" if pd.notna(avg_coverage) else "NA"
        )
    else:
        c.metric("Observations", len(company_df))

    if period_col:
        company_df = company_df.sort_values(period_col)
        x_axis = period_col
    else:
        company_df = company_df.reset_index(drop=True)
        x_axis = company_df.index

    st.subheader("Historical risk score")
    fig = px.line(
        company_df,
        x=x_axis,
        y=score_col,
        markers=True,
        title="EWS risk score across observations"
    )
    fig.update_yaxes(range=[0, 100])
    st.plotly_chart(fig, width="stretch")

    if category_col:
        st.subheader("Risk categories")
        st.dataframe(
            company_df[[c for c in [period_col, category_col, score_col] if c]],
            width="stretch",
            hide_index=True
        )

    warning_col = find_col(
        company_df,
        ["EWS_Top_3_Warnings", "Top_3_Warnings", "EWS_Warnings"]
    )
    if warning_col:
        st.subheader("Recorded warning signals")
        for _, row in company_df.iterrows():
            st.write(
                f"**{row.get(period_col, 'Observation')}:** "
                f"{row.get(warning_col, 'Not available')}"
            )

    st.subheader("Financial and risk indicators")
    st.dataframe(company_df, width="stretch", hide_index=True)

# ------------------------------------------------------------
# RISK RANKINGS
# ------------------------------------------------------------

elif page == "Risk Rankings":
    st.header("Company Risk Rankings")

    if not rankings.empty:
        st.caption("Company-level rankings generated during grouped cross-validation.")
        st.dataframe(rankings, width="stretch", hide_index=True)
    else:
        st.warning("Ranking file is unavailable.")

    st.subheader("Top 20% alert list")
    if not alerts.empty:
        st.dataframe(alerts, width="stretch", hide_index=True)
    else:
        st.warning("Top-alert file is unavailable.")

    st.subheader("Rule-based EWS company audit")
    if not company_audit.empty:
        st.dataframe(company_audit, width="stretch", hide_index=True)

# ------------------------------------------------------------
# MODEL PERFORMANCE
# ------------------------------------------------------------

elif page == "Model Performance":
    st.header("Machine Learning Model Performance")

    st.write(
        "The models were evaluated using company-grouped cross-validation. "
        "All observations belonging to a company were kept together "
        "within each validation split."
    )

    if not robustness.empty:
        st.subheader("Repeated robustness testing")
        st.dataframe(robustness, width="stretch", hide_index=True)
    else:
        st.warning("Robustness summary is unavailable.")

    if not rule_ml.empty:
        st.subheader("Rule-based EWS vs machine learning")
        st.dataframe(rule_ml, width="stretch", hide_index=True)

    st.subheader("Model evaluation interpretation")
    st.markdown("""
    - Random Forest was the leading model in the repeated robustness tests.
    - Mean company-level PR-AUC: **0.8507**.
    - Mean recall at 20% alert capacity: **70%**.
    - Mean expected loss: **61**.
    - The same seven distressed companies were detected in all five runs.
    
    These are internal cross-validation results, not independent external validation.
    """)

# ------------------------------------------------------------
# FEATURE IMPORTANCE
# ------------------------------------------------------------

elif page == "Feature Importance":
    st.header("Model Feature Importance")

    if not importance.empty:
        st.dataframe(importance, width="stretch", hide_index=True)

        feature_col = find_col(importance, ["Feature"])
        value_col = find_col(
            importance,
            ["Mean_Importance_Pct", "Importance", "Mean_Importance"]
        )

        if feature_col and value_col:
            importance[value_col] = pd.to_numeric(
                importance[value_col], errors="coerce"
            )
            plot_data = importance.dropna(subset=[value_col]).sort_values(
                value_col, ascending=True
            )
            fig = px.bar(
                plot_data,
                x=value_col,
                y=feature_col,
                orientation="h",
                title="Random Forest feature importance"
            )
            st.plotly_chart(fig, width="stretch")
    else:
        st.warning("Feature importance file is unavailable.")

    st.caption(
        "Feature importance indicates model reliance or association, "
        "not causation. Correlated financial ratios can affect interpretation."
    )

# ------------------------------------------------------------
# METHODOLOGY AND LIMITATIONS
# ------------------------------------------------------------

elif page == "Methodology & Limitations":
    st.header("Methodology")

    st.subheader("Dataset")
    st.write("""
    - 10 distressed Indian listed companies.
    - 30 non-distressed peer companies.
    - Three annual observations per company.
    - 120 company-year observations in total.
    - Distressed label = 1; peer label = 0.
    """)

    st.subheader("Rule-based EWS")
    st.write("""
    The EWS combines eight financial warning indicators and six
    qualitative warning indicators. The score is normalized using
    the weights of available signals, so missing values are not
    automatically treated as zero.
    """)

    st.subheader("Machine learning")
    st.write("""
    Logistic Regression and Random Forest were evaluated using
    StratifiedGroupKFold with company-level grouping. Median
    imputation and model preprocessing were performed within
    validation folds. Random Forest was selected as the leading
    candidate based on repeated robustness results.
    """)

    st.subheader("Important limitations")
    st.warning("""
    1. Only 40 companies and 10 distressed companies are included.
    2. The peer group means companies outside this selected CIRP sample;
       it does not prove that every peer was financially healthy.
    3. Some peer statements are standalone and others consolidated.
       The statement basis of distressed records is not fully specified.
    4. Some qualitative variables have substantial missingness.
    5. Publication-date gaps limit claims about when information
       became available to investors.
    6. The model has not been externally validated on a new company sample.
    7. ML scores are ranking scores, not calibrated default probabilities.
    8. The top-20% alert threshold is a research evaluation setting,
       not a universal operational threshold.
    """)

    st.subheader("Responsible interpretation")
    st.write(
        "This project is a historical research prototype for financial "
        "distress screening. It should not be used as the sole basis "
        "for investment, lending, credit or regulatory decisions."
    )

st.divider()
st.caption("Indian Financial EWS | Academic research prototype")
