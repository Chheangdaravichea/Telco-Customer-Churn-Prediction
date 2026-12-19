from __future__ import annotations

import math
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# ChurnIQ | Telco Customer Churn Analytics
# Keep these files beside app.py:
#   - churn_pipeline.joblib
#   - WA_Fn-UseC_-Telco-Customer-Churn.csv
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "churn_pipeline.joblib"
DATA_PATH = BASE_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

st.set_page_config(
    page_title="ChurnIQ | Customer intelligence",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Brand SVG marks rendered via native st.logo
LOGO_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" width="168" height="36" viewBox="0 0 168 36" fill="none">
  <defs>
    <linearGradient id="churniqGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#3B82F6"/>
      <stop offset="100%" stop-color="#1D4ED8"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="32" height="32" rx="9" fill="url(#churniqGrad)"/>
  <path d="M11 23V17M18 23V12M25 23V15" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round"/>
  <text x="44" y="24" fill="#17233B" font-family="Inter, sans-serif" font-size="19" font-weight="800" letter-spacing="-0.03em">ChurnIQ</text>
</svg>
""".strip()

ICON_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36" fill="none">
  <defs>
    <linearGradient id="churniqIconGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#3B82F6"/>
      <stop offset="100%" stop-color="#1D4ED8"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="32" height="32" rx="9" fill="url(#churniqIconGrad)"/>
  <path d="M11 23V17M18 23V12M25 23V15" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round"/>
</svg>
""".strip()

st.logo(LOGO_SVG, icon_image=ICON_SVG, size="large")

# Semantic palette aligned with .streamlit/config.toml
PANEL_BG = "#FFFFFF"
SURFACE_ALT = "#F8FAFC"
BORDER = "#E2E8F0"
TEXT = "#172B4D"
MUTED = "#64748B"
BLUE = "#2563EB"
TEAL = "#14B8A6"
AMBER = "#F59E0B"
CORAL = "#EF6A5B"
RED = CORAL
GREEN = TEAL

PLOTLY_CONFIG = {"displayModeBar": False, "scrollZoom": False, "responsive": True}

# Keep the Streamlit theme in config.toml; these small adjustments refine the
# navigation and neutral page surface without replacing native components.
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: #F8FAFC;
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 1480px;
        padding-top: 1.75rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid #E2E8F0;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        box-shadow: 0 1px 3px rgba(23, 43, 77, 0.035);
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
        box-shadow: none;
    }
    @media (max-width: 900px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1.25rem 1rem 2rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Data & Model -----------------------------
@st.cache_resource(show_spinner="Loading churn prediction model...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH.name}")
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner="Loading customer dataset...")
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset file not found: {DATA_PATH.name}")
    data = pd.read_csv(DATA_PATH)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["TenureGroup"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0–12 mo", "13–24 mo", "25–48 mo", "49–72 mo"],
    )
    data["MonthlyChargeQuartile"] = pd.qcut(
        data["MonthlyCharges"],
        q=4,
        labels=["Q1 · lowest", "Q2", "Q3", "Q4 · highest"],
    )
    return data


try:
    model = load_model()
    df = load_data()
except Exception as exc:
    st.error(f"ChurnIQ could not load its required files: {exc}", title="Startup error", icon=":material/error:")
    st.info(
        "Place `app.py`, `churn_pipeline.joblib`, and "
        "`WA_Fn-UseC_-Telco-Customer-Churn.csv` in the same directory.",
        icon=":material/folder_open:",
    )
    st.stop()

OVERALL_RATE = float((df["Churn"] == "Yes").mean() * 100)


# ----------------------------- Helpers -----------------------------
def show_chart(fig: go.Figure, alt: str, height: int | None = None) -> None:
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(
        fig,
        width="stretch",
        theme="streamlit",
        config=PLOTLY_CONFIG,
        alt=alt,
    )


def style_fig(fig: go.Figure, height: int = 320, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=12, t=20, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            color=MUTED,
            size=12,
        ),
        showlegend=legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            title_text="",
            font=dict(color=TEXT, size=12),
        ),
        hoverlabel=dict(bgcolor=SURFACE_ALT, bordercolor=BORDER, font_color=TEXT),
        coloraxis_showscale=False,
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER, zeroline=False, title=None)
    fig.update_yaxes(gridcolor=BORDER, zeroline=False, title=None)
    return fig


def churn_by(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        frame.groupby(column, observed=True)["Churn"]
        .agg(rate=lambda s: (s == "Yes").mean() * 100, customers="size")
        .reset_index()
    )


def rate_bar(
    frame: pd.DataFrame,
    column: str,
    horizontal: bool = False,
    sort_by_rate: bool = True,
    height: int = 320,
) -> go.Figure:
    data = churn_by(frame, column)
    if sort_by_rate:
        data = data.sort_values("rate", ascending=horizontal)
    fig = px.bar(
        data,
        x="rate" if horizontal else column,
        y=column if horizontal else "rate",
        orientation="h" if horizontal else "v",
        color="rate",
        color_continuous_scale=[TEAL, AMBER, CORAL],
        range_color=(0, max(60.0, float(data["rate"].max()))),
        custom_data=["customers"],
    )
    cat = "y" if horizontal else "x"
    val = "x" if horizontal else "y"
    fig.update_traces(
        marker_cornerradius=6,
        texttemplate="%{" + val + ":.1f}%",
        textposition="outside",
        textfont=dict(color=TEXT, size=11),
        cliponaxis=False,
        hovertemplate=(
            "<b>%{" + cat + "}</b><br>"
            "Churn rate: %{" + val + ":.1f}%<br>"
            "Customers: %{customdata[0]:,}<extra></extra>"
        ),
    )
    fig = style_fig(fig, height=height)
    if horizontal:
        fig.add_vline(
            x=OVERALL_RATE,
            line_dash="dot",
            line_color=MUTED,
            opacity=0.75,
            annotation_text=f"Overall {OVERALL_RATE:.1f}%",
            annotation_font_color=MUTED,
            annotation_position="top right",
        )
        fig.update_xaxes(
            ticksuffix="%",
            showgrid=True,
            gridcolor=BORDER,
            range=[0, max(65.0, float(data["rate"].max()) * 1.18)],
        )
        fig.update_yaxes(
            showgrid=False,
            autorange="reversed",
            categoryorder="array",
            categoryarray=data[column].astype(str).tolist(),
        )
    else:
        fig.add_hline(
            y=OVERALL_RATE,
            line_dash="dot",
            line_color=MUTED,
            opacity=0.75,
            annotation_text=f"Overall {OVERALL_RATE:.1f}%",
            annotation_font_color=MUTED,
            annotation_position="top right",
        )
        fig.update_yaxes(ticksuffix="%", range=[0, max(65.0, float(data["rate"].max()) * 1.18)])
    return fig


def top_group(frame: pd.DataFrame, column: str, min_size: int = 30) -> tuple[str, float, int]:
    data = churn_by(frame, column)
    eligible = data[data["customers"] >= min_size]
    if not eligible.empty:
        data = eligible
    row = data.sort_values("rate", ascending=False).iloc[0]
    return str(row[column]), float(row["rate"]), int(row["customers"])


def positive_class_info(estimator) -> tuple[object, int]:
    """Locate the positive churn class label and index in estimator.classes_."""
    classes = getattr(estimator, "classes_", None)
    if classes is not None:
        labels = list(classes)
        for candidate in ("Yes", 1, True, "1"):
            if candidate in labels:
                idx = labels.index(candidate)
                return labels[idx], idx
        if len(labels) == 2:
            return labels[1], 1
    return 1, 1


def safe_percent(value: float) -> str:
    return f"{value:.1f}%" if pd.notna(value) else "N/A"


def extract_feature_importance(estimator) -> pd.DataFrame:
    """Aggregate pipeline classifier feature importances back to raw features."""
    if not hasattr(estimator, "named_steps"):
        return pd.DataFrame()
    preprocessor = estimator.named_steps.get("preprocessor")
    classifier = estimator.named_steps.get("classifier")
    if preprocessor is None or classifier is None or not hasattr(classifier, "feature_importances_"):
        return pd.DataFrame()

    raw_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_
    pretty_labels = {
        "tenure": "Customer tenure",
        "TotalCharges": "Total charges",
        "MonthlyCharges": "Monthly charges",
        "Contract": "Contract type",
        "InternetService": "Internet service",
        "PaymentMethod": "Payment method",
        "OnlineSecurity": "Online security",
        "TechSupport": "Tech support",
        "PaperlessBilling": "Paperless billing",
        "OnlineBackup": "Online backup",
        "DeviceProtection": "Device protection",
        "Partner": "Has partner",
        "Dependents": "Dependents",
        "MultipleLines": "Multiple lines",
        "StreamingTV": "Streaming TV",
        "StreamingMovies": "Streaming movies",
        "gender": "Gender",
        "SeniorCitizen": "Senior citizen",
        "PhoneService": "Phone service",
    }

    grouped: dict[str, float] = {}
    for raw_name, score in zip(raw_names, importances):
        stripped = raw_name.split("__", 1)[-1]
        base_col = next((col for col in pretty_labels if stripped == col or stripped.startswith(f"{col}_")), stripped)
        label = pretty_labels.get(base_col, base_col)
        grouped[label] = grouped.get(label, 0.0) + float(score)

    return (
        pd.DataFrame(
            [{"Feature": k, "Importance": v * 100} for k, v in grouped.items()]
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )


def risk_badge(rate: float) -> str:
    if rate >= 35:
        return f":red-badge[{rate:.1f}% churn]"
    if rate >= 20:
        return f":orange-badge[{rate:.1f}% churn]"
    return f":green-badge[{rate:.1f}% churn]"


def segment_insight(frame: pd.DataFrame, column: str, label: str) -> str:
    name, rate, count = top_group(frame, column)
    difference = rate - OVERALL_RATE
    direction = "above" if difference >= 0 else "below"
    return (
        f"**Observed pattern:** {name} has the highest churn in {label} "
        f"({rate:.1f}%, {count:,} customers), {abs(difference):.1f} percentage "
        f"points {direction} the full-dataset rate. This is an association, not evidence of cause."
    )


def revenue_by(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        frame.assign(
            _at_risk=frame["MonthlyCharges"].where(frame["Churn"] == "Yes", 0.0),
            _retained=frame["MonthlyCharges"].where(frame["Churn"] == "No", 0.0),
        )
        .groupby(column, observed=True)
        .agg(
            customers=("Churn", "size"),
            churn_rate=("Churn", lambda values: (values == "Yes").mean() * 100),
            at_risk=("_at_risk", "sum"),
            retained=("_retained", "sum"),
            avg_monthly=("MonthlyCharges", "mean"),
        )
        .reset_index()
    )


def revenue_bar(frame: pd.DataFrame, column: str, height: int = 310) -> go.Figure:
    data = revenue_by(frame, column).sort_values("at_risk", ascending=True)
    fig = px.bar(
        data,
        x="at_risk",
        y=column,
        orientation="h",
        color="at_risk",
        color_continuous_scale=["#DBEAFE", BLUE],
        custom_data=["customers", "churn_rate", "avg_monthly"],
    )
    fig.update_traces(
        marker_cornerradius=5,
        texttemplate="$%{x:,.0f}",
        textposition="outside",
        textfont=dict(color=TEXT, size=11),
        cliponaxis=False,
        hovertemplate=(
            "<b>%{y}</b><br>Monthly revenue at risk: $%{x:,.2f}<br>"
            "Churn rate: %{customdata[1]:.1f}%<br>"
            "Customers: %{customdata[0]:,}<br>"
            "Average monthly charge: $%{customdata[2]:.2f}<extra></extra>"
        ),
    )
    fig = style_fig(fig, height)
    fig.update_xaxes(
        tickprefix="$",
        showgrid=True,
        gridcolor=BORDER,
        range=[0, max(1.0, float(data["at_risk"].max()) * 1.2)],
    )
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def status_distribution_chart(frame: pd.DataFrame, height: int = 250) -> go.Figure:
    retained = int((frame["Churn"] == "No").sum())
    churned = int((frame["Churn"] == "Yes").sum())
    total = max(1, len(frame))
    fig = go.Figure()
    for label, count, color in (
        ("Retained", retained, BLUE),
        ("Churned", churned, CORAL),
    ):
        fig.add_trace(
            go.Bar(
                name=label,
                x=[count],
                y=["Customers"],
                orientation="h",
                marker_color=color,
                text=f"{count:,} · {count / total:.1%}",
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate=f"<b>{label}</b><br>%{{x:,}} customers · {count / total:.1%}<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack")
    fig = style_fig(fig, height, legend=True)
    fig.update_xaxes(visible=False, showgrid=False)
    fig.update_yaxes(visible=False, showgrid=False)
    return fig


# ----------------------------- Sidebar Filters -----------------------------
contracts = sorted(df["Contract"].dropna().unique().tolist())
internets = sorted(df["InternetService"].dropna().unique().tolist())
genders = sorted(df["gender"].dropna().unique().tolist())
senior_options = ["Yes", "No"]
T_MIN, T_MAX = int(df["tenure"].min()), int(df["tenure"].max())
M_MIN = float(math.floor(df["MonthlyCharges"].min()))
M_MAX = float(math.ceil(df["MonthlyCharges"].max()))

FILTER_DEFAULTS = {
    "f_contract": [],
    "f_internet": [],
    "f_payment": [],
    "f_gender": [],
    "f_senior": [],
    "f_partner": [],
    "f_dependents": [],
    "f_tenure": (T_MIN, T_MAX),
    "f_monthly": (M_MIN, M_MAX),
}
for key, value in FILTER_DEFAULTS.items():
    st.session_state.setdefault(key, value)


def reset_filters() -> None:
    for key, value in FILTER_DEFAULTS.items():
        st.session_state[key] = value


active_filters = sum(
    1 for key, default in FILTER_DEFAULTS.items()
    if tuple(st.session_state[key]) != tuple(default)
)

with st.sidebar:
    st.caption("CUSTOMER INTELLIGENCE")
    st.badge("ChurnIQ", icon=":material/monitoring:", color="blue")
    st.space("small")

    st.subheader("Workspace", icon=":material/dashboard:", anchor=False)
    page_options = [
        "Executive Overview",
        "Customer Segmentation",
        "Churn Drivers & Service Analysis",
        "Revenue & Retention Insights",
        "Churn Prediction",
    ]
    if st.session_state.get("main_navigation") not in page_options:
        st.session_state["main_navigation"] = page_options[0]
    selected_page = st.radio(
        "Dashboard section",
        page_options,
        key="main_navigation",
        label_visibility="collapsed",
    )

    if selected_page != "Churn Prediction":
        st.space("small")
        st.subheader("Customer filters", icon=":material/tune:", anchor=False)
        st.pills("Contract type", contracts, selection_mode="multi", key="f_contract", wrap=True)
        st.pills("Internet service", internets, selection_mode="multi", key="f_internet", wrap=True)
        st.pills("Payment method", sorted(df["PaymentMethod"].unique()), selection_mode="multi", key="f_payment", wrap=True)
        st.slider("Customer tenure (months)", T_MIN, T_MAX, key="f_tenure")
        st.slider("Monthly charges ($)", M_MIN, M_MAX, step=1.0, key="f_monthly")
        with st.expander("Demographic filters"):
            st.pills("Gender", genders, selection_mode="multi", key="f_gender", wrap=True)
            st.pills("Senior citizen", senior_options, selection_mode="multi", key="f_senior", wrap=True)
            st.pills("Has partner", ["Yes", "No"], selection_mode="multi", key="f_partner", wrap=True)
            st.pills("Has dependents", ["Yes", "No"], selection_mode="multi", key="f_dependents", wrap=True)
        st.caption("Leave a category unselected to include all values.")
        st.button(
            "Reset all filters",
            icon=":material/restart_alt:",
            on_click=reset_filters,
            width="stretch",
            disabled=active_filters == 0,
        )

    st.space("small")
    st.markdown("**Dataset summary**")
    st.caption(f"Telco customer records: **{len(df):,}**")
    st.caption(f"Overall churn baseline: **{OVERALL_RATE:.1f}%**")

selected_contracts = st.session_state["f_contract"] or contracts
selected_internet = st.session_state["f_internet"] or internets
selected_payment = st.session_state["f_payment"] or sorted(df["PaymentMethod"].unique())
selected_genders = st.session_state["f_gender"] or genders
selected_senior_values = [
    1 if value == "Yes" else 0
    for value in (st.session_state["f_senior"] or senior_options)
]
selected_partners = st.session_state["f_partner"] or ["Yes", "No"]
selected_dependents = st.session_state["f_dependents"] or ["Yes", "No"]

fdf = df[
    df["Contract"].isin(selected_contracts)
    & df["InternetService"].isin(selected_internet)
    & df["PaymentMethod"].isin(selected_payment)
    & df["gender"].isin(selected_genders)
    & df["SeniorCitizen"].isin(selected_senior_values)
    & df["Partner"].isin(selected_partners)
    & df["Dependents"].isin(selected_dependents)
    & df["tenure"].between(*st.session_state["f_tenure"])
    & df["MonthlyCharges"].between(*st.session_state["f_monthly"])
].copy()

# ----------------------------- Page Header -----------------------------
page_descriptions = {
    "Executive Overview": "A clear view of churn exposure, customer retention, and recurring revenue at risk.",
    "Customer Segmentation": "Understand which customer groups are leaving, using churn rates and segment sizes.",
    "Churn Drivers & Service Analysis": "Compare churn patterns across service, billing, and model-derived drivers.",
    "Revenue & Retention Insights": "Quantify monthly revenue exposure and identify evidence-based retention opportunities.",
    "Churn Prediction": "Assess an individual customer with the existing trained churn prediction pipeline.",
}
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="bottom"):
    with st.container():
        st.caption(":blue[TELCO CUSTOMER INTELLIGENCE]")
        st.title(selected_page, anchor=False)
        st.caption(page_descriptions[selected_page])
    with st.container(width="content"):
        if selected_page == "Churn Prediction":
            st.badge("Individual model assessment", icon=":material/psychology:", color="blue")
        elif active_filters > 0:
            st.badge(
                f"{len(fdf):,} / {len(df):,} customers ({active_filters} filter{'s' if active_filters > 1 else ''})",
                icon=":material/filter_alt:",
                color="orange",
            )
        else:
            st.badge(
                f"All {len(df):,} customers in view",
                icon=":material/group:",
                color="blue",
            )

if fdf.empty and selected_page != "Churn Prediction":
    st.warning(
        "No customers match the selected filters. Adjust or reset the filters in the sidebar to restore the view.",
        title="Empty selection",
        icon=":material/filter_alt_off:",
    )

# ----------------------------- KPI Row -----------------------------
total_customers = len(fdf)
churned_customers = int((fdf["Churn"] == "Yes").sum())
retained_customers = total_customers - churned_customers
churn_rate = churned_customers / total_customers * 100 if total_customers else 0.0
avg_monthly = float(fdf["MonthlyCharges"].mean()) if total_customers else 0.0
monthly_revenue_at_risk = float(
    fdf.loc[fdf["Churn"] == "Yes", "MonthlyCharges"].sum()
)
if selected_page == "Executive Overview" and not fdf.empty:
    # Snapshot metrics are not historical trends, so avoid trend-style sparklines.
    kpi_definitions = [
        ("Total customers", f"{total_customers:,}", "Customers in the selected segment", ":material/group:"),
        ("Churned customers", f"{churned_customers:,}", f"{retained_customers:,} customers retained", ":material/person_remove:"),
        ("Churn rate", f"{churn_rate:.1f}%", "Share of selected customers who churned", ":material/trending_up:"),
        ("Retention rate", f"{100 - churn_rate:.1f}%", "Share of selected customers retained", ":material/verified_user:"),
        ("Avg. monthly charges", f"${avg_monthly:,.2f}", "Average monthly bill per customer", ":material/payments:"),
        ("Monthly revenue at risk", f"${monthly_revenue_at_risk:,.0f}", "Snapshot monthly charges from churned customers", ":material/monetization_on:"),
    ]
    for offset in (0, 3):
        kpi_cols = st.columns(3, gap="small")
        for col, (label, value, description, icon) in zip(
            kpi_cols, kpi_definitions[offset : offset + 3]
        ):
            with col.container(border=True, height="stretch"):
                st.metric(label, value, icon=icon)
                st.caption(description)

    st.space("small")
    st.caption("CUSTOMER INSIGHTS · HIGHEST-CHURN SEGMENTS IN CURRENT VIEW")
    signal_defs = [
        ("Contract", "Highest-risk contract", ":material/assignment:"),
        ("TenureGroup", "Highest-risk tenure", ":material/hourglass_top:"),
        ("PaymentMethod", "Highest-risk payment", ":material/credit_card:"),
        ("InternetService", "Highest-risk internet", ":material/wifi:"),
    ]
    signal_cols = st.columns(4, gap="small", border=True)
    for col, (column_name, label, icon) in zip(signal_cols, signal_defs):
        name, segment_rate, count = top_group(fdf, column_name)
        with col:
            st.caption(f"{icon} {label}")
            st.markdown(f"**{name}**")
            st.markdown(f"{risk_badge(segment_rate)} · :small[{count:,} customers]")

    st.space("small")

# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================
if selected_page == "Executive Overview" and not fdf.empty:
    with st.container():
        c1, c2 = st.columns([0.95, 1.35], gap="medium")

        with c1:
            with st.container(border=True, height="stretch"):
                st.subheader("Customer status", anchor=False)
                st.caption("Retained and churned customers in the selected segment")
                show_chart(
                    status_distribution_chart(fdf),
                    alt=f"Customer status split: {retained_customers:,} retained and {churned_customers:,} churned",
                )

        with c2:
            with st.container(border=True, height="stretch"):
                st.subheader("Churn by contract", anchor=False)
                st.caption("Month-to-month commitment has the highest observed churn rate")
                show_chart(
                    rate_bar(fdf, "Contract", horizontal=True, height=315),
                    alt="Ranked churn rates by customer contract type, compared with the full-dataset baseline",
                )

        c3, c4 = st.columns(2, gap="medium")
        with c3:
            with st.container(border=True, height="stretch"):
                st.subheader("Churn by tenure", anchor=False)
                st.caption("Early-tenure customers account for a disproportionate share of churn")
                show_chart(
                    rate_bar(fdf, "TenureGroup", horizontal=True, height=305),
                    alt="Ranked churn rates by tenure group, compared with the full-dataset baseline",
                )

        with c4:
            with st.container(border=True, height="stretch"):
                st.subheader("Monthly revenue at risk by contract", anchor=False)
                st.caption("Snapshot monthly charges associated with churned accounts")
                show_chart(
                    revenue_bar(fdf, "Contract", height=305),
                    alt="Monthly recurring charges from churned customers by contract type",
                )

        st.caption(
            "Interpretation note: these charts summarize associations within the dataset and do not establish causal relationships."
        )

# ============================================================
# CUSTOMER ANALYTICS
# ============================================================
@st.fragment
def render_customer_explorer(frame: pd.DataFrame) -> None:
    with st.container(border=True):
        st.subheader("Customer records", anchor=False)
        st.caption("Search, inspect, and export customers matching the current sidebar filters")

        table = frame.drop(columns=["TenureGroup", "MonthlyChargeQuartile"]).copy()
        with st.container(horizontal=True, vertical_alignment="center"):
            search = st.text_input(
                "Search customer ID",
                type="search",
                live="300ms",
                placeholder="Filter by customer ID (e.g. 7590-VHVEG)...",
                label_visibility="collapsed",
                key="customer_search",
            )
            if search:
                table = table[
                    table["customerID"].astype(str).str.contains(search, case=False, na=False)
                ]
            st.badge(f"{len(table):,} matching rows", icon=":material/table_rows:", color="blue")
            st.download_button(
                "Export CSV",
                icon=":material/download:",
                data=table.to_csv(index=False).encode("utf-8"),
                file_name="churniq_customer_export.csv",
                mime="text/csv",
                type="primary",
                width="content",
            )

        st.dataframe(
            table.head(200),
            width="stretch",
            hide_index=True,
            height=360,
            alt="Filtered customer records table showing demographics, services, billing, and churn status",
            column_config={
                "customerID": st.column_config.TextColumn("Customer ID", pinned=True),
                "tenure": st.column_config.NumberColumn("Tenure", format="%d mo"),
                "MonthlyCharges": st.column_config.NumberColumn("Monthly charges", format="$%.2f"),
                "TotalCharges": st.column_config.NumberColumn("Total charges", format="$%.2f"),
            },
        )
        st.caption("Preview displays up to 200 rows. CSV export includes all matching records.")


if selected_page == "Customer Segmentation" and not fdf.empty:
    st.subheader("Who is leaving?", anchor=False)
    st.caption(
        "Compare segment churn rates, not just customer volumes. The dotted line marks "
        f"the full-dataset baseline of {OVERALL_RATE:.1f}%."
    )
    segment_kpis = st.columns(3, gap="small")
    segment_kpis[0].metric("Customers in view", f"{len(fdf):,}")
    segment_kpis[1].metric("Churned customers", f"{churned_customers:,}")
    segment_kpis[2].metric("Churn rate", f"{churn_rate:.1f}%")

    segment_frame = fdf.assign(
        SeniorCitizen=fdf["SeniorCitizen"].map({0: "No", 1: "Yes"})
    )
    segment_definitions = [
        ("Contract", "Contract type"),
        ("TenureGroup", "Customer tenure"),
        ("gender", "Gender"),
        ("SeniorCitizen", "Senior citizen status"),
        ("Partner", "Partner status"),
        ("Dependents", "Dependents"),
        ("InternetService", "Internet service"),
        ("PaymentMethod", "Payment method"),
    ]
    for offset in range(0, len(segment_definitions), 2):
        first, second = segment_definitions[offset : offset + 2]
        columns = st.columns(2, gap="medium")
        for col, (field, label) in zip(columns, (first, second)):
            with col:
                with st.container(border=True, height="stretch"):
                    st.subheader(f"Churn rate by {label.lower()}", anchor=False)
                    show_chart(
                        rate_bar(segment_frame, field, horizontal=True, height=300),
                        alt=f"Ranked churn rate by {label.lower()}, with customer counts and full-dataset baseline",
                    )
                    st.caption(segment_insight(segment_frame, field, label.lower()))

    with st.container(border=True):
        st.subheader("Contract and tenure overlap", anchor=False)
        st.caption("Where short tenure and contract type combine to concentrate churn")
        pivot = (
            fdf.groupby(["Contract", "TenureGroup"], observed=True)["Churn"]
            .apply(lambda values: (values == "Yes").mean() * 100)
            .unstack()
        )
        heat = px.imshow(
            pivot,
            aspect="auto",
            text_auto=".1f",
            color_continuous_scale=["#D8F3EF", TEAL, AMBER, CORAL],
            zmin=0,
            zmax=60,
        )
        heat.update_traces(
            texttemplate="%{z:.1f}%",
            textfont=dict(color=TEXT, size=12),
            xgap=5,
            ygap=5,
            hovertemplate="<b>%{y} · %{x}</b><br>Churn rate: %{z:.1f}%<extra></extra>",
        )
        heat = style_fig(heat, 300)
        heat.update_xaxes(showgrid=False)
        heat.update_yaxes(showgrid=False)
        show_chart(
            heat,
            alt="Heatmap of observed churn rates for each contract and tenure combination",
        )

    render_customer_explorer(fdf)

# ============================================================
# CHURN DRIVERS & SERVICE ANALYSIS
# ============================================================
if selected_page == "Churn Drivers & Service Analysis" and not fdf.empty:
    st.subheader("Which services and billing patterns coincide with churn?", anchor=False)
    st.caption(
        "Segment comparisons are descriptive. Customer counts, churn rates, and the full-dataset "
        "baseline are shown together to keep small groups in context."
    )
    driver_frame = fdf.assign(
        SeniorCitizen=fdf["SeniorCitizen"].map({0: "No", 1: "Yes"})
    )
    driver_definitions = [
        ("InternetService", "Internet service"),
        ("OnlineSecurity", "Online security"),
        ("TechSupport", "Technical support"),
        ("OnlineBackup", "Online backup"),
        ("DeviceProtection", "Device protection"),
        ("PaymentMethod", "Payment method"),
        ("Contract", "Contract length"),
        ("MonthlyChargeQuartile", "Monthly charge quartile"),
    ]
    for offset in range(0, len(driver_definitions), 2):
        first, second = driver_definitions[offset : offset + 2]
        columns = st.columns(2, gap="medium")
        for col, (field, label) in zip(columns, (first, second)):
            with col:
                with st.container(border=True, height="stretch"):
                    st.subheader(f"Churn by {label.lower()}", anchor=False)
                    show_chart(
                        rate_bar(driver_frame, field, horizontal=True, height=295),
                        alt=f"Ranked churn rate by {label.lower()}, with segment size and full-dataset baseline",
                    )
                    st.caption(segment_insight(driver_frame, field, label.lower()))

    driver_left, driver_right = st.columns(2, gap="medium")
    with driver_left:
        with st.container(border=True, height="stretch"):
            st.subheader("Contract × internet service", anchor=False)
            st.caption("Churn rate for each service and commitment combination")
            service_matrix = (
                fdf.groupby(["Contract", "InternetService"], observed=True)["Churn"]
                .apply(lambda values: (values == "Yes").mean() * 100)
                .unstack()
            )
            heat = px.imshow(
                service_matrix,
                aspect="auto",
                text_auto=".1f",
                color_continuous_scale=["#D8F3EF", TEAL, AMBER, CORAL],
                zmin=0,
                zmax=60,
            )
            heat.update_traces(
                texttemplate="%{z:.1f}%",
                textfont=dict(color=TEXT, size=12),
                xgap=5,
                ygap=5,
                hovertemplate="<b>%{y} · %{x}</b><br>Churn rate: %{z:.1f}%<extra></extra>",
            )
            heat = style_fig(heat, 300)
            heat.update_xaxes(showgrid=False)
            heat.update_yaxes(showgrid=False)
            show_chart(
                heat,
                alt="Heatmap comparing churn rates across contract and internet-service combinations",
            )

    with driver_right:
        with st.container(border=True, height="stretch"):
            st.subheader("Monthly charges by churn outcome", anchor=False)
            st.caption("Median, spread, and outliers for retained and churned customers")
            charges = px.box(
                fdf.assign(Outcome=fdf["Churn"].map({"No": "Retained", "Yes": "Churned"})),
                x="Outcome",
                y="MonthlyCharges",
                color="Outcome",
                category_orders={"Outcome": ["Retained", "Churned"]},
                color_discrete_map={"Retained": BLUE, "Churned": CORAL},
                points="outliers",
            )
            charges.update_traces(
                marker=dict(size=3, opacity=0.45),
                hovertemplate="<b>%{x}</b><br>Monthly charge: $%{y:.2f}<extra></extra>",
            )
            charges = style_fig(charges, 300, True)
            charges.update_yaxes(title="Monthly charges ($)", tickprefix="$")
            charges.update_xaxes(showgrid=False)
            show_chart(
                charges,
                alt="Monthly charge distributions for retained and churned customers",
            )
            average_charge = fdf.groupby("Churn")["MonthlyCharges"].mean()
            if {"No", "Yes"}.issubset(average_charge.index):
                charge_gap = float(average_charge["Yes"] - average_charge["No"])
                st.caption(
                    f"Churned customers average ${average_charge['Yes']:.2f}/month, "
                    f"${abs(charge_gap):.2f} {'more' if charge_gap >= 0 else 'less'} than retained customers."
                )

    with st.expander("Model transparency & dataset quality"):
        model_info, feature_info = st.columns([0.9, 1.1], gap="medium")
        classifier = model.named_steps.get("classifier") if hasattr(model, "named_steps") else model
        estimator_name = type(classifier).__name__
        tree_count = getattr(classifier, "n_estimators", None)
        estimator_desc = f"{estimator_name}" + (f" · {tree_count} trees" if tree_count else "")
        model_input_columns = [
            column
            for column in df.columns
            if column not in {"customerID", "Churn", "TenureGroup", "MonthlyChargeQuartile"}
        ]
        with model_info:
            st.markdown("**Deployed prediction pipeline**")
            st.caption(
                f"{estimator_desc} · Median/mode imputation · StandardScaler · "
                f"OneHotEncoder · {len(model_input_columns)} model input features"
            )
            profile = pd.DataFrame(
                {
                    "Dataset check": [
                        "Customer records",
                        "Source columns",
                        "Missing values after numeric conversion",
                        "Duplicate rows",
                        "Churned customers",
                        "Retained customers",
                    ],
                    "Value": [
                        f"{len(df):,}",
                        "21",
                        f"{int(df.isna().sum().sum()):,}",
                        f"{int(df.duplicated().sum()):,}",
                        f"{int((df['Churn'] == 'Yes').sum()):,}",
                        f"{int((df['Churn'] == 'No').sum()):,}",
                    ],
                }
            )
            st.dataframe(
                profile,
                hide_index=True,
                width="stretch",
                alt="Dataset quality and target-distribution summary",
            )
        with feature_info:
            st.markdown("**Aggregated Random Forest feature importance**")
            st.caption("Importance is descriptive model structure, not causal evidence.")
            importance = extract_feature_importance(model)
            if not importance.empty:
                top_importance = importance.head(10).sort_values("Importance", ascending=True)
                importance_fig = px.bar(
                    top_importance,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    color="Importance",
                    color_continuous_scale=["#DBEAFE", BLUE],
                )
                importance_fig.update_traces(
                    marker_cornerradius=4,
                    texttemplate="%{x:.1f}%",
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="<b>%{y}</b><br>Relative importance: %{x:.1f}%<extra></extra>",
                )
                importance_fig = style_fig(importance_fig, 310)
                importance_fig.update_xaxes(
                    ticksuffix="%",
                    showgrid=True,
                    gridcolor=BORDER,
                    range=[0, float(top_importance["Importance"].max()) * 1.22],
                )
                importance_fig.update_yaxes(showgrid=False)
                show_chart(
                    importance_fig,
                    alt="Top ten aggregated Random Forest feature importances",
                )
            else:
                st.info("Feature importances are unavailable for this estimator type.")

# ============================================================
# REVENUE & RETENTION INSIGHTS
# ============================================================
if selected_page == "Revenue & Retention Insights" and not fdf.empty:
    total_monthly_revenue = float(fdf["MonthlyCharges"].sum())
    revenue_at_risk_share = (
        monthly_revenue_at_risk / total_monthly_revenue * 100
        if total_monthly_revenue
        else 0.0
    )
    st.subheader("What revenue is exposed in this customer snapshot?", anchor=False)
    st.caption(
        "Monthly charges are the recurring-revenue proxy in the source data. "
        "Revenue at risk is a snapshot of current charges from customers marked as churned, not a forecast."
    )
    financial_metrics = [
        ("Monthly recurring revenue", f"${total_monthly_revenue:,.0f}", "Sum of customer monthly charges"),
        ("Monthly revenue at risk", f"${monthly_revenue_at_risk:,.0f}", "Monthly charges from churned customers"),
        ("Share of recurring revenue at risk", f"{revenue_at_risk_share:.1f}%", "At-risk monthly charges ÷ all monthly charges"),
        ("Average monthly charges", f"${avg_monthly:,.2f}", "Mean monthly charge per customer"),
    ]
    for offset in (0, 2):
        metric_cols = st.columns(2, gap="small")
        for col, (label, value, description) in zip(
            metric_cols, financial_metrics[offset : offset + 2]
        ):
            with col.container(border=True, height="stretch"):
                st.metric(label, value)
                st.caption(description)

    contract_revenue, quartile_revenue = st.columns(2, gap="medium")
    with contract_revenue:
        with st.container(border=True, height="stretch"):
            st.subheader("Revenue at risk by contract", anchor=False)
            st.caption("Churned customers' monthly charges; hover for churn rate and segment size")
            show_chart(
                revenue_bar(fdf, "Contract", height=310),
                alt="Monthly recurring revenue at risk by contract type",
            )
    with quartile_revenue:
        with st.container(border=True, height="stretch"):
            st.subheader("Revenue at risk by monthly charge", anchor=False)
            st.caption("Charge quartiles use the full dataset, so segment boundaries stay consistent")
            show_chart(
                revenue_bar(fdf, "MonthlyChargeQuartile", height=310),
                alt="Monthly recurring revenue at risk across full-dataset monthly-charge quartiles",
            )

    revenue_segments = []
    for field, label in (
        ("Contract", "Contract"),
        ("InternetService", "Internet service"),
        ("PaymentMethod", "Payment method"),
        ("MonthlyChargeQuartile", "Monthly charge"),
    ):
        segment_data = revenue_by(fdf, field)
        for _, row in segment_data.iterrows():
            revenue_segments.append(
                {
                    "Segment dimension": label,
                    "Customer group": str(row[field]),
                    "Customers": int(row["customers"]),
                    "Churn rate": float(row["churn_rate"]),
                    "Monthly revenue at risk": float(row["at_risk"]),
                    "Average monthly charge": float(row["avg_monthly"]),
                }
            )
    segment_table = pd.DataFrame(revenue_segments).sort_values(
        "Monthly revenue at risk", ascending=False
    )
    with st.container(border=True):
        st.subheader("High-value segments and revenue exposure", anchor=False)
        st.caption(
            "Ranked within each dimension by churned monthly charges. Rows across dimensions overlap and are not additive."
        )
        st.dataframe(
            segment_table.head(12),
            hide_index=True,
            width="stretch",
            alt="Customer segments ranked by monthly revenue at risk with churn rate and average bill",
            column_config={
                "Churn rate": st.column_config.NumberColumn("Churn rate", format="%.1f%%"),
                "Monthly revenue at risk": st.column_config.NumberColumn(
                    "Monthly revenue at risk", format="$%.2f"
                ),
                "Average monthly charge": st.column_config.NumberColumn(
                    "Average monthly charge", format="$%.2f"
                ),
            },
        )

    contract_name, contract_rate, contract_count = top_group(fdf, "Contract")
    tenure_name, tenure_rate, tenure_count = top_group(fdf, "TenureGroup")
    payment_name, payment_rate, payment_count = top_group(fdf, "PaymentMethod")
    q4 = fdf[fdf["MonthlyChargeQuartile"] == "Q4 · highest"]
    q4_revenue_at_risk = float(
        q4.loc[q4["Churn"] == "Yes", "MonthlyCharges"].sum()
    )
    st.subheader("Evidence-led retention opportunities", anchor=False)
    opportunity_cols = st.columns(2, gap="medium")
    with opportunity_cols[0]:
        st.markdown(
            f"**Test contract-conversion outreach.** {contract_name} customers show "
            f"{contract_rate:.1f}% churn ({contract_count:,} customers) in this view. "
            "Evaluate longer-term plans with a controlled offer; the association does not establish that contract changes prevent churn."
        )
        st.markdown(
            f"**Prioritize early-tenure onboarding.** The highest-risk tenure group is "
            f"{tenure_name} at {tenure_rate:.1f}% ({tenure_count:,} customers)."
        )
    with opportunity_cols[1]:
        st.markdown(
            f"**Review payment friction.** {payment_name} customers show "
            f"{payment_rate:.1f}% churn ({payment_count:,} customers); assess payment experience before proposing an intervention."
        )
        st.markdown(
            f"**Protect higher-bill accounts.** The highest monthly-charge quartile has "
            f"${q4_revenue_at_risk:,.0f} in monthly charges among churned customers in this view."
        )

# ============================================================
# CHURN PREDICTION
# ============================================================
DEFAULTS = {
    "p_contract": "Month-to-month",
    "p_tenure": 12,
    "p_paperless": "Yes",
    "p_monthly": 70.0,
    "p_manual_total": False,
    "p_total": 840.0,
    "p_payment": "Electronic check",
    "p_gender": "Female",
    "p_senior": 0,
    "p_partner": "No",
    "p_dependents": "No",
    "p_phone": "Yes",
    "p_multiple": "No",
    "p_internet": "Fiber optic",
    "p_security": "No",
    "p_backup": "No",
    "p_protection": "No",
    "p_support": "No",
    "p_tv": "No",
    "p_movies": "No",
}
PRESETS = {
    "risky": {
        **DEFAULTS,
        "p_tenure": 3,
        "p_monthly": 85.0,
        "p_internet": "Fiber optic",
        "p_payment": "Electronic check",
        "p_contract": "Month-to-month",
    },
    "loyal": {
        **DEFAULTS,
        "p_contract": "Two year",
        "p_tenure": 60,
        "p_monthly": 65.0,
        "p_paperless": "No",
        "p_payment": "Credit card (automatic)",
        "p_partner": "Yes",
        "p_dependents": "Yes",
        "p_internet": "DSL",
        "p_security": "Yes",
        "p_backup": "Yes",
        "p_protection": "Yes",
        "p_support": "Yes",
    },
    "reset": DEFAULTS,
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def apply_preset(name: str) -> None:
    for key, value in PRESETS[name].items():
        st.session_state[key] = value


@st.fragment
def render_prediction_workbench() -> None:
    left, right = st.columns([1.45, 1], gap="medium")
    prediction_requested = False

    with left:
        with st.container(border=True):
            st.subheader("Customer profile", anchor=False)
            st.caption(
                "Enter a customer profile or use a preset. Sidebar analytics filters do not affect predictions."
            )

            st.markdown("**Sample scenarios**")
            with st.container(horizontal=True):
                st.button(
                    "Higher-risk profile",
                    icon=":material/warning:",
                    on_click=apply_preset,
                    args=("risky",),
                    width="stretch",
                )
                st.button(
                    "Lower-risk profile",
                    icon=":material/verified_user:",
                    on_click=apply_preset,
                    args=("loyal",),
                    width="stretch",
                )
                st.button(
                    "Reset",
                    icon=":material/restart_alt:",
                    on_click=apply_preset,
                    args=("reset",),
                    width="stretch",
                )

            st.space("small")
            st.markdown("**Account details**")
            a1, a2 = st.columns([1.5, 1])
            contract = a1.segmented_control(
                "Contract",
                ["Month-to-month", "One year", "Two year"],
                key="p_contract",
                required=True,
                width="stretch",
            )
            paperless = a2.segmented_control(
                "Paperless billing",
                ["Yes", "No"],
                key="p_paperless",
                required=True,
                width="stretch",
            )

            m1, m2, m3, m4 = st.columns([1, 1, 1, 1.1], vertical_alignment="bottom")
            tenure = m1.number_input("Tenure (months)", 0, 72, key="p_tenure")
            monthly = m2.number_input("Monthly charges ($)", min_value=0.0, step=5.0, key="p_monthly")
            manual_total = m3.toggle("Manual total", key="p_manual_total")
            if manual_total:
                total = m4.number_input("Total charges ($)", min_value=0.0, step=50.0, key="p_total")
            else:
                total = float(monthly) * int(tenure)
                m4.metric("Estimated total", f"${total:,.2f}", border=True)

            payment = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                key="p_payment",
            )

            st.space("small")
            st.markdown("**Customer details**")
            p1, p2, p3, p4 = st.columns(4)
            gender = p1.segmented_control("Gender", ["Female", "Male"], key="p_gender", required=True, width="stretch")
            senior = p2.segmented_control(
                "Senior citizen",
                [0, 1],
                format_func=lambda v: "Yes" if v == 1 else "No",
                key="p_senior",
                required=True,
                width="stretch",
            )
            partner = p3.segmented_control("Has partner", ["Yes", "No"], key="p_partner", required=True, width="stretch")
            dependents = p4.segmented_control("Dependents", ["Yes", "No"], key="p_dependents", required=True, width="stretch")

            st.space("small")
            st.markdown("**Subscribed services**")
            s1, s2 = st.columns([1, 1.4])
            phone = s1.segmented_control("Phone service", ["Yes", "No"], key="p_phone", required=True, width="stretch")
            internet = s2.segmented_control("Internet service", ["DSL", "Fiber optic", "No"], key="p_internet", required=True, width="stretch")

            if phone == "No":
                st.session_state["p_multiple"] = "No phone service"
                multi_options = ["No phone service"]
            else:
                if st.session_state["p_multiple"] == "No phone service":
                    st.session_state["p_multiple"] = "No"
                multi_options = ["No", "Yes"]

            internet_keys = ["p_security", "p_backup", "p_protection", "p_support", "p_tv", "p_movies"]
            if internet == "No":
                for k in internet_keys:
                    st.session_state[k] = "No internet service"
                internet_options = ["No internet service"]
            else:
                for k in internet_keys:
                    if st.session_state[k] == "No internet service":
                        st.session_state[k] = "No"
                internet_options = ["Yes", "No"]

            with st.expander("Service details", expanded=False):
                multiple = st.selectbox(
                    "Multiple lines",
                    multi_options,
                    key="p_multiple",
                    disabled=phone == "No",
                )
                disabled = internet == "No"
                u1, u2, u3 = st.columns(3)
                security = u1.selectbox("Online security", internet_options, key="p_security", disabled=disabled)
                backup = u2.selectbox("Online backup", internet_options, key="p_backup", disabled=disabled)
                protection = u3.selectbox("Device protection", internet_options, key="p_protection", disabled=disabled)
                v1, v2, v3 = st.columns(3)
                support = v1.selectbox("Tech support", internet_options, key="p_support", disabled=disabled)
                streaming_tv = v2.selectbox("Streaming TV", internet_options, key="p_tv", disabled=disabled)
                streaming_movies = v3.selectbox("Streaming movies", internet_options, key="p_movies", disabled=disabled)
            prediction_requested = st.button(
                "Predict churn risk",
                icon=":material/psychology:",
                type="primary",
                width="stretch",
            )

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }])

    probability = None
    prediction_error = None
    if prediction_requested:
        try:
            probabilities = model.predict_proba(customer)[0]
            _, positive_index = positive_class_info(model)
            probability = float(probabilities[positive_index])
        except Exception as exc:
            prediction_error = str(exc)

    with right:
        with st.container(border=True, height="stretch"):
            st.subheader("Prediction result", anchor=False)
            st.caption("Probability produced by the trained customer churn model")

            if probability is not None:
                if probability >= 0.60:
                    risk_level, risk_color = "High risk", RED
                    verdict_title = "Elevated churn risk detected"
                    recommendation = (
                        "Prioritize this customer for outreach. Review service satisfaction "
                        "and evaluate a contract upgrade or targeted retention incentive."
                    )
                    badge_str = f":red-badge[{risk_level} · {probability:.1%}]"
                    alert_fn = st.error
                    alert_icon = ":material/warning:"
                elif probability >= 0.35:
                    risk_level, risk_color = "Moderate risk", AMBER
                    verdict_title = "Moderate churn signals"
                    recommendation = (
                        "Schedule a proactive check-in and monitor usage or billing friction "
                        "before offering discounts."
                    )
                    badge_str = f":orange-badge[{risk_level} · {probability:.1%}]"
                    alert_fn = st.warning
                    alert_icon = ":material/schedule:"
                else:
                    risk_level, risk_color = "Low risk", GREEN
                    verdict_title = "Likely to remain retained"
                    recommendation = (
                        "No immediate retention intervention is indicated. Maintain standard "
                        "customer engagement."
                    )
                    badge_str = f":green-badge[{risk_level} · {probability:.1%}]"
                    alert_fn = st.success
                    alert_icon = ":material/check_circle:"

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        number=dict(
                            suffix="%",
                            font=dict(
                                size=42,
                                color=TEXT,
                                family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
                            ),
                        ),
                        gauge=dict(
                            axis=dict(range=[0, 100], tickvals=[0, 35, 60, 100], tickcolor=MUTED),
                            bar=dict(color=risk_color, thickness=0.28),
                            bgcolor=SURFACE_ALT,
                            borderwidth=0,
                            steps=[
                                dict(range=[0, 35], color="rgba(20,184,166,0.14)"),
                                dict(range=[35, 60], color="rgba(245,158,11,0.14)"),
                                dict(range=[60, 100], color="rgba(239,106,91,0.14)"),
                            ],
                        ),
                    )
                )
                show_chart(
                    style_fig(gauge, 235),
                    alt=f"Gauge showing estimated churn probability of {probability:.1%}",
                )

                st.markdown(badge_str)
                st.markdown("**Suggested retention action**")
                alert_fn(recommendation, title=verdict_title, icon=alert_icon)

                st.markdown("**Observed profile context**")
                signals: list[str] = []
                if contract == "Month-to-month":
                    signals.append(":red-badge[Month-to-month contract]")
                elif contract == "Two year":
                    signals.append(":green-badge[Two-year commitment]")
                if tenure <= 12:
                    signals.append(f":red-badge[Early tenure ({tenure} mo)]")
                elif tenure >= 48:
                    signals.append(f":green-badge[Long tenure ({tenure} mo)]")
                if internet == "Fiber optic":
                    signals.append(":orange-badge[Fiber optic tier]")
                if payment == "Electronic check":
                    signals.append(":orange-badge[Electronic check]")
                if internet != "No" and security == "No" and support == "No":
                    signals.append(":red-badge[No security or tech support]")
                elif security == "Yes" or support == "Yes":
                    signals.append(":green-badge[Protection add-ons active]")

                if signals:
                    st.markdown(" ".join(signals))
                else:
                    st.caption("No highlighted profile attributes for this scenario.")

                st.space("small")
                similar = df[(df["Contract"] == contract) & (df["InternetService"] == internet)]
                similar_rate = float((similar["Churn"] == "Yes").mean() * 100) if len(similar) else float("nan")
                difference = probability * 100 - OVERALL_RATE

                q1, q2 = st.columns(2, gap="small")
                q1.metric(
                    "Dataset churn rate",
                    f"{OVERALL_RATE:.1f}%",
                    delta=round(difference, 1),
                    delta_color="inverse",
                    delta_description="pts model delta",
                    border=True,
                    height="stretch",
                )
                q2.metric(
                    "Similar segment rate",
                    safe_percent(similar_rate),
                    delta=f"{len(similar):,} peers",
                    delta_color="off",
                    border=True,
                    height="stretch",
                )
                st.caption(
                    "Profile context describes observed dataset associations, not model feature attribution. "
                    "Risk thresholds (35% and 60%) are illustrative decision bands, not calibrated SLA rules."
                )
            elif prediction_error is not None:
                st.error(
                    f"Prediction failed: {prediction_error}",
                    title="Inference error",
                    icon=":material/error:",
                )
                st.info(
                    "Verify that the input columns and categories match those used when training `churn_pipeline.joblib`.",
                    icon=":material/info:",
                )
            else:
                st.info(
                    "The profile is ready. Select **Predict churn risk** to run the model.",
                    icon=":material/info:",
                )


if selected_page == "Churn Prediction":
    render_prediction_workbench()

st.space("small")
st.caption(
    "ChurnIQ · Telco customer churn analytics · Built with Streamlit, Pandas, Plotly, and Scikit-learn"
)
