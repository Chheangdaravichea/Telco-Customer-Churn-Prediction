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
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="100%" stop-color="#2563EB"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="32" height="32" rx="9" fill="url(#churniqGrad)"/>
  <path d="M11 23V17M18 23V12M25 23V15" stroke="#07101F" stroke-width="2.6" stroke-linecap="round"/>
  <text x="44" y="24" fill="#EDF2F7" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="19" font-weight="800" letter-spacing="-0.03em">ChurnIQ</text>
</svg>
""".strip()

ICON_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36" fill="none">
  <defs>
    <linearGradient id="churniqIconGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="100%" stop-color="#2563EB"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="32" height="32" rx="9" fill="url(#churniqIconGrad)"/>
  <path d="M11 23V17M18 23V12M25 23V15" stroke="#07101F" stroke-width="2.6" stroke-linecap="round"/>
</svg>
""".strip()

st.logo(LOGO_SVG, icon_image=ICON_SVG, size="large")

# Semantic chart palette aligned with .streamlit/config.toml
PANEL_BG = "#0F1A2E"
SURFACE_ALT = "#132138"
BORDER = "#1E3250"
TEXT = "#EDF2F7"
MUTED = "#94A3B8"
CYAN = "#38BDF8"
BLUE = "#60A5FA"
RED = "#FB7185"
GREEN = "#34D399"
AMBER = "#FBBF24"
VIOLET = "#A78BFA"

PLOTLY_CONFIG = {"displayModeBar": False, "scrollZoom": False, "responsive": True}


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
OVERALL_MONTHLY = float(df["MonthlyCharges"].mean())
OVERALL_TENURE = float(df["tenure"].mean())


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
        font=dict(family="Plus Jakarta Sans, sans-serif", color=MUTED, size=12),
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
        color_continuous_scale=[CYAN, VIOLET, RED],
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
        fig.update_xaxes(ticksuffix="%", showgrid=True, gridcolor=BORDER)
        fig.update_yaxes(showgrid=False)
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


def build_sparklines(frame: pd.DataFrame) -> dict[str, list[float]]:
    """Compute 6 tenure-cohort trend points for KPI metric sparklines."""
    if frame.empty:
        return {k: [0.0] for k in ("total", "churned", "rate", "monthly", "tenure")}
    if frame["tenure"].nunique() < 2:
        return {
            "total": [float(len(frame))],
            "churned": [float((frame["Churn"] == "Yes").sum())],
            "rate": [float((frame["Churn"] == "Yes").mean() * 100)],
            "monthly": [float(frame["MonthlyCharges"].mean())],
            "tenure": [float(frame["tenure"].mean())],
        }
    cohorts = (
        frame.assign(_bin=pd.cut(frame["tenure"], bins=min(6, frame["tenure"].nunique())))
        .groupby("_bin", observed=True)
        .agg(
            total=("Churn", "size"),
            churned=("Churn", lambda s: int((s == "Yes").sum())),
            rate=("Churn", lambda s: float((s == "Yes").mean() * 100)),
            monthly=("MonthlyCharges", "mean"),
            tenure=("tenure", "mean"),
        )
    )
    return {
        col: [round(float(v), 2) for v in cohorts[col].tolist()]
        for col in ("total", "churned", "rate", "monthly", "tenure")
    }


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


# ----------------------------- Sidebar Filters -----------------------------
contracts = sorted(df["Contract"].dropna().unique().tolist())
internets = sorted(df["InternetService"].dropna().unique().tolist())
T_MIN, T_MAX = int(df["tenure"].min()), int(df["tenure"].max())
M_MIN = float(math.floor(df["MonthlyCharges"].min()))
M_MAX = float(math.ceil(df["MonthlyCharges"].max()))

FILTER_DEFAULTS = {
    "f_contract": [],
    "f_internet": [],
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
    st.badge("Analytics workspace", icon=":material/monitoring:", color="blue")
    st.space("small")

    st.subheader("Dashboard filters", icon=":material/tune:", anchor=False)
    st.pills("Contract type", contracts, selection_mode="multi", key="f_contract")
    st.pills("Internet service", internets, selection_mode="multi", key="f_internet")
    st.caption("Leave a category unselected to include all values.")

    st.slider("Customer tenure (months)", T_MIN, T_MAX, key="f_tenure")
    st.slider("Monthly charges ($)", M_MIN, M_MAX, step=1.0, key="f_monthly")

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

fdf = df[
    df["Contract"].isin(selected_contracts)
    & df["InternetService"].isin(selected_internet)
    & df["tenure"].between(*st.session_state["f_tenure"])
    & df["MonthlyCharges"].between(*st.session_state["f_monthly"])
].copy()

# ----------------------------- Page Header -----------------------------
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="bottom"):
    with st.container():
        st.caption(":blue[TELCO CUSTOMER INTELLIGENCE]")
        st.title("Customer retention overview", anchor=False)
        st.caption(
            "Understand churn patterns, explore high-risk customer segments, and assess individual churn probability."
        )
    with st.container(width="content"):
        if active_filters > 0:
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

if fdf.empty:
    st.warning(
        "No customers match the selected filters. Adjust or reset the filters in the sidebar to restore the view.",
        title="Empty selection",
        icon=":material/filter_alt_off:",
    )
    st.stop()

# ----------------------------- KPI Row -----------------------------
total_customers = len(fdf)
churned_customers = int((fdf["Churn"] == "Yes").sum())
retained_customers = total_customers - churned_customers
churn_rate = churned_customers / total_customers * 100
rate_diff = churn_rate - OVERALL_RATE
avg_monthly = float(fdf["MonthlyCharges"].mean())
monthly_diff = avg_monthly - OVERALL_MONTHLY
avg_tenure = float(fdf["tenure"].mean())
tenure_diff = avg_tenure - OVERALL_TENURE

sparks = build_sparklines(fdf)
rate_delta = 0 if abs(rate_diff) < 0.05 else round(rate_diff, 1)
monthly_delta = 0 if abs(monthly_diff) < 0.05 else round(monthly_diff, 2)
tenure_delta = 0 if abs(tenure_diff) < 0.05 else round(tenure_diff, 1)

k1, k2, k3, k4, k5 = st.columns(5, gap="small")
k1.metric(
    "Total customers",
    f"{total_customers:,}",
    delta=f"{total_customers / len(df):.0%} of dataset",
    delta_color="off",
    icon=":material/group:",
    chart_data=sparks["total"],
    chart_type="bar",
    border=True,
    height="stretch",
)
k2.metric(
    "Churned customers",
    f"{churned_customers:,}",
    delta=f"{retained_customers:,} retained",
    delta_color="off",
    icon=":material/person_remove:",
    chart_data=sparks["churned"],
    chart_type="bar",
    border=True,
    height="stretch",
)
k3.metric(
    "Churn rate",
    f"{churn_rate:.1f}%",
    delta=rate_delta,
    delta_color="inverse",
    delta_description="pts vs. baseline",
    icon=":material/trending_up:",
    chart_data=sparks["rate"],
    chart_type="line",
    border=True,
    height="stretch",
)
k4.metric(
    "Avg. monthly bill",
    f"${avg_monthly:,.2f}",
    delta=monthly_delta,
    delta_color="off",
    delta_description="USD vs. baseline",
    icon=":material/payments:",
    chart_data=sparks["monthly"],
    chart_type="area",
    border=True,
    height="stretch",
)
k5.metric(
    "Avg. tenure",
    f"{avg_tenure:.1f} mo",
    delta=tenure_delta,
    delta_color="normal",
    delta_description="mo vs. baseline",
    icon=":material/schedule:",
    chart_data=sparks["tenure"],
    chart_type="line",
    border=True,
    height="stretch",
)

# ----------------------------- Segment Signals -----------------------------
st.space("small")
st.caption("SEGMENT SIGNALS · HIGHEST-RISK GROUPS IN CURRENT VIEW")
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

# ----------------------------- Main Tabs -----------------------------
tab_overview, tab_deep, tab_predict, tab_model = st.tabs(
    [
        ":material/dashboard: Overview",
        ":material/insights: Deep analytics",
        ":material/psychology: Churn prediction",
        ":material/model_training: Model information",
    ],
    key="main_tabs",
    on_change="rerun",
)

# ============================================================
# OVERVIEW
# ============================================================
if tab_overview.open:
    with tab_overview:
        c1, c2 = st.columns([0.95, 1.35], gap="medium")

        with c1:
            with st.container(border=True, height="stretch"):
                st.subheader("Customer outcome", anchor=False)
                st.caption("Share of retained vs. churned customers")
                split = fdf["Churn"].value_counts().reindex(["No", "Yes"]).fillna(0)
                donut = go.Figure(
                    go.Pie(
                        labels=["Retained", "Churned"],
                        values=split.values,
                        hole=0.74,
                        sort=False,
                        marker=dict(colors=[CYAN, RED], line=dict(color=PANEL_BG, width=3)),
                        textinfo="none",
                        hovertemplate="<b>%{label}</b><br>%{value:,} customers (%{percent})<extra></extra>",
                    )
                )
                donut.add_annotation(
                    text=(
                        f"<b style='font-size:28px;color:{TEXT}'>{churn_rate:.1f}%</b>"
                        f"<br><span style='font-size:11px;color:{MUTED}'>CHURN RATE</span>"
                    ),
                    showarrow=False,
                )
                show_chart(
                    style_fig(donut, 315, True),
                    alt=f"Donut chart showing {churn_rate:.1f}% churned and {100 - churn_rate:.1f}% retained customers",
                )

        with c2:
            with st.container(border=True, height="stretch"):
                st.subheader("Churn by contract", anchor=False)
                st.caption("Month-to-month contracts show substantially higher churn than annual commitments")
                show_chart(
                    rate_bar(fdf, "Contract", height=315),
                    alt="Bar chart comparing churn rate across customer contract types",
                )

        c3, c4 = st.columns(2, gap="medium")
        with c3:
            with st.container(border=True, height="stretch"):
                st.subheader("Churn by customer tenure", anchor=False)
                st.caption("Churn rate across relationship length cohorts")
                show_chart(
                    rate_bar(fdf, "TenureGroup", sort_by_rate=False, height=305),
                    alt="Bar chart showing churn rate decreasing as customer tenure increases",
                )

        with c4:
            with st.container(border=True, height="stretch"):
                st.subheader("Monthly charges by outcome", anchor=False)
                st.caption("Distribution of monthly bills for retained vs. churned customers")
                hist = px.histogram(
                    fdf.assign(Outcome=fdf["Churn"].map({"No": "Retained", "Yes": "Churned"})),
                    x="MonthlyCharges",
                    color="Outcome",
                    nbins=32,
                    barmode="overlay",
                    opacity=0.72,
                    color_discrete_map={"Retained": CYAN, "Churned": RED},
                    category_orders={"Outcome": ["Retained", "Churned"]},
                )
                hist.update_traces(marker_line_width=0)
                hist = style_fig(hist, 305, True)
                hist.update_xaxes(tickprefix="$")
                show_chart(
                    hist,
                    alt="Overlaid histogram of monthly charges for retained and churned customers",
                )

        st.caption(
            "Interpretation note: these charts summarize associations within the dataset and do not establish causal relationships."
        )

# ============================================================
# DEEP ANALYTICS
# ============================================================
@st.fragment
def render_customer_explorer(frame: pd.DataFrame) -> None:
    with st.container(border=True):
        st.subheader("Customer records", anchor=False)
        st.caption("Search, inspect, and export customers matching the current sidebar filters")

        table = frame.drop(columns=["TenureGroup"]).copy()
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


if tab_deep.open:
    with tab_deep:
        d1, d2 = st.columns(2, gap="medium")
        with d1:
            with st.container(border=True, height="stretch"):
                st.subheader("Internet service", anchor=False)
                st.caption("Churn rate by internet connection type")
                show_chart(
                    rate_bar(fdf, "InternetService", height=310),
                    alt="Bar chart of churn rate by internet service type",
                )
        with d2:
            with st.container(border=True, height="stretch"):
                st.subheader("Payment method", anchor=False)
                st.caption("Dotted vertical line marks the full-dataset churn baseline")
                show_chart(
                    rate_bar(fdf, "PaymentMethod", horizontal=True, height=310),
                    alt="Horizontal bar chart of churn rate by payment method",
                )

        h1, h2 = st.columns([1, 1.25], gap="medium")
        with h1:
            with st.container(border=True, height="stretch"):
                st.subheader("Contract × tenure matrix", anchor=False)
                st.caption("Churn rate (%) across contract and tenure segments")
                pivot = (
                    fdf.groupby(["Contract", "TenureGroup"], observed=True)["Churn"]
                    .apply(lambda values: (values == "Yes").mean() * 100)
                    .unstack()
                )
                pivot = pivot.reindex(
                    [c for c in ["Month-to-month", "One year", "Two year"] if c in pivot.index]
                )
                pivot.columns = pivot.columns.astype(str)
                heat = px.imshow(
                    pivot,
                    aspect="auto",
                    text_auto=".0f",
                    color_continuous_scale=[SURFACE_ALT, VIOLET, RED],
                    zmin=0,
                    zmax=60,
                )
                heat.update_traces(
                    texttemplate="%{z:.0f}%",
                    textfont=dict(color=TEXT, size=12),
                    xgap=5,
                    ygap=5,
                    hovertemplate="<b>%{y} · %{x}</b><br>Churn rate: %{z:.1f}%<extra></extra>",
                )
                heat = style_fig(heat, 305)
                heat.update_xaxes(side="bottom", showgrid=False)
                heat.update_yaxes(showgrid=False)
                show_chart(
                    heat,
                    alt="Heatmap of churn rates across contract types and tenure cohorts",
                )

        with h2:
            with st.container(border=True, height="stretch"):
                st.subheader("Tenure vs. monthly charges", anchor=False)
                st.caption("Sample of up to 1,500 customers colored by churn outcome")
                sample = fdf.sample(min(len(fdf), 1500), random_state=42).assign(
                    Outcome=lambda d: d["Churn"].map({"No": "Retained", "Yes": "Churned"})
                )
                scatter = px.scatter(
                    sample,
                    x="tenure",
                    y="MonthlyCharges",
                    color="Outcome",
                    opacity=0.72,
                    color_discrete_map={"Retained": CYAN, "Churned": RED},
                    category_orders={"Outcome": ["Retained", "Churned"]},
                )
                scatter.update_traces(marker=dict(size=7, line=dict(width=0)))
                scatter = style_fig(scatter, 305, True)
                scatter.update_xaxes(title="Tenure (months)")
                scatter.update_yaxes(title="Monthly charges ($)", tickprefix="$")
                show_chart(
                    scatter,
                    alt="Scatter plot of customer tenure versus monthly charges by churn outcome",
                )

        render_customer_explorer(fdf)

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

    with left:
        with st.container(border=True):
            st.subheader("Customer profile", anchor=False)
            st.caption("Configure a customer scenario or load a preset to estimate churn risk")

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
    try:
        probabilities = model.predict_proba(customer)[0]
        _, positive_index = positive_class_info(model)
        probability = float(probabilities[positive_index])
    except Exception as exc:
        st.error(f"Prediction failed: {exc}", title="Inference error", icon=":material/error:")
        st.info(
            "Verify that the input columns and categories match those used when training `churn_pipeline.joblib`.",
            icon=":material/info:",
        )

    with right:
        with st.container(border=True, height="stretch"):
            st.subheader("Model assessment", anchor=False)
            st.caption("Estimated churn probability for this customer profile")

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
                        number=dict(suffix="%", font=dict(size=42, color=TEXT, family="Plus Jakarta Sans")),
                        gauge=dict(
                            axis=dict(range=[0, 100], tickvals=[0, 35, 60, 100], tickcolor=MUTED),
                            bar=dict(color=risk_color, thickness=0.28),
                            bgcolor=SURFACE_ALT,
                            borderwidth=0,
                            steps=[
                                dict(range=[0, 35], color="rgba(52,211,153,0.14)"),
                                dict(range=[35, 60], color="rgba(251,191,36,0.14)"),
                                dict(range=[60, 100], color="rgba(251,113,133,0.14)"),
                            ],
                        ),
                    )
                )
                show_chart(
                    style_fig(gauge, 235),
                    alt=f"Gauge showing estimated churn probability of {probability:.1%}",
                )

                st.markdown(badge_str)
                alert_fn(recommendation, title=verdict_title, icon=alert_icon)

                # Highlight salient risk and protective attributes in the active profile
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
                    st.markdown("**Key profile signals**")
                    st.markdown(" ".join(signals))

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
                    "Risk thresholds (35% and 60%) are illustrative decision bands, not calibrated SLA rules."
                )
            else:
                st.info("Complete the customer profile to view a model estimate.", icon=":material/info:")


if tab_predict.open:
    with tab_predict:
        render_prediction_workbench()

# ============================================================
# MODEL INFORMATION
# ============================================================
if tab_model.open:
    with tab_model:
        importance_df = extract_feature_importance(model)
        m1, m2 = st.columns([1.0, 1.2], gap="medium")

        with m1:
            with st.container(border=True, height="stretch"):
                st.subheader("Model overview", anchor=False)
                st.caption("Trained Scikit-learn pipeline loaded from disk")
                classifier = model.named_steps.get("classifier") if hasattr(model, "named_steps") else model
                estimator_name = type(classifier).__name__
                n_trees = getattr(classifier, "n_estimators", None)
                estimator_desc = f"`{estimator_name}`" + (f" ({n_trees} trees)" if n_trees else "")

                st.table(
                    {
                        ":material/deployed_code: Model artifact": f"`{MODEL_PATH.name}`",
                        ":material/account_tree: Estimator": estimator_desc,
                        ":material/settings_suggest: Preprocessing": "Median/mode imputation, `StandardScaler`, `OneHotEncoder`",
                        ":material/target: Prediction target": "Binary customer churn (`Yes` / `No`)",
                        ":material/dataset: Training records": f"{len(df):,} customers · 19 input features",
                    },
                    border="horizontal",
                    width="content",
                )

        with m2:
            with st.container(border=True, height="stretch"):
                st.subheader("Top churn drivers", anchor=False)
                st.caption("Aggregated Random Forest feature importance across input attributes")
                if not importance_df.empty:
                    top_imp = importance_df.head(10).sort_values("Importance", ascending=True)
                    imp_fig = px.bar(
                        top_imp,
                        x="Importance",
                        y="Feature",
                        orientation="h",
                        color="Importance",
                        color_continuous_scale=[BLUE, CYAN, VIOLET],
                    )
                    imp_fig.update_traces(
                        marker_cornerradius=6,
                        texttemplate="%{x:.1f}%",
                        textposition="outside",
                        textfont=dict(color=TEXT, size=11),
                        cliponaxis=False,
                        hovertemplate="<b>%{y}</b><br>Relative importance: %{x:.1f}%<extra></extra>",
                    )
                    imp_fig = style_fig(imp_fig, 310)
                    imp_fig.update_xaxes(
                        ticksuffix="%",
                        showgrid=True,
                        gridcolor=BORDER,
                        range=[0, float(top_imp["Importance"].max()) * 1.22],
                    )
                    imp_fig.update_yaxes(showgrid=False)
                    show_chart(
                        imp_fig,
                        alt="Horizontal bar chart of top 10 features driving churn predictions in the Random Forest model",
                    )
                else:
                    st.info("Feature importances are unavailable for this estimator type.")

        m3, m4 = st.columns([1.1, 1], gap="medium")
        with m3:
            with st.container(border=True, height="stretch"):
                st.subheader("Dataset profile", anchor=False)
                st.caption("Quality and target-distribution checks")
                profile = pd.DataFrame({
                    "Metric": [
                        "Customer records",
                        "Original features",
                        "Missing values (all columns)",
                        "Duplicate rows",
                        "Churned customers",
                        "Retained customers",
                    ],
                    "Value": [
                        f"{len(df):,}",
                        f"{len(df.columns) - 1:,}",
                        f"{int(df.isna().sum().sum()):,}",
                        f"{int(df.duplicated().sum()):,}",
                        f"{int((df['Churn'] == 'Yes').sum()):,}",
                        f"{int((df['Churn'] == 'No').sum()):,}",
                    ],
                })
                st.dataframe(
                    profile,
                    hide_index=True,
                    width="stretch",
                    alt="Summary table of dataset record counts, missing values, duplicates, and churn totals",
                )

        with m4:
            with st.container(border=True, height="stretch"):
                st.subheader("Target distribution", anchor=False)
                st.caption("Full-dataset balance between retained and churned accounts")
                target_fig = px.pie(
                    names=["Retained", "Churned"],
                    values=[int((df["Churn"] == "No").sum()), int((df["Churn"] == "Yes").sum())],
                    hole=0.68,
                    color_discrete_sequence=[CYAN, RED],
                )
                target_fig.update_traces(
                    textinfo="percent",
                    textfont=dict(color=TEXT, size=13),
                    marker=dict(line=dict(color=PANEL_BG, width=3)),
                    hovertemplate="<b>%{label}</b><br>%{value:,} customers (%{percent})<extra></extra>",
                )
                show_chart(
                    style_fig(target_fig, 240, True),
                    alt="Donut chart showing full dataset class balance between retained and churned customers",
                )

        st.warning(
            "This dashboard is a portfolio analytics demonstration. Before deploying in production, "
            "validate probability calibration, evaluate precision/recall trade-offs, review segment fairness, "
            "and align retention interventions with business stakeholders.",
            title="Portfolio demonstration disclaimer",
            icon=":material/info:",
        )

st.space("small")
st.caption(
    "ChurnIQ · Telco customer churn analytics · Built with Streamlit, Pandas, Plotly, and Scikit-learn"
)
