# app.py
# Streamlit dashboard for the e-commerce funnel analysis
# Run with: streamlit run app.py
#
# Requirements:
#   streamlit
#   pandas
#   numpy
#   plotly
#   (matplotlib/seaborn not required)

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="E-commerce Funnel Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

FUNNEL_STAGE = ["browse", "add to cart", "checkout", "purchase"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ------------------------------------------------------------------
# Data loading + cleaning (cached)
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_clean(file_obj_or_path):
    df = pd.read_csv(file_obj_or_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    report = {
        "nulls_before": df.isna().sum(),
        "dups_before": int(df.duplicated().sum()),
        "rows_before": len(df),
    }

    df = df.dropna().drop_duplicates()
    report["rows_after"] = len(df)
    report["nulls_after"] = df.isna().sum()
    report["dups_after"] = int(df.duplicated().sum())
    return df, report


# ------------------------------------------------------------------
# Session-level aggregation
# ------------------------------------------------------------------
def get_max_funnel_stage(events):
    """Highest funnel stage reached in a session."""
    stage_value = {stage: i for i, stage in enumerate(FUNNEL_STAGE)}
    max_idx = -1
    for e in events:
        if e in stage_value and stage_value[e] > max_idx:
            max_idx = stage_value[e]
    return FUNNEL_STAGE[max_idx] if max_idx != -1 else "browse"


@st.cache_data(show_spinner=False)
def build_session_summary(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # IMPORTANT: sort so event_sequence + 'first' aggregations are correct
    df = df.sort_values(["session_id", "timestamp"])

    df["weeknumber"] = df["timestamp"].dt.isocalendar().week.astype(int)
    df["date"] = df["timestamp"].dt.date
    df["dayofweek"] = df["timestamp"].dt.day_name()
    df["month"] = df["timestamp"].dt.month
    df["year"] = df["timestamp"].dt.year
    df["hour"] = df["timestamp"].dt.hour
    df["event_sequence"] = df.groupby("session_id").cumcount() + 1

    session_summary = (
        df.groupby("session_id")
        .agg(
            user_id=("user_id", "first"),
            session_start=("timestamp", "min"),
            session_end=("timestamp", "max"),
            event=("event", lambda x: list(x)),
            event_sequence=("event_sequence", "max"),
            device=("device", "first"),
            region=("region", "first"),
            channel=("channel", "first"),
            category=("category", "first"),
            revenue=("revenue", "max"),
            weeknumber=("weeknumber", "first"),
            date=("date", "first"),
            dayofweek=("dayofweek", "first"),
            month=("month", "first"),
            year=("year", "first"),
            hour=("hour", "first"),
            bounce_flag=("bounce_flag", "first"),
        )
        .reset_index()
    )

    session_summary["session_duration"] = (
        session_summary["session_end"] - session_summary["session_start"]
    ).dt.total_seconds()

    session_summary["Max_Funnel_Stage"] = session_summary["event"].apply(get_max_funnel_stage)

    # Numeric helper: how far into the funnel the session got (0..3)
    stage_rank = {s: i for i, s in enumerate(FUNNEL_STAGE)}
    session_summary["stage_rank"] = session_summary["Max_Funnel_Stage"].map(stage_rank)

    return session_summary


def compute_funnel(session_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, stage in enumerate(FUNNEL_STAGE):
        if i == 0:
            count = len(session_summary)
        else:
            count = len(
                session_summary[
                    session_summary["Max_Funnel_Stage"].isin(FUNNEL_STAGE[i:])
                ]
            )
        rows.append({"Stage": stage, "Sessions": count, "Stage_Order": i})

    fd = pd.DataFrame(rows)
    fd["Conversion"] = (fd["Sessions"] / fd["Sessions"].iloc[0] * 100).round(2)
    fd["Drop_Off_Rate"] = (
        (1 - fd["Sessions"] / fd["Sessions"].shift(1)) * 100
    ).fillna(0).round(2)
    return fd


# ------------------------------------------------------------------
# Sidebar: data source + filters
# ------------------------------------------------------------------
st.sidebar.header("📂 Data source")

uploaded_file = st.sidebar.file_uploader("Upload ecommerce_funnel_dataset.csv", type=["csv"])

if uploaded_file is None:
    st.info(
        "👈 Upload `ecommerce_funnel_dataset.csv` from the sidebar to load the dashboard.\n\n"
        "Expected columns: `user_id`, `session_id`, `timestamp`, `event`, `device`, "
        "`region`, `channel`, `category`, `revenue`, `bounce_flag`."
    )
    st.stop()

with st.spinner("Loading & cleaning data..."):
    df, quality_report = load_and_clean(uploaded_file)

st.sidebar.subheader("🎛️ Filters")

min_date = df["timestamp"].min().date()
max_date = df["timestamp"].max().date()

date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

def multiselect_all(label, series):
    opts = sorted(series.dropna().unique().tolist())
    return st.sidebar.multiselect(label, opts, default=opts)

devices = multiselect_all("Device", df["device"])
regions = multiselect_all("Region", df["region"])
channels = multiselect_all("Channel", df["channel"])
categories = multiselect_all("Category", df["category"])

# Apply filters
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

mask = (
    (df["timestamp"].dt.date >= start_date)
    & (df["timestamp"].dt.date <= end_date)
    & (df["device"].isin(devices))
    & (df["region"].isin(regions))
    & (df["channel"].isin(channels))
    & (df["category"].isin(categories))
)
filtered = df[mask].copy()

if filtered.empty:
    st.warning("No data matches the selected filters.")
    st.stop()

# Build session summary on filtered rows
session_summary = build_session_summary(filtered)
funnel_df = compute_funnel(session_summary)


# ------------------------------------------------------------------
# Header + KPIs
# ------------------------------------------------------------------
st.title("🛒 E-commerce Funnel Dashboard")
st.caption(
    f"**{start_date} → {end_date}**  |  "
    f"{session_summary['user_id'].nunique():,} users  ·  "
    f"{session_summary['session_id'].nunique():,} sessions  ·  "
    f"{len(filtered):,} events"
)

purchase_sessions = session_summary[session_summary["Max_Funnel_Stage"] == "purchase"]
revenue_series = purchase_sessions["revenue"].dropna()

total_revenue = revenue_series.sum() if len(revenue_series) else 0.0
aov = revenue_series.mean() if len(revenue_series) else 0.0
n_orders = int(len(revenue_series))

overall_conversion = (
    funnel_df.loc[funnel_df["Stage"] == "purchase", "Conversion"].values[0]
    if len(funnel_df)
    else 0.0
)
cart_rate = (
    funnel_df.loc[funnel_df["Stage"] == "add to cart", "Conversion"].values[0]
    if len(funnel_df)
    else 0.0
)
checkout_rate = (
    funnel_df.loc[funnel_df["Stage"] == "checkout", "Conversion"].values[0]
    if len(funnel_df)
    else 0.0
)
avg_duration = session_summary["session_duration"].mean()
bounce_rate = session_summary["bounce_flag"].mean() * 100 if "bounce_flag" in session_summary else np.nan

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Sessions", f"{len(session_summary):,}")
k2.metric("Total Revenue", f"${total_revenue:,.2f}")
k3.metric("Orders", f"{n_orders:,}")
k4.metric("AOV", f"${aov:,.2f}")
k5.metric("Purchase Conv.", f"{overall_conversion:.2f}%")
k6.metric("Avg Session", f"{avg_duration:.1f}s")

st.divider()


# ------------------------------------------------------------------
# Tabs
# ------------------------------------------------------------------
tab_overview, tab_funnel, tab_breakdown, tab_time, tab_sessions, tab_quality = st.tabs(
    ["📊 Overview", "🔻 Funnel", "🧩 Breakdown", "📅 Time", "📋 Sessions", "🧹 Data Quality"]
)


# ==================================================================
# OVERVIEW
# ==================================================================
with tab_overview:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Funnel Stage Mix")
        stage_mix = (
            session_summary["Max_Funnel_Stage"]
            .value_counts()
            .reindex(FUNNEL_STAGE, fill_value=0)
            .reset_index()
        )
        stage_mix.columns = ["Stage", "Sessions"]
        fig = px.bar(
            stage_mix,
            x="Stage",
            y="Sessions",
            text="Sessions",
            color="Stage",
            color_discrete_sequence=px.colors.sequential.Blues_r,
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, height=380, margin=dict(t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Stage-to-Stage Conversion")
        fig = go.Figure(
            go.Funnel(
                y=funnel_df["Stage"],
                x=funnel_df["Sessions"],
                textinfo="value+percent initial",
                marker=dict(color=px.colors.sequential.Teal_r[: len(funnel_df)]),
            )
        )
        fig.update_layout(height=380, margin=dict(t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        st.subheader("Drop-off by Stage")
        dd = funnel_df.iloc[1:]
        fig = px.bar(
            dd,
            x="Stage",
            y="Drop_Off_Rate",
            text="Drop_Off_Rate",
            color="Drop_Off_Rate",
            color_continuous_scale="Reds",
        )
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig.update_layout(
            height=340, coloraxis_showscale=False, yaxis_title="Drop-off (%)",
            margin=dict(t=20, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        st.subheader("Session Duration Distribution")
        dur = session_summary[session_summary["session_duration"] >= 0]["session_duration"]
        fig = px.histogram(dur, nbins=40, color_discrete_sequence=["#4C78A8"])
        fig.update_layout(
            height=340, xaxis_title="Seconds", yaxis_title="Sessions",
            margin=dict(t=20, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)


# ==================================================================
# FUNNEL
# ==================================================================
with tab_funnel:
    st.subheader("🔗 Overall Funnel Analysis")

    disp = funnel_df.copy()
    disp["Drop_Off_Rate"] = disp["Drop_Off_Rate"].map(lambda v: f"{v:.2f}%")
    disp["Conversion"] = disp["Conversion"].map(lambda v: f"{v:.2f}%")
    st.dataframe(disp, use_container_width=True, hide_index=True)

    colA, colB = st.columns(2)

    with colA:
        st.subheader("Sessions per Stage")
        fig = px.bar(
            funnel_df, x="Stage", y="Sessions", text="Sessions",
            color="Sessions", color_continuous_scale="Blues",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            height=400, coloraxis_showscale=False,
            xaxis_title="", yaxis_title="Sessions",
            margin=dict(t=20, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with colB:
        st.subheader("Conversion vs First Stage (%)")
        fig = px.line(
            funnel_df, x="Stage", y="Conversion",
            markers=True, text="Conversion",
        )
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="top center")
        fig.update_layout(
            height=400, xaxis_title="", yaxis_title="Conversion (%)",
            margin=dict(t=20, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Funnel by Segment")
    dim = st.selectbox(
        "Break down funnel by:",
        ["device", "region", "channel", "category"],
        key="funnel_dim",
    )

    rows = []
    for val, grp in session_summary.groupby(dim):
        f = compute_funnel(grp)
        row = {"Segment": val}
        for _, r in f.iterrows():
            row[r["Stage"]] = r["Sessions"]
        row["Purchase_Conv_%"] = round(
            f.loc[f["Stage"] == "purchase", "Conversion"].values[0], 2
        )
        rows.append(row)

    seg_df = pd.DataFrame(rows).sort_values("Purchase_Conv_%", ascending=False)
    st.dataframe(seg_df, use_container_width=True, hide_index=True)

    melted = seg_df.melt(
        id_vars="Segment",
        value_vars=FUNNEL_STAGE,
        var_name="Stage",
        value_name="Sessions",
    )
    fig = px.bar(
        melted, x="Segment", y="Sessions", color="Stage", barmode="group",
        category_orders={"Stage": FUNNEL_STAGE},
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(height=420, margin=dict(t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)


# ==================================================================
# BREAKDOWN
# ==================================================================
with tab_breakdown:
    st.subheader("Conversion by Dimension")

    def conversion_table(dim):
        g = session_summary.groupby(dim).agg(
            Sessions=("session_id", "count"),
            Purchases=("Max_Funnel_Stage", lambda s: (s == "purchase").sum()),
            Revenue=("revenue", "sum"),
        )
        g["Conversion_%"] = (g["Purchases"] / g["Sessions"] * 100).round(2)
        g["Revenue"] = g["Revenue"].round(2)
        return g.reset_index().sort_values("Conversion_%", ascending=False)

    for dim in ["device", "region", "channel", "category"]:
        c1, c2 = st.columns([1, 1])
        tbl = conversion_table(dim)

        with c1:
            st.markdown(f"**By {dim.title()}**")
            st.dataframe(tbl, use_container_width=True, hide_index=True)

        with c2:
            fig = px.bar(
                tbl, x=dim, y="Conversion_%", color="Sessions",
                color_continuous_scale="Viridis", text="Conversion_%",
            )
            fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig.update_layout(
                height=320, coloraxis_showscale=False,
                yaxis_title="Purchase Conversion (%)",
                margin=dict(t=20, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

        st.divider()


# ==================================================================
# TIME
# ==================================================================
with tab_time:
    daily = (
        session_summary.groupby("date")
        .agg(
            Sessions=("session_id", "count"),
            Purchases=("Max_Funnel_Stage", lambda s: (s == "purchase").sum()),
            Revenue=("revenue", "sum"),
        )
        .reset_index()
    )
    daily["Conversion_%"] = (daily["Purchases"] / daily["Sessions"] * 100).round(2)

    st.subheader("Daily Sessions & Purchases")
    fig = go.Figure()
    fig.add_bar(x=daily["date"], y=daily["Sessions"], name="Sessions", marker_color="#4C78A8")
    fig.add_bar(x=daily["date"], y=daily["Purchases"], name="Purchases", marker_color="#F58518")
    fig.update_layout(
        barmode="group", height=380,
        xaxis_title="", yaxis_title="Count", margin=dict(t=20, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Daily Conversion %")
        fig = px.line(daily, x="date", y="Conversion_%", markers=True)
        fig.update_layout(height=320, xaxis_title="", margin=dict(t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Daily Revenue")
        fig = px.area(daily, x="date", y="Revenue")
        fig.update_layout(height=320, xaxis_title="", margin=dict(t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sessions Heatmap — Day of Week × Hour")
    heat = (
        session_summary.groupby(["dayofweek", "hour"])
        .size()
        .reset_index(name="Sessions")
    )
    heat["dayofweek"] = pd.Categorical(heat["dayofweek"], categories=DAY_ORDER, ordered=True)
    pivot = heat.pivot(index="dayofweek", columns="hour", values="Sessions").fillna(0)

    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="YlGnBu",
        labels=dict(x="Hour of Day", y="Day of Week", color="Sessions"),
    )
    fig.update_layout(height=380, margin=dict(t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)


# ==================================================================
# SESSIONS
# ==================================================================
with tab_sessions:
    st.subheader("Session Summary")

    cols = [
        "session_id", "user_id", "session_start", "session_end",
        "session_duration", "event_sequence", "Max_Funnel_Stage",
        "device", "region", "channel", "category", "revenue",
        "bounce_flag", "date", "hour",
    ]
    cols = [c for c in cols if c in session_summary.columns]

    stage_filter = st.multiselect(
        "Filter by Max Funnel Stage",
        FUNNEL_STAGE,
        default=FUNNEL_STAGE,
    )
    view = session_summary[session_summary["Max_Funnel_Stage"].isin(stage_filter)][cols]

    st.dataframe(view, use_container_width=True, hide_index=True, height=520)

    st.download_button(
        "⬇️ Download session summary (CSV)",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="session_summary.csv",
        mime="text/csv",
    )

    st.metric("Rows shown", f"{len(view):,}")


# ==================================================================
# DATA QUALITY
# ==================================================================
with tab_quality:
    st.subheader("Data Cleaning Report")

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Rows (raw)", f"{quality_report['rows_before']:,}")
    q2.metric("Rows (clean)", f"{quality_report['rows_after']:,}")
    q3.metric("Duplicates dropped", f"{quality_report['dups_before']:,}")
    q4.metric(
        "Nulls dropped",
        f"{int(quality_report['nulls_before'].sum()):,}",
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Null values BEFORE cleaning**")
        n = quality_report["nulls_before"].reset_index()
        n.columns = ["Column", "Nulls"]
        st.dataframe(n, use_container_width=True, hide_index=True)

    with c2:
        st.markdown("**Null values AFTER cleaning**")
        n = quality_report["nulls_after"].reset_index()
        n.columns = ["Column", "Nulls"]
        st.dataframe(n, use_container_width=True, hide_index=True)

    st.markdown("**Filtered raw data preview**")
    st.dataframe(filtered.head(200), use_container_width=True, hide_index=True)

