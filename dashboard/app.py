"""
crude_oil_intel/dashboard/app.py
=================================
Streamlit dashboard for the Crude Oil Intelligence system.

Run:
    streamlit run dashboard/app.py --server.port 8501
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import psycopg2
import psycopg2.extras
import streamlit as st

IST = ZoneInfo("Asia/Kolkata")
UTC = timezone.utc

# ---------------------------------------------------------------------------
# Page config + Custom CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Crude Oil Intelligence Dashboard",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject premium dark theme CSS
st.markdown("""
<style>
    /* ---- Global ---- */
    .stApp {
        background: linear-gradient(160deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
    }
    /* KPI metric cards */
    [data-testid="stMetric"] {
        background: rgba(30, 37, 48, 0.7);
        border: 1px solid rgba(110, 118, 129, 0.2);
        border-radius: 12px;
        padding: 16px 18px 12px 18px;
        backdrop-filter: blur(8px);
        transition: border-color 0.3s ease;
    }
    [data-testid="stMetric"]:hover {
        border-color: rgba(244, 162, 97, 0.5);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        color: #8b949e !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.65rem !important;
        font-weight: 600 !important;
    }
    /* Section headers */
    .stMarkdown h2, .stMarkdown h3 {
        border-bottom: 1px solid rgba(110,118,129,0.2);
        padding-bottom: 8px;
    }
    /* Sidebar polish */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
        border-right: 1px solid rgba(110,118,129,0.15);
    }
    /* Dataframe styling */
    .stDataFrame { border-radius: 8px; overflow: hidden; }
    /* News headline cards */
    .headline-card {
        background: rgba(30, 37, 48, 0.5);
        border-left: 3px solid #F4A261;
        padding: 10px 14px;
        margin-bottom: 8px;
        border-radius: 0 8px 8px 0;
        transition: background 0.2s ease;
    }
    .headline-card:hover { background: rgba(30, 37, 48, 0.8); }
    .headline-card.fear-high { border-left-color: #e63946; }
    .headline-card.fear-med { border-left-color: #ffd700; }
    .headline-card.fear-low { border-left-color: #06d6a0; }
    .headline-meta {
        font-size: 0.75rem;
        color: #8b949e;
        margin-top: 4px;
    }
    /* Dividers */
    hr { border-color: rgba(110,118,129,0.15) !important; }
    /* Footer */
    .footer-text {
        text-align: center;
        color: #484f58;
        font-size: 0.72rem;
        padding: 20px 0 10px 0;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def get_dsn() -> str:
    return os.environ.get(
        "TIMESCALE_DSN",
        "postgresql://crude_admin:changeme123@timescaledb:5432/crude_intel"
    )


def query_df(sql: str, params=None) -> pd.DataFrame:
    conn = None
    try:
        conn = psycopg2.connect(get_dsn())
        return pd.read_sql(sql, conn, params=params)
    except Exception as exc:
        st.warning(f"⚠️ DB query failed: {exc}")
        return pd.DataFrame()
    finally:
        if conn:
            try: conn.close()
            except Exception: pass


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300)
def load_cushing_inventory(days: int = 90) -> pd.DataFrame:
    return query_df(f"""
        SELECT ts AT TIME ZONE 'Asia/Kolkata' AS ts_ist,
               metric_value / 1e6 AS value_mmbbl, status
        FROM market_signals
        WHERE metric_name = 'crude_inventory_cushing_bbl' AND source = 'EIA'
          AND ts >= NOW() - INTERVAL '{days} days'
        ORDER BY ts ASC
    """)


@st.cache_data(ttl=300)
def load_usd_inr(days: int = 90) -> pd.DataFrame:
    return query_df(f"""
        SELECT ts AT TIME ZONE 'Asia/Kolkata' AS ts_ist,
               metric_value AS rate, status
        FROM market_signals
        WHERE metric_name = 'usd_inr_rate' AND ts >= NOW() - INTERVAL '{days} days'
        ORDER BY ts ASC
    """)


@st.cache_data(ttl=60)
def load_fear_index(days: int = 14) -> pd.DataFrame:
    return query_df(f"""
        SELECT published_at AT TIME ZONE 'Asia/Kolkata' AS ts_ist,
               fear_index, fear_7d_avg, alert_level
        FROM v_fear_rolling
        WHERE published_at >= NOW() - INTERVAL '{days} days'
        ORDER BY published_at ASC
    """)


@st.cache_data(ttl=60)
def load_latest_headlines(n: int = 10) -> pd.DataFrame:
    return query_df(f"""
        SELECT published_at AT TIME ZONE 'Asia/Kolkata' AS ts_ist,
               headline, fear_index, alert_level, composite_score, tags
        FROM geopolitical_events
        ORDER BY published_at DESC LIMIT {n}
    """)


@st.cache_data(ttl=300)
def load_satellite_log(days: int = 30) -> pd.DataFrame:
    return query_df(f"""
        SELECT observation_ts AT TIME ZONE 'Asia/Kolkata' AS ts_ist,
               platform, estimated_volume_bbl, cloud_cover_pct,
               volume_confidence, status
        FROM satellite_inventory
        WHERE observation_ts >= NOW() - INTERVAL '{days} days'
        ORDER BY observation_ts DESC LIMIT 50
    """)


@st.cache_data(ttl=60)
def load_latest_signals() -> pd.DataFrame:
    return query_df("SELECT * FROM v_latest_signals ORDER BY source, metric_name")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def stale_banner(df: pd.DataFrame, source_label: str, max_age_hours: float = 48) -> None:
    if df.empty:
        st.error(f"🔴 **STALE DATA** — {source_label}: No data available.")
        return
    if "status" in df.columns and "STALE" in df["status"].values:
        st.warning(f"🟡 **STALE** — {source_label}: Latest record is marked stale.")


def alert_color(level: str) -> str:
    return {"NONE": "🟢", "WATCH": "🟡", "WARNING": "🟠", "CRITICAL": "🔴"}.get(level, "⚪")


def fmt_metric(val, unit: str = "", decimals: int = 2) -> str:
    """Format a metric value for display."""
    if val is None or val == "N/A":
        return "—"
    try:
        v = float(val)
        if abs(v) >= 1e6:
            return f"{v/1e6:,.{decimals}f} M{unit}"
        return f"{v:,.{decimals}f}{unit}"
    except (ValueError, TypeError):
        return str(val)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🛢️ Oil Intel")
    st.caption("Supply-Side Signal Monitor")
    st.divider()

    lookback_days = st.slider("📅 Lookback", 7, 365, 90, help="Number of days to display")
    auto_refresh = st.toggle("🔄 Auto-refresh", value=True)
    if auto_refresh:
        st.query_params["_ts"] = str(int(datetime.now().timestamp() // 60))

    st.divider()
    now_ist = datetime.now(IST)
    c1, c2 = st.columns(2)
    c1.metric("IST", now_ist.strftime("%H:%M"))
    c2.metric("UTC", datetime.now(UTC).strftime("%H:%M"))

    st.caption("**MCX Hours**: 09:00 – 23:55 IST")

    st.divider()
    latest = load_latest_signals()
    if not latest.empty:
        st.markdown("**📡 Signal Status**")
        for _, row in latest.iterrows():
            icon = "✅" if row.get("status") == "LIVE" else "⚠️"
            name = str(row.get("metric_name", "")).replace("_", " ").title()
            st.caption(f"{icon} {name}")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    f"# 🛢️ Crude Oil Intelligence Dashboard\n"
    f"*MCX F&O Supply-Side Signal Monitor* &nbsp;·&nbsp; "
    f"Last updated: **{datetime.now(IST).strftime('%d %b %Y, %H:%M IST')}**"
)

# ---------------------------------------------------------------------------
# Row 1 — KPI Tiles
# ---------------------------------------------------------------------------

latest_df = load_latest_signals()


def get_val(metric: str):
    """Get the raw metric value."""
    if latest_df.empty:
        return None
    row = latest_df[latest_df["metric_name"] == metric]
    if row.empty:
        return None
    return row.iloc[0]["metric_value"]


def get_status(metric: str) -> str:
    if latest_df.empty:
        return ""
    row = latest_df[latest_df["metric_name"] == metric]
    if row.empty:
        return ""
    return row.iloc[0].get("status", "")


kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

# Cushing — format as MMBbl
cushing_val = get_val("crude_inventory_cushing_bbl")
cushing_display = f"{cushing_val/1e6:.1f}" if cushing_val else "—"
kpi1.metric("Cushing Stocks", cushing_display, delta=None, help="MMBbl (EIA Weekly)")

# USD/INR
usd_val = get_val("usd_inr_rate")
kpi2.metric("USD / INR", f"{usd_val:.2f}" if usd_val else "—")

# Fed Rate
fed_val = get_val("fed_funds_rate_pct")
kpi3.metric("Fed Rate %", f"{fed_val:.2f}" if fed_val else "—")

# Fear Index
fear_val = get_val("geopolitical_fear_index")
kpi4.metric("Fear Index", f"{fear_val:.2f}" if fear_val else "—",
            help="0 = Calm, 1 = Extreme Fear")

# MCX Crude
kpi5.metric("MCX Crude ₹", "Paused", help="Connect Kite WebSocket to enable")

st.divider()

# ---------------------------------------------------------------------------
# Row 2 — EIA Cushing Inventory
# ---------------------------------------------------------------------------

st.subheader("📦 EIA Cushing, OK — Crude Inventory")
eia_df = load_cushing_inventory(lookback_days)
stale_banner(eia_df, "EIA Inventory")

if not eia_df.empty:
    eia_df["delta_mmbbl"] = eia_df["value_mmbbl"].diff()
    eia_df["drawdown"] = eia_df["delta_mmbbl"] < -1.0

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=eia_df["ts_ist"], y=eia_df["value_mmbbl"],
        name="Cushing Stocks",
        line=dict(color="#F4A261", width=2.5),
        fill="tozeroy", fillcolor="rgba(244,162,97,0.08)",
    ))

    drawdown_df = eia_df[eia_df["drawdown"]]
    if not drawdown_df.empty:
        fig.add_trace(go.Scatter(
            x=drawdown_df["ts_ist"], y=drawdown_df["value_mmbbl"],
            mode="markers",
            marker=dict(symbol="triangle-down", size=12, color="#e63946"),
            name="Drawdown Alert (>1 MMBbl)",
        ))

    fig.update_layout(
        height=320, template="plotly_dark",
        xaxis_title="Date (IST)", yaxis_title="Million Barrels",
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

    if not drawdown_df.empty and pd.Timestamp(drawdown_df.iloc[-1]["ts_ist"]) > (
        pd.Timestamp.now() - pd.Timedelta(days=10)
    ):
        st.error("🔴 **SUPPLY DRAWDOWN** — Cushing stocks fell >1 MMBbl in the last report.")

# ---------------------------------------------------------------------------
# Row 3 — FX + Fear Index
# ---------------------------------------------------------------------------

col_fx, col_fear = st.columns([3, 2])

with col_fx:
    st.subheader("💱 USD / INR Exchange Rate")
    fx_df = load_usd_inr(lookback_days)
    stale_banner(fx_df, "FRED USD/INR")
    if not fx_df.empty:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=fx_df["ts_ist"], y=fx_df["rate"],
            name="USD/INR", line=dict(color="#2EC4B6", width=2),
            fill="tozeroy", fillcolor="rgba(46,196,182,0.06)",
        ))
        fig2.update_layout(
            height=260, template="plotly_dark",
            xaxis_title="Date (IST)", yaxis_title="INR per USD",
            margin=dict(l=0, r=0, t=5, b=0),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig2, use_container_width=True)

with col_fear:
    st.subheader("😰 Geopolitical Fear Index")
    fear_df = load_fear_index(lookback_days)
    stale_banner(fear_df, "NewsAPI Sentiment")

    if not fear_df.empty:
        latest_fear = float(fear_df["fear_index"].iloc[-1])
        fig3 = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=latest_fear,
            number={"suffix": "", "font": {"size": 38, "color": "#e6edf3"}},
            delta={"reference": float(fear_df["fear_index"].mean()),
                   "increasing": {"color": "#e63946"},
                   "decreasing": {"color": "#06d6a0"}},
            gauge={
                "axis":  {"range": [0, 1], "tickwidth": 1, "tickcolor": "#484f58"},
                "bar":   {"color": "#F4A261"},
                "bgcolor": "rgba(30,37,48,0.5)",
                "steps": [
                    {"range": [0.00, 0.35], "color": "#1a472a"},
                    {"range": [0.35, 0.55], "color": "#856d00"},
                    {"range": [0.55, 0.75], "color": "#b35900"},
                    {"range": [0.75, 1.00], "color": "#8b0000"},
                ],
                "threshold": {"line": {"color": "#e6edf3", "width": 2}, "value": 0.75},
            },
            title={"text": "Fear (0 = Calm · 1 = Extreme)", "font": {"size": 12, "color": "#8b949e"}},
        ))
        fig3.update_layout(
            height=260, template="plotly_dark",
            margin=dict(l=20, r=20, t=30, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig3, use_container_width=True)

# ---------------------------------------------------------------------------
# Row 4 — News Headlines
# ---------------------------------------------------------------------------

st.subheader("📰 Geopolitical Headlines")
headlines_df = load_latest_headlines(8)

if not headlines_df.empty:
    for _, row in headlines_df.iterrows():
        fear = row.get("fear_index", 0) or 0
        score = row.get("composite_score", 0) or 0
        ts = row.get("ts_ist", "")
        tags = " ".join(f"`{t}`" for t in (row.get("tags") or [])[:3])

        # Color-code by fear level
        if fear >= 0.7:
            css_class = "fear-high"
        elif fear >= 0.45:
            css_class = "fear-med"
        else:
            css_class = "fear-low"

        ts_str = ts.strftime("%d %b, %H:%M") if hasattr(ts, "strftime") else str(ts)[:16]

        st.markdown(
            f'<div class="headline-card {css_class}">'
            f'<strong>{row["headline"]}</strong>'
            f'<div class="headline-meta">'
            f'{ts_str} &nbsp;·&nbsp; Fear: {fear:.2f} &nbsp;·&nbsp; '
            f'Sentiment: {score:+.2f} &nbsp;·&nbsp; {tags}'
            f'</div></div>',
            unsafe_allow_html=True
        )
else:
    st.info("No recent headlines. Check NewsAPI ingestion.")

# ---------------------------------------------------------------------------
# Row 5 — Satellite Analysis
# ---------------------------------------------------------------------------

st.divider()
st.subheader("🛰️ Sentinel Satellite Analysis — Cushing, OK")

# Volume comparison chart
sat_vol_df = query_df(f"""
    SELECT ts AT TIME ZONE 'Asia/Kolkata' AS ts_ist,
           metric_value / 1e6 AS value_mmbbl,
           source::text AS source
    FROM market_signals
    WHERE metric_name IN ('crude_inventory_cushing_bbl', 'cushing_satellite_volume_bbl')
      AND ts >= NOW() - INTERVAL '{lookback_days} days'
    ORDER BY ts ASC
""")

sat_col1, sat_col2 = st.columns([3, 1])

with sat_col1:
    if not sat_vol_df.empty and 'COPERNICUS' in sat_vol_df['source'].values:
        fig_sat = go.Figure()

        eia_subset = sat_vol_df[sat_vol_df['source'] == 'EIA']
        if not eia_subset.empty:
            fig_sat.add_trace(go.Scatter(
                x=eia_subset["ts_ist"], y=eia_subset["value_mmbbl"],
                name="EIA Official",
                line=dict(color="#F4A261", width=2.5),
                fill="tozeroy", fillcolor="rgba(244,162,97,0.06)",
            ))

        sat_subset = sat_vol_df[sat_vol_df['source'] == 'COPERNICUS']
        if not sat_subset.empty:
            fig_sat.add_trace(go.Scatter(
                x=sat_subset["ts_ist"], y=sat_subset["value_mmbbl"],
                name="Satellite Estimate",
                line=dict(color="#06D6A0", width=2, dash="dot"),
                mode="lines+markers",
                marker=dict(size=10, symbol="star", color="#06D6A0",
                            line=dict(width=1, color="#0d1117")),
            ))

        fig_sat.update_layout(
            height=280, template="plotly_dark",
            xaxis_title="Date (IST)", yaxis_title="Million Barrels",
            legend=dict(orientation="h", y=1.12),
            margin=dict(l=0, r=0, t=10, b=0),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_sat, use_container_width=True)
    else:
        st.info("📡 Satellite volume estimates will appear here once Sentinel-2 imagery is processed.")

with sat_col2:
    # Quick stats panel
    if not sat_vol_df.empty and 'COPERNICUS' in sat_vol_df['source'].values:
        sat_only = sat_vol_df[sat_vol_df['source'] == 'COPERNICUS']
        eia_only = sat_vol_df[sat_vol_df['source'] == 'EIA']
        if not sat_only.empty:
            latest_sat = sat_only["value_mmbbl"].iloc[-1]
            st.metric("🛰️ Satellite Est.", f"{latest_sat:.1f} MMBbl")
        if not eia_only.empty:
            latest_eia = eia_only["value_mmbbl"].iloc[-1]
            st.metric("📊 EIA Official", f"{latest_eia:.1f} MMBbl")

        if not sat_only.empty and not eia_only.empty:
            diff = latest_sat - latest_eia
            diff_pct = abs(diff) / latest_eia * 100
            direction = "▲" if diff > 0 else "▼"
            color = "🟢" if diff_pct < 10 else "🟡" if diff_pct < 20 else "🔴"
            st.metric("Divergence", f"{color} {diff_pct:.1f}%",
                      delta=f"{direction} {abs(diff):.1f} MMBbl")

            if diff_pct > 15:
                dir_word = "higher" if diff > 0 else "lower"
                st.warning(
                    f"⚠️ Satellite is **{diff_pct:.0f}% {dir_word}** than EIA. "
                    "Potential unreported inventory change."
                )

# Observation log (collapsible)
with st.expander("📋 Satellite Observation Log", expanded=False):
    sat_df = load_satellite_log(30)
    stale_banner(sat_df, "Copernicus/Sentinel", max_age_hours=120)

    if not sat_df.empty:
        st.dataframe(
            sat_df.rename(columns={
                "ts_ist":             "Acquisition (IST)",
                "platform":           "Platform",
                "estimated_volume_bbl": "Est. Volume (BBL)",
                "cloud_cover_pct":    "Cloud %",
                "volume_confidence":  "Confidence",
                "status":             "Status",
            }),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No satellite observations in the last 30 days.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown(
    '<div class="footer-text">'
    '<strong>Data Sources</strong>: EIA API · FRED · Copernicus CDSE (Sentinel-1/2) · '
    'NewsAPI · NOAA NHC<br>'
    '<strong>NLP</strong>: FinBERT + VADER &nbsp;·&nbsp; '
    '<strong>CV</strong>: OpenCV Shadow Detection &nbsp;·&nbsp; '
    '<strong>Storage</strong>: TimescaleDB<br>'
    '⚠️ For informational purposes only. Not financial advice.'
    '</div>',
    unsafe_allow_html=True
)