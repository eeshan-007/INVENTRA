import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="INVENTRA | Intelligence Platform",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"

APP_NAME = "INVENTRA"
APP_VERSION = "1.0"

NAVIGATION = [
    "Overview",
    "Demand Forecast",
    "Inventory Intelligence",
    "Replenishment",
    "Product Analytics",
    "Data & Reports"
]

FORECAST_FILES = {
    "7 Days": "direct_forecast_7_days.csv",
    "14 Days": "direct_forecast_14_days.csv",
    "30 Days": "direct_forecast_30_days.csv"
}


# ============================================================
# 2. CUSTOM SVG ICON LIBRARY
# ============================================================

# Original line-art icons created for INVENTRA.
# These are vector graphics, not emoji characters.

ICON_PATHS = {

    "logo": """
        <path d="M12 2.8 21 7.5v9L12 21.2 3 16.5v-9L12 2.8Z"/>
        <path d="m3.5 7.7 8.5 4.6 8.5-4.6"/>
        <path d="M12 12.3v8.4"/>
        <path d="m7.5 5.2 9 4.7"/>
    """,

    "overview": """
        <rect x="3" y="3" width="8" height="8" rx="1.5"/>
        <rect x="13" y="3" width="8" height="5" rx="1.5"/>
        <rect x="13" y="10" width="8" height="11" rx="1.5"/>
        <rect x="3" y="13" width="8" height="8" rx="1.5"/>
    """,

    "forecast": """
        <path d="M3 18.5 8.5 12l4 3.2 7.5-9"/>
        <path d="M14.5 6.2H20v5.5"/>
        <path d="M3 21h18"/>
    """,

    "inventory": """
        <path d="M3 7.5 12 3l9 4.5v9L12 21l-9-4.5v-9Z"/>
        <path d="m3.5 7.7 8.5 4.5 8.5-4.5"/>
        <path d="M12 12.2V21"/>
        <path d="m8 5 9 4.5"/>
    """,

    "replenishment": """
        <path d="M4 5h2l2 11h10l2-8H7"/>
        <circle cx="10" cy="19" r="1.5"/>
        <circle cx="17" cy="19" r="1.5"/>
        <path d="M12 2v7"/>
        <path d="m9 6 3 3 3-3"/>
    """,

    "analytics": """
        <path d="M4 20V12"/>
        <path d="M10 20V5"/>
        <path d="M16 20v-9"/>
        <path d="M22 20V3"/>
        <path d="M2 20h21"/>
    """,

    "reports": """
        <path d="M6 2.8h8l5 5V21H6V2.8Z"/>
        <path d="M14 3v5h5"/>
        <path d="M9 13h7"/>
        <path d="M9 17h7"/>
        <path d="M9 9h2"/>
    """,

    "products": """
        <rect x="3" y="5" width="18" height="15" rx="2"/>
        <path d="M3 10h18"/>
        <path d="M8 5v5"/>
        <path d="M16 5v5"/>
        <path d="M8 15h3"/>
    """,

    "stock": """
        <path d="M4 7h16v13H4z"/>
        <path d="M2.5 7 5 3h14l2.5 4"/>
        <path d="M9 12h6"/>
        <path d="M12 10v5"/>
    """,

    "risk": """
        <path d="M12 3 21 19H3L12 3Z"/>
        <path d="M12 9v4"/>
        <circle cx="12" cy="16" r=".8"/>
    """,

    "target": """
        <circle cx="12" cy="12" r="9"/>
        <circle cx="12" cy="12" r="5"/>
        <circle cx="12" cy="12" r="1.5"/>
    """,

    "refresh": """
        <path d="M20 7v5h-5"/>
        <path d="M4 17v-5h5"/>
        <path d="M5.7 9a7 7 0 0 1 11.8-2L20 12"/>
        <path d="M4 12 6.5 17a7 7 0 0 0 11.8-2"/>
    """,

    "download": """
        <path d="M12 3v12"/>
        <path d="m7 10 5 5 5-5"/>
        <path d="M4 19h16"/>
    """,

    "calendar": """
        <rect x="3" y="5" width="18" height="16" rx="2"/>
        <path d="M7 3v4M17 3v4M3 10h18"/>
        <path d="M8 14h2M14 14h2M8 17h2"/>
    """,

    "database": """
        <ellipse cx="12" cy="5" rx="8.5" ry="3"/>
        <path d="M3.5 5v7c0 1.7 3.8 3 8.5 3s8.5-1.3 8.5-3V5"/>
        <path d="M3.5 12v7c0 1.7 3.8 3 8.5 3s8.5-1.3 8.5-3v-7"/>
    """,

    "arrow": """
        <path d="M4 12h15"/>
        <path d="m13 6 6 6-6 6"/>
    """
}


def svg_icon(name, size=24, color="#38BDF8"):

    paths = ICON_PATHS.get(name, ICON_PATHS["logo"])

    return f"""
    <svg
        xmlns="http://www.w3.org/2000/svg"
        width="{size}"
        height="{size}"
        viewBox="0 0 24 24"
        fill="none"
        stroke="{color}"
        stroke-width="1.7"
        stroke-linecap="round"
        stroke-linejoin="round"
        style="display:inline-block;vertical-align:middle;"
        aria-hidden="true"
    >
        {paths}
    </svg>
    """


# ============================================================
# 3. CUSTOM STYLING
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --background: #0B1120;
    --surface: #111C2F;
    --surface-light: #17243A;
    --border: #263750;
    --primary: #38BDF8;
    --secondary: #818CF8;
    --text: #F1F5F9;
    --muted: #94A3B8;
    --success: #34D399;
    --warning: #FBBF24;
    --danger: #FB7185;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--text);
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #0E1728;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #CBD5E1;
}

/* Brand */

.brand-container {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 4px 22px 4px;
}

.brand-icon {
    width: 48px;
    height: 48px;
    border: 1px solid #28516D;
    background: #112A42;
    border-radius: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.brand-name {
    font-size: 25px;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: 1px;
}

.brand-caption {
    font-size: 9px;
    color: var(--muted);
    letter-spacing: 1.5px;
    margin-top: 2px;
}

/* Page heading */

.page-heading {
    display: flex;
    align-items: center;
    gap: 15px;
    margin: 4px 0 5px 0;
}

.page-icon {
    width: 48px;
    height: 48px;
    background: #132C43;
    border: 1px solid #28516D;
    border-radius: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.page-title {
    font-size: 29px;
    font-weight: 800;
    color: #F8FAFC;
    line-height: 1.2;
}

.page-subtitle {
    font-size: 13px;
    color: var(--muted);
    margin: 8px 0 25px 63px;
}

/* Section headings */

.section-heading {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 24px 0 14px 0;
}

.section-heading span {
    font-size: 18px;
    font-weight: 700;
    color: #F1F5F9;
}

/* KPI cards */

.kpi-card {
    background: linear-gradient(
        145deg,
        #172740,
        #111C2F
    );
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px;
    min-height: 142px;
    transition: border-color 0.2s ease;
}

.kpi-card:hover {
    border-color: #3C7096;
}

.kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 18px;
}

.kpi-icon {
    width: 37px;
    height: 37px;
    background: #1B354F;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.kpi-label {
    color: var(--muted);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.7px;
}

.kpi-value {
    color: #FFFFFF;
    font-size: 25px;
    font-weight: 800;
    overflow-wrap: anywhere;
}

.kpi-caption {
    color: #8293A9;
    font-size: 11px;
    margin-top: 7px;
}

/* Information panels */

.info-panel {
    background: #14243A;
    border: 1px solid #29435F;
    border-left: 4px solid var(--primary);
    border-radius: 9px;
    padding: 14px 17px;
    margin: 15px 0;
    color: #CBD5E1;
    font-size: 12px;
    line-height: 1.7;
}

.warning-panel {
    background: #302817;
    border: 1px solid #6D5525;
    border-left: 4px solid var(--warning);
    border-radius: 9px;
    padding: 14px 17px;
    margin: 15px 0;
    color: #FDE68A;
    font-size: 12px;
    line-height: 1.7;
}

.status-label {
    color: var(--muted);
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}

/* Buttons */

.stButton > button {
    border-radius: 9px;
    border: 1px solid #315475;
    background: #17324D;
    color: #F1F5F9;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #204768;
    border-color: #38BDF8;
    color: white;
}

/* Select boxes */

div[data-baseweb="select"] > div {
    background: #142238;
    border-color: #30445E;
    border-radius: 8px;
}

/* Download buttons */

.stDownloadButton > button {
    background: #123B52;
    border: 1px solid #26769B;
    border-radius: 9px;
    color: #E0F2FE;
    font-weight: 600;
}

.stDownloadButton > button:hover {
    background: #19516E;
    border-color: #38BDF8;
}

/* Tables */

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 10px;
}

/* Dividers */

hr {
    border-color: var(--border);
}

/* Footer */

.footer {
    text-align: center;
    color: #64748B;
    font-size: 11px;
    line-height: 1.9;
    padding: 22px 0 8px 0;
}

/* Responsive cards */

@media (max-width: 768px) {

    .page-title {
        font-size: 23px;
    }

    .kpi-value {
        font-size: 21px;
    }

}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. DATA LOADING AND VALIDATION
# ============================================================

@st.cache_data(ttl=30)
def load_csv(filename):

    path = DATA_DIR / filename

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=30)
def load_all_data():

    history = load_csv(
        "daily_product_demand.csv"
    )

    forecast_7 = load_csv(
        FORECAST_FILES["7 Days"]
    )

    forecast_14 = load_csv(
        FORECAST_FILES["14 Days"]
    )

    forecast_30 = load_csv(
        FORECAST_FILES["30 Days"]
    )

    inventory = load_csv(
        "inventory_recommendations.csv"
    )

    selected = load_csv(
        "selected_products.csv"
    )

    # Historical data validation

    if not history.empty:

        if "Date" in history.columns:

            history["Date"] = pd.to_datetime(
                history["Date"],
                errors="coerce"
            )

        if "StockCode" in history.columns:

            history["StockCode"] = (
                history["StockCode"].astype(str)
            )

        if "Daily_Demand" in history.columns:

            history["Daily_Demand"] = pd.to_numeric(
                history["Daily_Demand"],
                errors="coerce"
            ).fillna(0)

    # Forecast validation

    for forecast in [
        forecast_7,
        forecast_14,
        forecast_30
    ]:

        if not forecast.empty:

            if "Date" in forecast.columns:

                forecast["Date"] = pd.to_datetime(
                    forecast["Date"],
                    errors="coerce"
                )

            if "StockCode" in forecast.columns:

                forecast["StockCode"] = (
                    forecast["StockCode"].astype(str)
                )

            if "Predicted_Demand" in forecast.columns:

                forecast["Predicted_Demand"] = pd.to_numeric(
                    forecast["Predicted_Demand"],
                    errors="coerce"
                ).fillna(0).clip(lower=0)

    # Inventory validation

    if not inventory.empty:

        if "StockCode" in inventory.columns:

            inventory["StockCode"] = (
                inventory["StockCode"].astype(str)
            )

        numeric_columns = [
            "Current_Stock",
            "Average_Daily_Forecast",
            "Historical_Demand_Std",
            "Lead_Time_Days",
            "Lead_Time_Demand",
            "Safety_Stock",
            "Reorder_Point",
            "Target_Stock",
            "Recommended_Order_Quantity",
            "Days_of_Cover"
        ]

        for column in numeric_columns:

            if column in inventory.columns:

                inventory[column] = pd.to_numeric(
                    inventory[column],
                    errors="coerce"
                )

    return (
        history,
        forecast_7,
        forecast_14,
        forecast_30,
        inventory,
        selected
    )


(
    history,
    forecast_7,
    forecast_14,
    forecast_30,
    inventory,
    selected
) = load_all_data()


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def format_number(value, decimals=2):

    try:

        if pd.isna(value):
            return "N/A"

        return f"{float(value):,.{decimals}f}"

    except (TypeError, ValueError):
        return "N/A"


def section_heading(title, icon="overview"):

    st.markdown(
        f"""
        <div class="section-heading">
            {svg_icon(icon, 23)}
            <span>{html.escape(title)}</span>
        </div>
        """,
        unsafe_allow_html=True
    )


def page_heading(title, subtitle, icon):

    st.markdown(
        f"""
        <div class="page-heading">
            <div class="page-icon">
                {svg_icon(icon, 27)}
            </div>
            <div class="page-title">
                {html.escape(title)}
            </div>
        </div>

        <div class="page-subtitle">
            {html.escape(subtitle)}
        </div>
        """,
        unsafe_allow_html=True
    )


def kpi_card(title, value, caption, icon="overview", color="#38BDF8"):

    st.markdown(
        f"""
        <div class="kpi-card">

            <div class="kpi-top">

                <div class="kpi-label">
                    {html.escape(str(title))}
                </div>

                <div class="kpi-icon">
                    {svg_icon(icon, 21, color)}
                </div>

            </div>

            <div class="kpi-value">
                {html.escape(str(value))}
            </div>

            <div class="kpi-caption">
                {html.escape(str(caption))}
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


def apply_chart_theme(fig, height=360):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, sans-serif",
            color="#CBD5E1",
            size=12
        ),
        margin=dict(
            l=20,
            r=20,
            t=60,
            b=25
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False
        ),
        yaxis=dict(
            gridcolor="#263750",
            zeroline=False
        )
    )

    return fig


def show_missing_file(filename):

    st.warning(
        f"Required dataset is unavailable: data/processed/{filename}"
    )


def download_csv(data, filename, label="Download CSV"):

    if data.empty:
        st.warning("There is no data available to download.")
        return

    st.download_button(
        label=label,
        data=data.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv"
    )


def inventory_status_counts(data):

    if data.empty or "Inventory_Status" not in data.columns:
        return pd.DataFrame()

    counts = (
        data["Inventory_Status"]
        .value_counts()
        .rename_axis("Status")
        .reset_index(name="Products")
    )

    return counts


# ============================================================
# 6. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        f"""
        <div class="brand-container">

            <div class="brand-icon">
                {svg_icon("logo", 29)}
            </div>

            <div>
                <div class="brand-name">
                    INVENTRA
                </div>

                <div class="brand-caption">
                    INVENTORY INTELLIGENCE
                </div>
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown(
        '<div class="status-label">WORKSPACE NAVIGATION</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Select workspace",
        NAVIGATION,
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        '<div class="status-label">MODEL INFORMATION</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div style="padding:12px 0;">

            <div style="display:flex;gap:9px;align-items:center;">
                {svg_icon("database", 19)}
                <span style="font-size:12px;">UCI Online Retail</span>
            </div>

            <div style="display:flex;gap:9px;align-items:center;margin-top:13px;">
                {svg_icon("forecast", 19)}
                <span style="font-size:12px;">Direct Random Forest</span>
            </div>

            <div style="display:flex;gap:9px;align-items:center;margin-top:13px;">
                {svg_icon("products", 19)}
                <span style="font-size:12px;">
                    {forecast_30["StockCode"].nunique() if not forecast_30.empty else 0} monitored products
                </span>
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    if st.button(
        "Refresh dashboard data",
        use_container_width=True
    ):

        st.cache_data.clear()
        st.rerun()

    st.markdown(
        """
        <div class="small-note" style="margin-top:18px;">
            INVENTRA Version 1.0
            <br>
            Demand and Inventory Intelligence
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 7. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    page_heading(
        "Dashboard Overview",
        "A unified view of demand forecasts, inventory health and replenishment activity.",
        "overview"
    )

    if history.empty or forecast_30.empty:

        st.error(
            "Historical demand or 30-day forecasting data is missing."
        )

        st.stop()

    total_products = (
        inventory["StockCode"].nunique()
        if not inventory.empty
        else forecast_30["StockCode"].nunique()
    )

    total_forecast = (
        forecast_30["Predicted_Demand"].sum()
    )

    average_daily = (
        forecast_30.groupby("Date")[
            "Predicted_Demand"
        ].sum().mean()
    )

    high_risk = 0
    reorder_count = 0

    if not inventory.empty:

        if "Inventory_Status" in inventory.columns:

            high_risk = (
                inventory["Inventory_Status"] ==
                "HIGH STOCKOUT RISK"
            ).sum()

            reorder_count = (
                inventory["Inventory_Status"] ==
                "REORDER REQUIRED"
            ).sum()

    # KPI cards

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        kpi_card(
            "PRODUCTS MONITORED",
            total_products,
            "Selected product portfolio",
            "products"
        )

    with c2:

        kpi_card(
            "30-DAY FORECAST",
            format_number(total_forecast),
            "Estimated total demand",
            "forecast"
        )

    with c3:

        kpi_card(
            "AVERAGE DAILY DEMAND",
            format_number(average_daily),
            "Across monitored products",
            "analytics"
        )

    with c4:

        kpi_card(
            "HIGH-RISK PRODUCTS",
            high_risk,
            "Rule-based inventory flags",
            "risk",
            "#FB7185"
        )

    # Forecast trend

    section_heading(
        "Demand Forecast Trend",
        "forecast"
    )

    daily = (
        forecast_30.groupby("Date")[
            "Predicted_Demand"
        ]
        .sum()
        .reset_index()
    )

    fig = px.area(
        daily,
        x="Date",
        y="Predicted_Demand",
        title="Projected Daily Demand — 30-Day Horizon"
    )

    fig.update_traces(
        line=dict(
            color="#38BDF8",
            width=2.5
        ),
        fillcolor="rgba(56,189,248,0.13)"
    )

    st.plotly_chart(
        apply_chart_theme(fig, 390),
        use_container_width=True
    )

    # Secondary charts

    left, right = st.columns(2)

    with left:

        section_heading(
            "Inventory Status Distribution",
            "inventory"
        )

        status_data = inventory_status_counts(
            inventory
        )

        if not status_data.empty:

            fig = px.pie(
                status_data,
                names="Status",
                values="Products",
                hole=0.62,
                title="Inventory Classification",
                color="Status",
                color_discrete_map={
                    "HIGH STOCKOUT RISK": "#FB7185",
                    "REORDER REQUIRED": "#FBBF24",
                    "STOCK BELOW TARGET": "#60A5FA",
                    "HEALTHY STOCK": "#34D399"
                }
            )

            st.plotly_chart(
                apply_chart_theme(fig, 350),
                use_container_width=True
            )

        else:

            st.info(
                "Inventory recommendations are unavailable."
            )

    with right:

        section_heading(
            "Top Forecasted Products",
            "products"
        )

        top_products = (
            forecast_30.groupby("StockCode")[
                "Predicted_Demand"
            ]
            .sum()
            .nlargest(10)
            .reset_index()
        )

        fig = px.bar(
            top_products,
            x="Predicted_Demand",
            y="StockCode",
            orientation="h",
            title="Highest Expected Product Demand",
            text_auto=".1f"
        )

        fig.update_layout(
            yaxis=dict(
                autorange="reversed"
            )
        )

        fig.update_traces(
            marker_color="#38BDF8"
        )

        st.plotly_chart(
            apply_chart_theme(fig, 350),
            use_container_width=True
        )

    st.markdown(
        """
        <div class="warning-panel">
            <strong>Forecast and inventory assumptions</strong><br>
            Demand forecasts are experimental model estimates.
            Inventory quantities and supplier lead times are simulated inputs.
            Inventory risk classifications are calculated rules, not observed
            historical stockout events.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 8. DEMAND FORECAST PAGE
# ============================================================

elif page == "Demand Forecast":

    page_heading(
        "Demand Forecasting",
        "Explore model-generated demand estimates across multiple forecast horizons.",
        "forecast"
    )

    horizon = st.selectbox(
        "Forecast Horizon",
        list(FORECAST_FILES.keys())
    )

    forecast_map = {
        "7 Days": forecast_7,
        "14 Days": forecast_14,
        "30 Days": forecast_30
    }

    forecast = forecast_map[horizon]

    if forecast.empty:

        show_missing_file(
            FORECAST_FILES[horizon]
        )

        st.stop()

    products = sorted(
        forecast["StockCode"].unique()
    )

    selected_product = st.selectbox(
        "Product Selection",
        ["All Products"] + products
    )

    if selected_product != "All Products":

        view = forecast[
            forecast["StockCode"] == selected_product
        ].copy()

        total = view["Predicted_Demand"].sum()

        average = view["Predicted_Demand"].mean()

        c1, c2, c3 = st.columns(3)

        with c1:

            kpi_card(
                "TOTAL FORECAST",
                format_number(total),
                selected_product,
                "forecast"
            )

        with c2:

            kpi_card(
                "AVERAGE DAILY",
                format_number(average),
                "Estimated demand per day",
                "analytics"
            )

        with c3:

            kpi_card(
                "FORECAST DAYS",
                len(view),
                "Selected forecast period",
                "calendar"
            )

        fig = px.line(
            view,
            x="Date",
            y="Predicted_Demand",
            markers=True,
            title=f"Demand Forecast — Product {selected_product}"
        )

        fig.update_traces(
            line=dict(
                color="#38BDF8",
                width=2.5
            )
        )

    else:

        view = forecast.copy()

        daily = (
            view.groupby("Date")[
                "Predicted_Demand"
            ]
            .sum()
            .reset_index()
        )

        c1, c2, c3 = st.columns(3)

        with c1:

            kpi_card(
                "TOTAL FORECAST",
                format_number(
                    view["Predicted_Demand"].sum()
                ),
                horizon,
                "forecast"
            )

        with c2:

            kpi_card(
                "AVERAGE DAILY DEMAND",
                format_number(
                    daily["Predicted_Demand"].mean()
                ),
                "All monitored products",
                "analytics"
            )

        with c3:

            kpi_card(
                "PRODUCTS",
                view["StockCode"].nunique(),
                "Included in forecast",
                "products"
            )

        fig = px.line(
            daily,
            x="Date",
            y="Predicted_Demand",
            markers=True,
            title=f"Total Demand Forecast — {horizon}"
        )

        fig.update_traces(
            line=dict(
                color="#38BDF8",
                width=2.5
            )
        )

    st.plotly_chart(
        apply_chart_theme(fig, 410),
        use_container_width=True
    )

    section_heading(
        "Forecast Records",
        "reports"
    )

    st.dataframe(
        view.sort_values("Date"),
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        view,
        "inventra_forecast.csv",
        "Download Forecast Data"
    )

    st.markdown(
        """
        <div class="info-panel">
            This forecast uses the experimental Direct Random Forest model.
            Forecasts are estimates and should not be interpreted as guaranteed
            future sales.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 9. INVENTORY INTELLIGENCE PAGE
# ============================================================

elif page == "Inventory Intelligence":

    page_heading(
        "Inventory Intelligence",
        "Monitor stock availability, safety-stock requirements and reorder thresholds.",
        "inventory"
    )

    if inventory.empty:

        show_missing_file(
            "inventory_recommendations.csv"
        )

        st.stop()

    required_columns = [
        "Current_Stock",
        "Safety_Stock",
        "Reorder_Point",
        "Inventory_Status"
    ]

    missing = [
        col for col in required_columns
        if col not in inventory.columns
    ]

    if missing:

        st.error(
            "Inventory dataset is missing required columns: "
            + ", ".join(missing)
        )

        st.stop()

    total_stock = inventory["Current_Stock"].sum()

    total_safety = inventory["Safety_Stock"].sum()

    total_reorder = inventory["Reorder_Point"].sum()

    high_risk = (
        inventory["Inventory_Status"] ==
        "HIGH STOCKOUT RISK"
    ).sum()

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        kpi_card(
            "CURRENT STOCK",
            format_number(total_stock),
            "Across selected products",
            "stock"
        )

    with c2:

        kpi_card(
            "SAFETY STOCK",
            format_number(total_safety),
            "Calculated inventory buffer",
            "target"
        )

    with c3:

        kpi_card(
            "REORDER POINT",
            format_number(total_reorder),
            "Combined product thresholds",
            "inventory"
        )

    with c4:

        kpi_card(
            "HIGH-RISK PRODUCTS",
            high_risk,
            "Require inventory attention",
            "risk",
            "#FB7185"
        )

    section_heading(
        "Inventory Status Distribution",
        "analytics"
    )

    status_data = inventory_status_counts(
        inventory
    )

    if not status_data.empty:

        fig = px.bar(
            status_data,
            x="Status",
            y="Products",
            color="Status",
            text_auto=True,
            title="Products by Inventory Classification",
            color_discrete_map={
                "HIGH STOCKOUT RISK": "#FB7185",
                "REORDER REQUIRED": "#FBBF24",
                "STOCK BELOW TARGET": "#60A5FA",
                "HEALTHY STOCK": "#34D399"
            }
        )

        st.plotly_chart(
            apply_chart_theme(fig, 350),
            use_container_width=True
        )

    section_heading(
        "Stock Versus Reorder Point",
        "stock"
    )

    if "Reorder_Point" in inventory.columns:

        stock_chart = inventory[
            ["StockCode", "Current_Stock", "Reorder_Point"]
        ].melt(
            id_vars="StockCode",
            var_name="Metric",
            value_name="Units"
        )

        fig = px.bar(
            stock_chart,
            x="StockCode",
            y="Units",
            color="Metric",
            barmode="group",
            title="Current Stock Compared with Reorder Point",
            color_discrete_map={
                "Current_Stock": "#38BDF8",
                "Reorder_Point": "#818CF8"
            }
        )

        st.plotly_chart(
            apply_chart_theme(fig, 420),
            use_container_width=True
        )

    section_heading(
        "Inventory Details",
        "reports"
    )

    st.dataframe(
        inventory,
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        inventory,
        "inventra_inventory_report.csv",
        "Download Inventory Report"
    )

    st.markdown(
        """
        <div class="warning-panel">
            Inventory quantities and supplier lead times are simulated demonstration
            inputs. Stockout-risk labels are rule-based estimates, not verified
            historical stockout events.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 10. REPLENISHMENT PAGE
# ============================================================

elif page == "Replenishment":

    page_heading(
        "Replenishment Planning",
        "Review suggested order quantities and inventory replenishment priorities.",
        "replenishment"
    )

    if inventory.empty:

        show_missing_file(
            "inventory_recommendations.csv"
        )

        st.stop()

    required_columns = [
        "StockCode",
        "Current_Stock",
        "Recommended_Order_Quantity",
        "Inventory_Status"
    ]

    missing = [
        col for col in required_columns
        if col not in inventory.columns
    ]

    if missing:

        st.error(
            "Missing required columns: "
            + ", ".join(missing)
        )

        st.stop()

    order_data = inventory.copy()

    order_data["Recommended_Order_Quantity"] = (
        order_data["Recommended_Order_Quantity"].clip(lower=0)
    )

    total_replenishment = (
        order_data["Recommended_Order_Quantity"].sum()
    )

    reorder_products = (
        order_data["Recommended_Order_Quantity"] > 0
    ).sum()

    high_risk = (
        order_data["Inventory_Status"] ==
        "HIGH STOCKOUT RISK"
    ).sum()

    c1, c2, c3 = st.columns(3)

    with c1:

        kpi_card(
            "TOTAL REPLENISHMENT",
            format_number(total_replenishment),
            "Suggested units to order",
            "replenishment"
        )

    with c2:

        kpi_card(
            "PRODUCTS TO REORDER",
            reorder_products,
            "Positive order quantity",
            "products"
        )

    with c3:

        kpi_card(
            "HIGH-RISK PRODUCTS",
            high_risk,
            "Priority inventory flags",
            "risk",
            "#FB7185"
        )

    section_heading(
        "Recommended Order Quantities",
        "analytics"
    )

    chart_data = order_data.sort_values(
        "Recommended_Order_Quantity",
        ascending=True
    )

    fig = px.bar(
        chart_data,
        x="Recommended_Order_Quantity",
        y="StockCode",
        orientation="h",
        text_auto=".1f",
        title="Suggested Replenishment by Product"
    )

    fig.update_traces(
        marker_color="#38BDF8"
    )

    st.plotly_chart(
        apply_chart_theme(fig, 520),
        use_container_width=True
    )

    section_heading(
        "Purchase Planning Table",
        "reports"
    )

    status_filter = st.multiselect(
        "Filter by inventory status",
        sorted(order_data["Inventory_Status"].dropna().unique()),
        default=sorted(order_data["Inventory_Status"].dropna().unique())
    )

    filtered = order_data[
        order_data["Inventory_Status"].isin(status_filter)
    ].copy()

    filtered = filtered.sort_values(
        "Recommended_Order_Quantity",
        ascending=False
    )

    columns = [
        "StockCode",
        "Current_Stock",
        "Lead_Time_Days",
        "Lead_Time_Demand",
        "Safety_Stock",
        "Reorder_Point",
        "Target_Stock",
        "Recommended_Order_Quantity",
        "Days_of_Cover",
        "Inventory_Status"
    ]

    available = [
        col for col in columns
        if col in filtered.columns
    ]

    st.dataframe(
        filtered[available],
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        filtered[available],
        "inventra_replenishment_plan.csv",
        "Download Replenishment Plan"
    )

    st.markdown(
        """
        <div class="info-panel">
            Recommended quantities are calculated from forecast demand,
            simulated stock levels, supplier lead times and the current
            inventory policy settings.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 11. PRODUCT ANALYTICS PAGE
# ============================================================

elif page == "Product Analytics":

    page_heading(
        "Product Analytics",
        "Investigate historical demand patterns and future product-level forecasts.",
        "analytics"
    )

    if history.empty:

        show_missing_file(
            "daily_product_demand.csv"
        )

        st.stop()

    if forecast_30.empty:

        show_missing_file(
            "direct_forecast_30_days.csv"
        )

        st.stop()

    products = sorted(
        history["StockCode"].dropna().astype(str).unique()
    )

    selected_product = st.selectbox(
        "Choose a product",
        products
    )

    product_history = history[
        history["StockCode"] == selected_product
    ].sort_values("Date")

    product_forecast = forecast_30[
        forecast_30["StockCode"] == selected_product
    ].sort_values("Date")

    historical_total = (
        product_history["Daily_Demand"].sum()
    )

    historical_average = (
        product_history["Daily_Demand"].mean()
    )

    forecast_total = (
        product_forecast["Predicted_Demand"].sum()
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        kpi_card(
            "HISTORICAL DEMAND",
            format_number(historical_total),
            "All recorded dates",
            "database"
        )

    with c2:

        kpi_card(
            "HISTORICAL DAILY AVERAGE",
            format_number(historical_average),
            "Recorded product-date rows",
            "analytics"
        )

    with c3:

        kpi_card(
            "30-DAY FORECAST",
            format_number(forecast_total),
            "Estimated future demand",
            "forecast"
        )

    section_heading(
        "Historical Demand Trend",
        "analytics"
    )

    fig = px.line(
        product_history,
        x="Date",
        y="Daily_Demand",
        title=f"Historical Demand — {selected_product}"
    )

    fig.update_traces(
        line=dict(
            color="#38BDF8",
            width=2
        )
    )

    st.plotly_chart(
        apply_chart_theme(fig, 370),
        use_container_width=True
    )

    section_heading(
        "Future Demand Projection",
        "forecast"
    )

    fig = px.line(
        product_forecast,
        x="Date",
        y="Predicted_Demand",
        markers=True,
        title=f"30-Day Projection — {selected_product}"
    )

    fig.update_traces(
        line=dict(
            color="#A78BFA",
            width=2.5
        ),
        marker=dict(size=7)
    )

    st.plotly_chart(
        apply_chart_theme(fig, 370),
        use_container_width=True
    )

    if not inventory.empty:

        product_inventory = inventory[
            inventory["StockCode"] == selected_product
        ]

        if not product_inventory.empty:

            section_heading(
                "Inventory Position",
                "stock"
            )

            st.dataframe(
                product_inventory,
                use_container_width=True,
                hide_index=True
            )

    st.markdown(
        """
        <div class="info-panel">
            Historical demand is based on recorded retail transactions.
            Missing product-date combinations were zero-filled during
            forecasting preparation. They should not automatically be
            interpreted as confirmed zero demand or store closures.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 12. DATA AND REPORTS PAGE
# ============================================================

elif page == "Data & Reports":

    page_heading(
        "Data and Reports",
        "Access the datasets, forecasting outputs and inventory reports used by INVENTRA.",
        "reports"
    )

    datasets = {

        "Historical Product Demand": (
            "daily_product_demand.csv",
            history
        ),

        "Selected Products": (
            "selected_products.csv",
            selected
        ),

        "7-Day Forecast": (
            "direct_forecast_7_days.csv",
            forecast_7
        ),

        "14-Day Forecast": (
            "direct_forecast_14_days.csv",
            forecast_14
        ),

        "30-Day Forecast": (
            "direct_forecast_30_days.csv",
            forecast_30
        ),

        "Inventory Recommendations": (
            "inventory_recommendations.csv",
            inventory
        )

    }

    for name, (filename, data) in datasets.items():

        with st.expander(name):

            if data.empty:

                st.warning(
                    "This dataset is unavailable."
                )

            else:

                first, second = st.columns(2)

                with first:

                    st.write(
                        f"Records: {len(data):,}"
                    )

                with second:

                    st.write(
                        f"Columns: {len(data.columns)}"
                    )

                st.dataframe(
                    data.head(100),
                    use_container_width=True,
                    hide_index=True
                )

                download_csv(
                    data,
                    filename,
                    f"Download {name}"
                )

    st.markdown("---")

    section_heading(
        "About INVENTRA",
        "logo"
    )

    st.markdown(
        """
        INVENTRA is an inventory and demand intelligence prototype
        built with Python, Pandas, Scikit-learn, Random Forest,
        Streamlit and Plotly.

        The platform combines:

        - Historical retail demand analysis.
        - Machine-learning demand forecasting.
        - Product-level analytics.
        - Inventory health calculations.
        - Replenishment recommendations.

        The forecasting model is experimental. The inventory inputs
        currently use simulated stock quantities and supplier lead times.
        """
    )

    st.markdown(
        """
        <div class="info-panel">
            Dataset: UCI Online Retail<br>
            Selected forecasting products: 20<br>
            Forecasting strategy: Direct Random Forest<br>
            Application interface: Streamlit<br>
            Visual analytics: Plotly
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 13. GLOBAL FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        <strong style="color:#A5B4C8;letter-spacing:1px;">
            INVENTRA
        </strong>
        <br>
        Inventory and Demand Intelligence Platform
        <br>
        Version 1.0 | Built with Python, Machine Learning and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)