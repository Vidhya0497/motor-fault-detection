"""
Reusable Streamlit design-system and navigation components.

This module is UI-only. It intentionally contains no prediction,
adaptation, storage writes, or experimental research calculations.
"""

from pathlib import Path
from typing import Iterable, Optional, Sequence

import pandas as pd
import streamlit as st

from src.auth import get_role, logout, require_role
from src.storage import initialize_storage


USER_PAGES = (
    ("Overview", "pages/01_Overview.py"),
    ("Run Detection", "pages/02_Run_Detection.py"),
    ("Detection History", "pages/03_Detection_History.py"),
)

ADMIN_PAGES = (
    ("Overview", "pages/01_Overview.py"),
    ("Motor Management", "pages/04_Motor_Management.py"),
    ("Healthy Reference Adaptation", "pages/05_Healthy_Reference_Adaptation.py"),
    ("Validation Results", "pages/06_Validation_Results.py"),
    ("System Information", "pages/07_System_Information.py"),
)

USER_ONLY_PAGES = {
    "pages/02_Run_Detection.py",
    "pages/03_Detection_History.py",
}

ADMIN_ONLY_PAGES = {
    "pages/04_Motor_Management.py",
    "pages/05_Healthy_Reference_Adaptation.py",
    "pages/06_Validation_Results.py",
    "pages/07_System_Information.py",
}

SHARED_PAGES = {
    "pages/01_Overview.py",
}


def get_role_navigation(role: Optional[str]) -> Sequence[tuple]:
    """Return the navigation items allowed for a role."""

    if role == "Admin":
        return ADMIN_PAGES
    if role == "User":
        return USER_PAGES
    return ()


def can_access_page(role: Optional[str], page_path: str) -> bool:
    """Return whether a role may open a direct page route."""

    if page_path in SHARED_PAGES:
        return role in ("User", "Admin")
    if page_path in USER_ONLY_PAGES:
        return role == "User"
    if page_path in ADMIN_ONLY_PAGES:
        return role == "Admin"
    return role in ("User", "Admin")


def inject_global_css() -> None:
    """Apply the shared Premium Light Industrial visual system."""

    st.markdown(
        """
        <style>
        :root {
            --navy-950: #0F1F3D;
            --navy-900: #172B4D;
            --navy-700: #334E68;
            --slate-600: #64748B;
            --slate-500: #94A3B8;
            --slate-300: #CBD5E1;
            --slate-200: #E2E8F0;
            --slate-100: #F1F5F9;
            --slate-50: #F8FAFC;
            --teal-700: #087E8B;
            --teal-600: #0E9AA8;
            --blue-600: #2563EB;
            --green-600: #16805A;
            --green-50: #ECFDF3;
            --red-600: #C43D4B;
            --red-50: #FEF2F2;
            --amber-600: #B7791F;
            --amber-50: #FFFBEB;
        }

        [data-testid="stSidebarNav"] {
            display: none;
        }

        .stApp {
            background: #FFFFFF;
        }

        .block-container {
            max-width: 1240px;
            padding-top: 1.65rem;
            padding-bottom: 3rem;
        }

        [data-testid="stSidebar"] {
            background: #F8FAFC;
            border-right: 1px solid #E2E8F0;
        }

        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.2rem;
        }

        .bi-sidebar-brand {
            color: #087E8B;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            margin-bottom: 0.15rem;
        }

        .bi-sidebar-caption {
            color: #64748B;
            font-size: 0.78rem;
            margin-bottom: 0.75rem;
        }

        .bi-section-header {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 1rem;
            padding: 0.15rem 0 1rem 0;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 1.25rem;
        }

        .bi-section-kicker {
            color: #087E8B;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 0.28rem;
        }

        .bi-section-title {
            color: #172B4D;
            font-size: 1.82rem;
            font-weight: 760;
            letter-spacing: -0.025em;
            line-height: 1.16;
        }

        .bi-section-description {
            color: #64748B;
            font-size: 0.91rem;
            max-width: 680px;
            margin-top: 0.45rem;
        }

        .bi-kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 0.15rem 0 1.2rem 0;
        }

        .bi-kpi-card {
            min-height: 118px;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.05rem;
            box-shadow: 0 5px 18px rgba(15, 31, 61, 0.035);
        }

        .bi-kpi-label {
            color: #64748B;
            font-size: 0.76rem;
            font-weight: 750;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }

        .bi-kpi-value {
            color: #172B4D;
            font-size: 1.72rem;
            font-weight: 780;
            line-height: 1.2;
            margin-top: 0.42rem;
        }

        .bi-kpi-note {
            color: #94A3B8;
            font-size: 0.78rem;
            margin-top: 0.35rem;
        }

        .bi-panel {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 5px 18px rgba(15, 31, 61, 0.035);
        }

        .bi-warning {
            display: flex;
            gap: 0.75rem;
            align-items: flex-start;
            background: #FFFBEB;
            border: 1px solid #F3DFC1;
            border-left: 4px solid #B7791F;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            color: #7C5B22;
        }

        .bi-warning strong {
            color: #694B16;
        }

        .bi-status {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 0.38rem 0.72rem;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.02em;
        }

        .bi-status-healthy {
            color: #16644A;
            background: #ECFDF3;
            border: 1px solid #BCEAD2;
        }

        .bi-status-fault {
            color: #A62F3B;
            background: #FEF2F2;
            border: 1px solid #FAC7CC;
        }

        .bi-status-neutral {
            color: #475569;
            background: #F1F5F9;
            border: 1px solid #CBD5E1;
        }

        .bi-chart-title {
            color: #334E68;
            font-size: 0.84rem;
            font-weight: 750;
            margin-bottom: 0.65rem;
        }

        .bi-login-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 2rem;
        }

        div.stButton > button {
            border-radius: 8px;
            min-height: 44px;
            font-weight: 700;
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            overflow: hidden;
        }

        @media (max-width: 900px) {
            .bi-kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        @media (max-width: 560px) {
            .bi-kpi-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_page_config(title: str) -> None:
    """Apply a consistent Streamlit page configuration."""

    st.set_page_config(
        page_title=f"Bearing Intelligence | {title}",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )


def require_page_role(
    required_role: Optional[str],
    page_path: str,
) -> bool:
    """Enforce role access for a page and stop unauthorized rendering."""

    role = get_role()

    if role is None:
        st.error("Authentication required. Please sign in from Overview.")
        st.stop()

    if required_role is not None and role != required_role:
        st.error("Access denied. This page requires an Admin role.")
        st.stop()

    if not can_access_page(role, page_path):
        st.error("Access denied for the current role.")
        st.stop()

    return True


def render_sidebar(current_page: str = "") -> None:
    """Render the role-aware branded sidebar and navigation."""

    initialize_storage()
    role = get_role()

    with st.sidebar:
        st.markdown(
            '<div class="bi-sidebar-brand">'
            'Bearing Intelligence'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="bi-sidebar-caption">'
            'Industrial condition monitoring'
            '</div>',
            unsafe_allow_html=True,
        )

        if role:
            st.caption(f"{role} workspace")

        st.divider()

        navigation = get_role_navigation(role)
        if navigation:
            labels = [item[0] for item in navigation]
            paths = [item[1] for item in navigation]
            default_index = 0

            for index, (_, path) in enumerate(navigation):
                if path == current_page:
                    default_index = index
                    break

            selected = st.radio(
                "Navigation",
                labels,
                index=default_index,
                label_visibility="collapsed",
            )

            selected_path = paths[labels.index(selected)]
            if selected_path != current_page:
                st.switch_page(selected_path)

        st.divider()

        if role:
            if st.button("Logout", use_container_width=True):
                logout()
                st.switch_page("Home.py")


def section_header(
    title: str,
    description: str,
    kicker: str = "Bearing Intelligence",
) -> None:
    """Render a consistent page section header."""

    st.markdown(
        f"""
        <div class="bi-section-header">
            <div>
                <div class="bi-section-kicker">{kicker}</div>
                <div class="bi-section-title">{title}</div>
                <div class="bi-section-description">{description}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_metric_cards(
    metrics: Iterable[dict],
) -> None:
    """Render custom professional KPI cards."""

    cards = list(metrics)
    html = ['<div class="bi-kpi-grid">']

    for metric in cards:
        label = str(metric.get("label", ""))
        value = str(metric.get("value", "—"))
        note = str(metric.get("note", "Awaiting live data"))
        html.append(
            '<div class="bi-kpi-card">'
            f'<div class="bi-kpi-label">{label}</div>'
            f'<div class="bi-kpi-value">{value}</div>'
            f'<div class="bi-kpi-note">{note}</div>'
            '</div>'
        )

    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def status_badge(status: Optional[str]) -> None:
    """Render a healthy, potential-fault, or neutral status badge."""

    normalized = str(status or "UNKNOWN").upper()
    if normalized in {"HEALTHY", "OK", "NORMAL"}:
        css_class = "bi-status-healthy"
        label = "HEALTHY"
    elif normalized in {"POTENTIAL FAULT", "FAULT", "FAULT DETECTED"}:
        css_class = "bi-status-fault"
        label = "POTENTIAL FAULT"
    else:
        css_class = "bi-status-neutral"
        label = normalized

    st.markdown(
        f'<span class="bi-status {css_class}">{label}</span>',
        unsafe_allow_html=True,
    )


def warning_panel(title: str, message: str) -> None:
    """Render a compact amber warning panel."""

    st.markdown(
        f"""
        <div class="bi-warning">
            <div>
                <strong>{title}</strong>
                <div>{message}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart_container(title: str, key: str = "chart") -> object:
    """Render a labeled chart panel and return its Streamlit container."""

    container = st.container(border=True)
    with container:
        st.markdown(
            f'<div class="bi-chart-title">{title}</div>',
            unsafe_allow_html=True,
        )
    return container


def data_table(
    frame: pd.DataFrame,
    *,
    empty_message: str = "No records are available.",
    height: Optional[int] = None,
) -> None:
    """Render a consistent table with an explicit empty state."""

    if frame is None or frame.empty:
        st.info(empty_message)
        return

    st.dataframe(
        frame,
        use_container_width=True,
        hide_index=True,
        height=height,
    )
