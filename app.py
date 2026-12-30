"""
Streamlit web interface for Plant Disease Detection.
Run with: streamlit run app.py
"""

from __future__ import annotations

import json
import re
import tempfile
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import ai_assistant
import config
import email_service
import i18n
import mobile_server

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _get_model_module():
    """Import model lazily so TensorFlow does not block the UI startup."""
    import model as model_module
    return model_module

# ---------------------------------------------------------------------------
# Page config & global styles
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    .main {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    }

    .block-container {
        padding-top: 3.8rem;
        padding-bottom: 2rem;
    }

    .hero-title {
        font-size: 2.6rem;
        font-weight: 700;
        background: linear-gradient(90deg, #56ab2f, #a8e063, #00d2ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }

    .hero-subtitle {
        color: #b8d4e3;
        font-size: 1.1rem;
        margin-bottom: 1.5rem;
    }

    .metric-card {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-3px);
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #a8e063;
    }

    .metric-label {
        color: #8ecae6;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .result-box {
        background: linear-gradient(135deg, rgba(86, 171, 47, 0.25), rgba(0, 210, 255, 0.15));
        border: 2px solid rgba(168, 224, 99, 0.5);
        border-radius: 20px;
        padding: 1.5rem;
        margin: 1rem 0;
    }

    .result-class {
        font-size: 1.8rem;
        font-weight: 700;
        color: #a8e063;
    }

    .result-confidence {
        font-size: 1.2rem;
        color: #00d2ff;
    }

    .healthy-badge {
        background: linear-gradient(90deg, #56ab2f, #a8e063);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }

    .disease-badge {
        background: linear-gradient(90deg, #e74c3c, #f39c12);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }

    .section-header {
        color: #a8e063;
        font-size: 1.4rem;
        font-weight: 600;
        border-left: 4px solid #56ab2f;
        padding-left: 0.8rem;
        margin: 1.5rem 0 1rem 0;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a2a3a 0%, #0f2027 100%);
    }

    div[data-testid="stSidebar"] .stRadio label {
        color: #e0f0ff !important;
        font-weight: 500;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,0.06);
        border-radius: 10px 10px 0 0;
        color: #b8d4e3;
        padding: 10px 20px;
    }

    .stTabs [aria-selected="true"] {
        background: rgba(168, 224, 99, 0.2) !important;
        color: #a8e063 !important;
    }

    /* Floating Chatbot Button (bottom-right) */
    .st-key-chatbot_fab {
        position: fixed !important;
        bottom: 24px !important;
        right: 24px !important;
        z-index: 9999 !important;
        width: auto !important;
    }

    .st-key-chatbot_fab button {
        width: 60px !important;
        height: 60px !important;
        min-height: 60px !important;
        border-radius: 50% !important;
        background: linear-gradient(135deg, #56ab2f, #00d2ff) !important;
        color: #ffffff !important;
        font-size: 1.5rem !important;
        border: 2px solid rgba(255, 255, 255, 0.25) !important;
        box-shadow: 0 8px 28px rgba(0, 210, 255, 0.35) !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }

    .st-key-chatbot_fab button:hover {
        transform: scale(1.08) !important;
        box-shadow: 0 10px 32px rgba(168, 224, 99, 0.5) !important;
    }

    /* Floating Chatbot Window */
    .st-key-chatbot_window {
        position: fixed !important;
        bottom: 96px !important;
        right: 24px !important;
        width: 390px !important;
        max-width: calc(100vw - 48px) !important;
        z-index: 9998 !important;
        background: linear-gradient(180deg, #162936 0%, #0f1e28 100%) !important;
        border: 1px solid rgba(168, 224, 99, 0.4) !important;
        border-radius: 18px !important;
        padding: 14px 16px !important;
        box-shadow: 0 16px 48px rgba(0, 0, 0, 0.6) !important;
    }

    .chatbot-header-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #a8e063;
        margin: 0;
        line-height: 1.2;
    }

    .chatbot-header-sub {
        font-size: 0.78rem;
        color: #8ecae6;
        margin: 0;
    }

    .st-key-chatbot_window [data-testid="InputInstructions"] {
        display: none !important;
    }

    /* Top-right language switcher alignment */
    .st-key-lang_selector_top {
        display: flex !important;
        justify-content: flex-end !important;
    }

    /* Animated AI Plant Character & Speech Bubble */
    @keyframes plantSway {
        0%, 100% { transform: rotate(-2deg) translateY(0px); }
        50% { transform: rotate(2.5deg) translateY(-4px); }
    }

    .plant-char-wrapper {
        display: flex;
        align-items: flex-start;
        gap: 1.2rem;
        margin: 1.2rem 0 1.5rem 0;
        flex-wrap: wrap;
    }

    .plant-char-avatar {
        flex: 0 0 130px;
        text-align: center;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(168, 224, 99, 0.35);
        border-radius: 20px;
        padding: 0.9rem 0.6rem 0.6rem 0.6rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    }

    .plant-char-svg {
        animation: plantSway 3.2s ease-in-out infinite;
        transform-origin: bottom center;
        display: inline-block;
    }

    .plant-char-name {
        color: #a8e063;
        font-weight: 700;
        font-size: 0.95rem;
        margin-top: 0.3rem;
    }

    .plant-char-role {
        color: #8ecae6;
        font-size: 0.75rem;
    }

    .plant-speech-bubble {
        flex: 1;
        min-width: 260px;
        position: relative;
        background: linear-gradient(135deg, rgba(22, 45, 58, 0.92), rgba(15, 32, 39, 0.95));
        border: 1.5px solid rgba(168, 224, 99, 0.45);
        border-radius: 18px;
        padding: 1.1rem 1.35rem;
        color: #e6f4f1;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28);
        line-height: 1.55;
    }

    .plant-speech-bubble::before {
        content: "";
        position: absolute;
        left: -10px;
        top: 28px;
        width: 0;
        height: 0;
        border-top: 10px solid transparent;
        border-bottom: 10px solid transparent;
        border-right: 10px solid rgba(168, 224, 99, 0.45);
    }

    .plant-speech-title {
        font-weight: 700;
        color: #a8e063;
        font-size: 1.05rem;
        margin-bottom: 0.5rem;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.05)",
    font=dict(color="#e0f0ff", family="Outfit"),
    margin=dict(l=40, r=20, t=50, b=40),
    xaxis=dict(gridcolor="rgba(255,255,255,0.1)", zerolinecolor="rgba(255,255,255,0.1)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.1)", zerolinecolor="rgba(255,255,255,0.1)"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#e0f0ff")),
)

_NESTED_LAYOUT_KEYS = frozenset({"xaxis", "yaxis", "legend", "font", "margin", "title"})


def _plotly_layout(**overrides: Any) -> dict:
    """Merge base Plotly styling with chart-specific options without duplicate kwargs."""
    layout = {**PLOTLY_LAYOUT}
    for key, value in overrides.items():
        if key in _NESTED_LAYOUT_KEYS and isinstance(value, dict) and isinstance(layout.get(key), dict):
            layout[key] = {**layout[key], **value}
        else:
            layout[key] = value
    return layout


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _current_lang() -> str:
    return st.session_state.get("lang", "fr")


def tr(key: str, **kwargs: Any) -> str:
    return i18n.t(key, lang=_current_lang(), **kwargs)


def render_top_language_bar() -> None:
    """Render a compact language selector pill at the top-right of the page."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "fr"

    _, col_lang = st.columns([4.5, 4.5])
    with col_lang:
        selected = st.segmented_control(
            "Language",
            options=list(i18n.LANGUAGE_OPTIONS.keys()),
            format_func=lambda code: i18n.LANGUAGE_OPTIONS[code],
            default=st.session_state["lang"],
            selection_mode="single",
            label_visibility="collapsed",
            key="lang_selector_top",
        )
        if selected and selected != st.session_state["lang"]:
            st.session_state["lang"] = selected
            msgs = st.session_state.get("chat_messages")
            if msgs and len(msgs) == 1 and msgs[0].get("role") == "assistant":
                st.session_state["chat_messages"] = [
                    {"role": "assistant", "content": i18n.t("chat_welcome", lang=selected)}
                ]
            st.rerun()


def format_class_name(class_name: str) -> Tuple[str, str, str]:
    """Return (display_name, plant, disease_or_status)."""
    parts = class_name.split("___")
    plant = parts[0].replace("_", " ").replace(",", ",")
    if len(parts) > 1 and parts[1]:
        disease = parts[1].replace("_", " ")
        display = f"{plant} — {disease}"
        status = "healthy" if "healthy" in parts[1].lower() else "disease"
    else:
        disease = "Healthy"
        display = f"{plant} — Healthy"
        status = "healthy"
    return display, plant, disease


def confidence_color(confidence: float) -> str:
    if confidence >= 0.9:
        return "#56ab2f"
    if confidence >= 0.7:
        return "#f39c12"
    return "#e74c3c"


@st.cache_data(show_spinner=False)
def list_dataset_classes() -> List[str]:
    if not config.DATA_DIR.exists():
        return []
    return sorted(
        d.name for d in config.DATA_DIR.iterdir()
        if d.is_dir() and any(
            f.suffix.lower() in VALID_EXTENSIONS for f in d.iterdir()
        )
    )


@st.cache_data(show_spinner=False)
def list_images_in_class(class_name: str) -> List[str]:
    class_dir = config.DATA_DIR / class_name
    if not class_dir.is_dir():
        return []
    return sorted(
        str(p) for p in class_dir.iterdir()
        if p.suffix.lower() in VALID_EXTENSIONS
    )


@st.cache_resource(show_spinner="Chargement du modèle…")
def load_model_resources() -> bool:
    _get_model_module()._load_resources()
    return True


@st.cache_data(show_spinner=False)
def load_training_history() -> Optional[Dict[str, Any]]:
    if not config.HISTORY_PATH.exists():
        return None
    with open(config.HISTORY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_class_names() -> List[str]:
    if config.CLASS_NAMES_PATH.exists():
        with open(config.CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@st.cache_data(show_spinner=False)
def parse_classification_report() -> Optional[pd.DataFrame]:
    if not config.CLASSIFICATION_REPORT_PATH.exists():
        return None
    text = config.CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("===")]
    data_lines = [
        line for line in lines
        if not line.strip().startswith(("accuracy", "macro avg", "weighted avg"))
        and not re.match(r"^\s*precision\s+recall\s+f1-score\s+support\s*$", line)
    ]
    if not data_lines:
        return None
    df = pd.read_csv(
        StringIO("\n".join(data_lines)),
        sep=r"\s{2,}",
        engine="python",
        header=None,
        names=["class", "precision", "recall", "f1-score", "support"],
    )
    df["class"] = df["class"].str.strip()
    return df


def extract_test_accuracy() -> Optional[float]:
    if not config.CLASSIFICATION_REPORT_PATH.exists():
        return None
    text = config.CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8")
    match = re.search(r"accuracy\s+([\d.]+)", text)
    return float(match.group(1)) if match else None


def run_prediction(image_path: str) -> Dict[str, Any]:
    load_model_resources()
    return _get_model_module().predict_single(image_path, show=False)


def build_top3_chart(top3: List[Dict[str, Any]]) -> go.Figure:
    labels = [format_class_name(item["class"])[0] for item in top3]
    values = [item["confidence"] * 100 for item in top3]
    colors = ["#56ab2f", "#00d2ff", "#f39c12"]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(color=colors, line=dict(color="white", width=1)),
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
    ))
    fig.update_layout(**_plotly_layout(
        title=dict(text=tr("top3_title"), font=dict(size=18, color="#a8e063")),
        xaxis_title=tr("confidence_axis"),
        xaxis=dict(range=[0, 110]),
        height=280,
    ))
    return fig


def build_training_chart(history: Dict[str, Any], metric: str) -> go.Figure:
    epochs = list(range(1, len(history[metric]) + 1))
    transition = history.get("phase_transition_epoch")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=epochs, y=history[metric],
        mode="lines+markers", name=f"Train {metric}",
        line=dict(color="#00d2ff", width=2),
        marker=dict(size=5),
    ))
    val_key = f"val_{metric}"
    fig.add_trace(go.Scatter(
        x=epochs, y=history[val_key],
        mode="lines+markers", name=f"Val {metric}",
        line=dict(color="#a8e063", width=2),
        marker=dict(size=5),
    ))

    if transition and 0 < transition < len(epochs):
        fig.add_vline(
            x=transition, line_dash="dash", line_color="#f39c12",
            annotation_text="Phase 2 (Fine-tuning)",
            annotation_font_color="#f39c12",
        )

    y_title = "Accuracy" if "accuracy" in metric else "Loss"
    fig.update_layout(**_plotly_layout(
        title=dict(text=tr("chart_curves_prefix", metric=y_title), font=dict(size=18, color="#a8e063")),
        xaxis_title=tr("chart_epoch"),
        yaxis_title=y_title,
        height=400,
        hovermode="x unified",
    ))
    return fig


def _store_last_prediction(result: Dict[str, Any], image_name: str) -> None:
    display, plant, disease = format_class_name(result["class"])
    st.session_state["last_prediction"] = {
        "class": result["class"],
        "display": display,
        "plant": plant,
        "disease": disease,
        "confidence_pct": result["confidence_pct"],
        "top3": result["top3"],
        "image_name": image_name,
    }


def _maybe_send_analysis_email(
    result: Dict[str, Any],
    image_source: Any,
    image_name: str,
) -> None:
    """Send the analysis report by email if the user enabled notifications."""
    if not st.session_state.get("email_enabled", False):
        return

    recipient = (st.session_state.get("user_email") or "").strip()
    if not recipient:
        st.warning(tr("email_missing_addr"))
        return

    if not email_service.is_valid_email(recipient):
        st.warning(tr("email_invalid_addr", email=recipient))
        return

    display, plant, disease = format_class_name(result["class"])
    is_healthy = "healthy" in result["class"].lower()
    top3_formatted = [
        {
            "class": item["class"],
            "display": format_class_name(item["class"])[0],
            "confidence": item["confidence"],
        }
        for item in result["top3"]
    ]

    pil_image: Optional[Image.Image] = None
    if isinstance(image_source, Image.Image):
        pil_image = image_source
    elif isinstance(image_source, (str, Path)):
        try:
            pil_image = Image.open(image_source).convert("RGB")
        except Exception:
            pil_image = None

    with st.spinner(tr("email_sending", email=recipient)):
        try:
            email_service.send_analysis_email(
                recipient_email=recipient,
                display_name=display,
                plant=plant,
                disease=disease,
                confidence_pct=result["confidence_pct"],
                is_healthy=is_healthy,
                top3_formatted=top3_formatted,
                image_name=image_name,
                image=pil_image,
                sender_email=config.GMAIL_SENDER_EMAIL,
            )
            st.success(tr("email_sent_ok", email=recipient))
        except Exception as exc:
            st.error(tr("email_sent_err", err=exc))


def _plant_mascot_svg(is_healthy: bool) -> str:
    """Return a cute inline SVG plant character matching the diagnosis state."""
    if is_healthy:
        leaf_main = "#56ab2f"
        leaf_light = "#a8e063"
        mouth = '<path d="M46 66 Q55 75 64 66" stroke="#1b3a24" stroke-width="2.8" fill="none" stroke-linecap="round"/>'
        extra = (
            '<circle cx="24" cy="24" r="3" fill="#ffe066"/>'
            '<circle cx="88" cy="20" r="2.5" fill="#00d2ff"/>'
            '<circle cx="92" cy="36" r="2" fill="#a8e063"/>'
        )
    else:
        leaf_main = "#d4a017"
        leaf_light = "#7cb342"
        mouth = '<path d="M47 70 Q55 64 63 70" stroke="#1b3a24" stroke-width="2.6" fill="none" stroke-linecap="round"/>'
        extra = (
            '<rect x="70" y="26" width="16" height="8" rx="3" fill="#ffffff" stroke="#e74c3c" stroke-width="1.5" transform="rotate(-20 78 30)"/>'
            '<line x1="78" y1="27" x2="78" y2="33" stroke="#e74c3c" stroke-width="1.8" transform="rotate(-20 78 30)"/>'
            '<line x1="75" y1="30" x2="81" y2="30" stroke="#e74c3c" stroke-width="1.8" transform="rotate(-20 78 30)"/>'
        )

    return (
        '<svg class="plant-char-svg" width="96" height="106" viewBox="0 0 110 120" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M55 72 Q54 55 55 40" stroke="#3b7a2a" stroke-width="5" fill="none" stroke-linecap="round"/>'
        f'<path d="M55 52 C32 48, 18 32, 24 20 C38 18, 52 32, 55 52 Z" fill="{leaf_main}" stroke="#2d5a1e" stroke-width="1.5"/>'
        f'<path d="M55 46 C76 42, 92 26, 86 14 C72 14, 58 28, 55 46 Z" fill="{leaf_light}" stroke="#2d5a1e" stroke-width="1.5"/>'
        '<path d="M55 42 C46 24, 52 10, 58 10 C64 14, 62 28, 55 42 Z" fill="#a8e063" stroke="#2d5a1e" stroke-width="1.5"/>'
        f'{extra}'
        '<path d="M28 74 L82 74 L75 112 Q74 116 70 116 L40 116 Q36 116 35 112 Z" fill="#d97742" stroke="#9c4a1f" stroke-width="2"/>'
        '<rect x="24" y="68" width="62" height="10" rx="5" fill="#e88d5a" stroke="#9c4a1f" stroke-width="2"/>'
        '<circle cx="44" cy="91" r="3.5" fill="#1b3a24"/>'
        '<circle cx="66" cy="91" r="3.5" fill="#1b3a24"/>'
        '<circle cx="45.2" cy="89.8" r="1.2" fill="#ffffff"/>'
        '<circle cx="67.2" cy="89.8" r="1.2" fill="#ffffff"/>'
        '<ellipse cx="37" cy="96" rx="4" ry="2.2" fill="#f48fb1" opacity="0.65"/>'
        '<ellipse cx="73" cy="96" rx="4" ry="2.2" fill="#f48fb1" opacity="0.65"/>'
        f'<g transform="translate(0, 32)">{mouth}</g>'
        '</svg>'
    )


@st.cache_data(show_spinner=False)
def _cached_plant_advice(
    plant: str,
    disease: str,
    confidence_rounded: float,
    is_healthy: bool,
    lang: str,
) -> str:
    return ai_assistant.generate_plant_treatment_advice(
        plant=plant,
        disease=disease,
        confidence_pct=confidence_rounded,
        is_healthy=is_healthy,
        lang=lang,
    )


def render_plant_doctor_character(result: Dict[str, Any]) -> None:
    """Display the animated AI plant mascot speaking personalized care/treatment advice."""
    _, plant, disease = format_class_name(result["class"])
    conf = result["confidence_pct"]
    is_healthy = "healthy" in result["class"].lower()
    lang = _current_lang()

    status_title = (
        tr("nabi_title_healthy", plant=plant)
        if is_healthy
        else tr("nabi_title_sick", plant=plant, disease=disease)
    )

    with st.spinner(tr("nabi_spinner")):
        try:
            advice_md = _cached_plant_advice(plant, disease, round(conf, 2), is_healthy, lang)
        except Exception as exc:
            advice_md = tr("nabi_error", err=exc)

    col_char, col_bubble = st.columns([1, 4])
    with col_char:
        role_label = tr("nabi_role_healthy") if is_healthy else tr("nabi_role_sick")
        avatar_html = (
            '<div class="plant-char-avatar" style="width:100%;">'
            f'{_plant_mascot_svg(is_healthy)}'
            f'<div class="plant-char-name">{tr("nabi_name")}</div>'
            f'<div class="plant-char-role">{role_label}</div>'
            '</div>'
        )
        st.markdown(avatar_html, unsafe_allow_html=True)
    with col_bubble:
        st.markdown(
            f'<div class="plant-speech-bubble"><div class="plant-speech-title">{status_title}</div></div>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.markdown(advice_md)


def render_prediction_result(result: Dict[str, Any], image_source: Any, caption: str = "") -> None:
    display, plant, disease = format_class_name(result["class"])
    conf = result["confidence_pct"]
    is_healthy = "healthy" in result["class"].lower()
    badge_class = "healthy-badge" if is_healthy else "disease-badge"
    badge_text = tr("badge_healthy") if is_healthy else tr("badge_disease")

    col_img, col_result = st.columns([1, 1])

    with col_img:
        st.image(image_source, caption=caption or tr("analyzed_image_caption"), use_container_width=True)

    with col_result:
        st.markdown(f"""
        <div class="result-box">
            <div style="margin-bottom:0.5rem;"><span class="{badge_class}">{badge_text}</span></div>
            <div class="result-class">{display}</div>
            <div class="result-confidence">{tr("confidence_label")} : {conf:.2%}</div>
            <div style="color:#8ecae6; margin-top:0.8rem;">
                🌱 <b>{tr("plant_label")}</b> : {plant}<br>
                🔬 <b>{tr("status_label")}</b> : {disease}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.plotly_chart(build_top3_chart(result["top3"]), use_container_width=True)

        with st.expander(tr("prob_details")):
            for rank, item in enumerate(result["top3"], start=1):
                pct = item["confidence"]
                st.progress(pct, text=f"{rank}. {format_class_name(item['class'])[0]} — {pct:.2%}")

    st.markdown(f'<p class="section-header">{tr("nabi_section")}</p>', unsafe_allow_html=True)
    render_plant_doctor_character(result)


def render_metric_cards() -> None:
    history = load_training_history()
    test_acc = extract_test_accuracy()
    class_names = load_class_names()
    num_classes = len(class_names)

    best_val_acc = None
    final_train_loss = None
    if history:
        if history.get("val_accuracy"):
            best_val_acc = max(history["val_accuracy"])
        if history.get("loss"):
            final_train_loss = history["loss"][-1]

    cols = st.columns(4)
    metrics = [
        (tr("metric_test_acc"), f"{test_acc:.1%}" if test_acc else "N/A", "#a8e063"),
        (tr("metric_val_acc"), f"{best_val_acc:.1%}" if best_val_acc else "N/A", "#00d2ff"),
        (tr("metric_loss"), f"{final_train_loss:.4f}" if final_train_loss else "N/A", "#f39c12"),
        (tr("metric_classes"), str(num_classes), "#e056fd"),
    ]
    for col, (label, value, color) in zip(cols, metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value" style="color:{color};">{value}</div>
            </div>
            """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def page_home() -> None:
    st.markdown(f'<p class="hero-title">{tr("hero_title")}</p>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="hero-subtitle">{tr("hero_subtitle")}</p>',
        unsafe_allow_html=True,
    )

    render_metric_cards()

    st.markdown(f'<p class="section-header">{tr("about_model")}</p>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.info(tr("about_model_body"))
    with col2:
        classes = load_class_names()
        if classes:
            plants = sorted({c.split("___")[0].replace("_", " ") for c in classes})
            st.success(f"**{tr('covered_plants')}** : {', '.join(plants)}")
            st.caption(tr("detectable_classes", n=len(classes)))

    if config.MODEL_PATH.exists():
        st.success(tr("model_loaded", name=config.MODEL_PATH.name))
    else:
        st.error(tr("model_missing"))


def page_predict() -> None:
    st.markdown(f'<p class="section-header">{tr("predict_header")}</p>', unsafe_allow_html=True)

    tab_upload, tab_dataset = st.tabs([tr("tab_upload"), tr("tab_dataset")])

    with tab_upload:
        uploaded = st.file_uploader(
            tr("uploader_label"),
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help=tr("uploader_help"),
        )
        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption=uploaded.name, width=300)

            if st.button(tr("btn_analyze"), type="primary", use_container_width=True):
                with st.spinner(tr("spinner_analyzing")):
                    with tempfile.NamedTemporaryFile(
                        suffix=Path(uploaded.name).suffix, delete=False
                    ) as tmp:
                        image.save(tmp.name)
                        result = run_prediction(tmp.name)
                    Path(tmp.name).unlink(missing_ok=True)
                _store_last_prediction(result, uploaded.name)
                render_prediction_result(result, image, caption=uploaded.name)
                _maybe_send_analysis_email(result, image, uploaded.name)

    with tab_dataset:
        classes = list_dataset_classes()
        if not classes:
            st.warning(tr("no_dataset_images"))
            return

        col_sel, col_info = st.columns([2, 1])
        with col_sel:
            selected_class = st.selectbox(
                tr("select_class"),
                classes,
                format_func=lambda c: format_class_name(c)[0],
            )
        with col_info:
            images = list_images_in_class(selected_class)
            st.metric(tr("available_images"), len(images))

        if not images:
            st.warning(tr("empty_class"))
            return

        sample_size = min(12, len(images))
        st.caption(tr("preview_caption", sample=sample_size, total=len(images)))

        cols = st.columns(4)
        for idx, img_path in enumerate(images[:sample_size]):
            with cols[idx % 4]:
                st.image(img_path, caption=Path(img_path).name[:20] + "…", use_container_width=True)

        selected_image = st.selectbox(
            tr("select_image"),
            images,
            format_func=lambda p: Path(p).name,
        )

        if st.button(tr("btn_predict_selected"), type="primary", use_container_width=True):
            with st.spinner(tr("spinner_predicting")):
                result = run_prediction(selected_image)
            _store_last_prediction(result, Path(selected_image).name)
            true_label = format_class_name(selected_class)[0]
            pred_label = format_class_name(result["class"])[0]
            is_correct = result["class"] == selected_class

            if is_correct:
                st.success(tr("pred_correct", pred=pred_label))
            else:
                st.warning(tr("pred_mismatch", true=true_label, pred=pred_label))

            render_prediction_result(
                result,
                selected_image,
                caption=tr("true_class_caption", label=true_label),
            )
            _maybe_send_analysis_email(result, selected_image, Path(selected_image).name)


@st.fragment(run_every=2)
def _render_live_mobile_result() -> None:
    """Auto-polling panel showing the latest photo & diagnosis sent from the phone."""
    scan = mobile_server.load_latest_scan()
    if not scan:
        st.info(tr("mobile_waiting"))
        return

    st.success(tr("mobile_received", ts=scan.get("timestamp", "")))

    result = {
        "class": scan["class"],
        "confidence_pct": scan["confidence_pct"],
        "top3": scan["top3"],
    }
    image_path = scan.get("image_path", "")
    image_name = scan.get("image_name", "mobile_leaf.jpg")

    _store_last_prediction(result, image_name)

    if Path(image_path).exists():
        render_prediction_result(result, image_path, caption=f"📱 {image_name}")
    else:
        st.warning(f"Image introuvable : `{image_path}`")

    # Auto-send email once per unique mobile scan if notifications are enabled
    scan_id = scan.get("scan_id")
    if scan_id and st.session_state.get("last_emailed_mobile_scan_id") != scan_id:
        if st.session_state.get("email_enabled", False):
            st.session_state["last_emailed_mobile_scan_id"] = scan_id
            _maybe_send_analysis_email(result, image_path, image_name)


def page_mobile_scanner() -> None:
    st.markdown(f'<p class="section-header">{tr("mobile_header")}</p>', unsafe_allow_html=True)

    mobile_url = mobile_server.ensure_mobile_server_running()
    qr_png = mobile_server.generate_qr_png_bytes(mobile_url)

    col_qr, col_guide = st.columns([1.1, 2])
    with col_qr:
        st.image(qr_png, caption=tr("mobile_qr_title"), width=240)
    with col_guide:
        st.success(f"{tr('mobile_server_active')} : `{mobile_url}`")
        st.markdown(tr("mobile_steps"))
        st.caption(tr("mobile_firewall_tip", port=config.MOBILE_SERVER_PORT))

    st.markdown(f'<p class="section-header">{tr("mobile_live_header")}</p>', unsafe_allow_html=True)
    _render_live_mobile_result()


def page_performance() -> None:
    st.markdown(f'<p class="section-header">{tr("perf_header")}</p>', unsafe_allow_html=True)

    history = load_training_history()

    if history:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(build_training_chart(history, "loss"), use_container_width=True)
        with col2:
            st.plotly_chart(build_training_chart(history, "accuracy"), use_container_width=True)

        transition = history.get("phase_transition_epoch")
        if transition:
            st.caption(tr("perf_transition", epoch=transition))
    else:
        st.warning(tr("perf_no_history"))

    st.markdown(f'<p class="section-header">{tr("perf_cm_header")}</p>', unsafe_allow_html=True)
    if config.CONFUSION_MATRIX_PATH.exists():
        st.image(str(config.CONFUSION_MATRIX_PATH), use_container_width=True)
    else:
        st.warning(tr("perf_no_cm"))

    st.markdown(f'<p class="section-header">{tr("perf_report_header")}</p>', unsafe_allow_html=True)
    report_df = parse_classification_report()
    if report_df is not None:
        st.dataframe(
            report_df.style.background_gradient(
                subset=["precision", "recall", "f1-score"],
                cmap="Greens",
            ).format({"precision": "{:.2%}", "recall": "{:.2%}", "f1-score": "{:.2%}"}),
            use_container_width=True,
            hide_index=True,
        )

        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="Precision",
            x=report_df["class"].apply(lambda c: format_class_name(c)[0]),
            y=report_df["precision"],
            marker_color="#00d2ff",
        ))
        fig.add_trace(go.Bar(
            name="Recall",
            x=report_df["class"].apply(lambda c: format_class_name(c)[0]),
            y=report_df["recall"],
            marker_color="#a8e063",
        ))
        fig.add_trace(go.Bar(
            name="F1-Score",
            x=report_df["class"].apply(lambda c: format_class_name(c)[0]),
            y=report_df["f1-score"],
            marker_color="#f39c12",
        ))
        fig.update_layout(**_plotly_layout(
            title=tr("perf_metrics_chart"),
            barmode="group",
            height=450,
            xaxis_tickangle=-45,
        ))
        st.plotly_chart(fig, use_container_width=True)
    else:
        if config.CLASSIFICATION_REPORT_PATH.exists():
            st.text(config.CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8"))
        else:
            st.warning(tr("perf_no_report"))

    st.markdown(f'<p class="section-header">{tr("perf_errors_header")}</p>', unsafe_allow_html=True)
    if config.MISCLASSIFIED_PLOT_PATH.exists():
        st.image(str(config.MISCLASSIFIED_PLOT_PATH), use_container_width=True)
    else:
        st.info(tr("perf_no_errors"))

    st.markdown(f'<p class="section-header">{tr("perf_curves_header")}</p>', unsafe_allow_html=True)
    if config.TRAINING_PLOT_PATH.exists():
        st.image(str(config.TRAINING_PLOT_PATH), use_container_width=True)


def render_floating_chatbot() -> None:
    """Render a floating chatbot icon on the bottom-right that opens a chat popup."""
    if "chat_open" not in st.session_state:
        st.session_state["chat_open"] = False

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = [
            {"role": "assistant", "content": tr("chat_welcome")}
        ]

    # Floating toggle button (bottom-right)
    with st.container(key="chatbot_fab"):
        fab_label = "✕" if st.session_state["chat_open"] else "💬"
        if st.button(fab_label, key="chatbot_fab_btn", help=tr("chat_fab_help")):
            st.session_state["chat_open"] = not st.session_state["chat_open"]
            st.rerun()

    if not st.session_state["chat_open"]:
        return

    # Floating chat popup window
    with st.container(key="chatbot_window"):
        hdr_left, hdr_clear, hdr_close = st.columns([6, 1.2, 1.2])
        with hdr_left:
            st.markdown(
                f'<p class="chatbot-header-title">🌿 PhytoBot</p>'
                f'<p class="chatbot-header-sub">{tr("chat_sub")}</p>',
                unsafe_allow_html=True,
            )
        with hdr_clear:
            if st.button("🗑️", key="chatbot_clear_btn", help=tr("chat_clear_help")):
                st.session_state["chat_messages"] = [
                    {"role": "assistant", "content": tr("chat_welcome")}
                ]
                st.rerun()
        with hdr_close:
            if st.button("✕", key="chatbot_close_btn", help=tr("chat_close_help")):
                st.session_state["chat_open"] = False
                st.rerun()

        last_pred = st.session_state.get("last_prediction")
        if last_pred:
            st.caption(tr("chat_context", display=last_pred["display"], conf=f"{last_pred['confidence_pct']:.1%}"))

        with st.container(height=320, autoscroll=True):
            for msg in st.session_state["chat_messages"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        with st.form("phytobot_chat_form", clear_on_submit=True, border=False):
            col_in, col_send = st.columns([5, 1.2])
            with col_in:
                user_prompt = st.text_input(
                    "Message",
                    placeholder=tr("chat_placeholder"),
                    label_visibility="collapsed",
                )
            with col_send:
                submitted = st.form_submit_button("➤", type="primary", use_container_width=True)

        if submitted and user_prompt.strip():
            clean_prompt = user_prompt.strip()
            st.session_state["chat_messages"].append({"role": "user", "content": clean_prompt})
            try:
                reply = ai_assistant.ask_groq(
                    messages=st.session_state["chat_messages"],
                    class_names=load_class_names(),
                    last_prediction=last_pred,
                    lang=_current_lang(),
                )
                st.session_state["chat_messages"].append({"role": "assistant", "content": reply})
            except Exception as exc:
                st.session_state["chat_messages"].append(
                    {"role": "assistant", "content": f"❌ Erreur : {exc}"}
                )
            st.rerun()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    render_top_language_bar()

    nav_keys = ["home", "predict", "mobile", "perf"]
    nav_labels = {
        "home": tr("nav_home"),
        "predict": tr("nav_predict"),
        "mobile": tr("nav_mobile"),
        "perf": tr("nav_perf"),
    }

    with st.sidebar:
        st.markdown(f"## {tr('nav_title')}")
        page = st.radio(
            "Menu",
            nav_keys,
            format_func=lambda k: nav_labels[k],
            label_visibility="collapsed",
        )
        st.divider()

        st.markdown(f"### {tr('email_section')}")
        email_enabled = st.toggle(
            tr("email_toggle"),
            value=False,
            key="email_enabled",
            help=tr("email_toggle_help"),
        )
        if email_enabled:
            st.text_input(
                tr("email_input_label"),
                placeholder=tr("email_input_placeholder"),
                key="user_email",
            )

        st.divider()
        st.markdown(f"**{tr('sidebar_project')}**")
        st.caption("EfficientNetB0 · PlantVillage")
        if st.button(tr("reload_model")):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()

    if page == "home":
        page_home()
    elif page == "predict":
        page_predict()
    elif page == "mobile":
        page_mobile_scanner()
    else:
        page_performance()

    render_floating_chatbot()


main()
