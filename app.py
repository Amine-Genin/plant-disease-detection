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

import config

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
        padding-top: 1.5rem;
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
        title=dict(text="Top 3 Prédictions", font=dict(size=18, color="#a8e063")),
        xaxis_title="Confiance (%)",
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
        title=dict(text=f"Courbes de {y_title}", font=dict(size=18, color="#a8e063")),
        xaxis_title="Époque",
        yaxis_title=y_title,
        height=400,
        hovermode="x unified",
    ))
    return fig


def render_prediction_result(result: Dict[str, Any], image_source: Any, caption: str = "") -> None:
    display, plant, disease = format_class_name(result["class"])
    conf = result["confidence_pct"]
    is_healthy = "healthy" in result["class"].lower()
    badge_class = "healthy-badge" if is_healthy else "disease-badge"
    badge_text = "✅ Plante saine" if is_healthy else "⚠️ Maladie détectée"

    col_img, col_result = st.columns([1, 1])

    with col_img:
        st.image(image_source, caption=caption or "Image analysée", use_container_width=True)

    with col_result:
        st.markdown(f"""
        <div class="result-box">
            <div style="margin-bottom:0.5rem;"><span class="{badge_class}">{badge_text}</span></div>
            <div class="result-class">{display}</div>
            <div class="result-confidence">Confiance : {conf:.2%}</div>
            <div style="color:#8ecae6; margin-top:0.8rem;">
                🌱 <b>Plante</b> : {plant}<br>
                🔬 <b>État</b> : {disease}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.plotly_chart(build_top3_chart(result["top3"]), use_container_width=True)

        with st.expander("Détail des probabilités"):
            for rank, item in enumerate(result["top3"], start=1):
                pct = item["confidence"]
                st.progress(pct, text=f"{rank}. {format_class_name(item['class'])[0]} — {pct:.2%}")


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
        ("🎯 Test Accuracy", f"{test_acc:.1%}" if test_acc else "N/A", "#a8e063"),
        ("📈 Best Val Acc.", f"{best_val_acc:.1%}" if best_val_acc else "N/A", "#00d2ff"),
        ("📉 Final Loss", f"{final_train_loss:.4f}" if final_train_loss else "N/A", "#f39c12"),
        ("🏷️ Classes", str(num_classes), "#e056fd"),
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
    st.markdown('<p class="hero-title">🌿 Plant Disease Detection</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">Détection intelligente de maladies végétales — EfficientNetB0 + Transfer Learning</p>',
        unsafe_allow_html=True,
    )

    render_metric_cards()

    st.markdown('<p class="section-header">À propos du modèle</p>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.info("""
        **Architecture** : EfficientNetB0 (ImageNet)  
        **Entraînement** : 2 phases (gel → fine-tuning)  
        **Dataset** : PlantVillage (15 classes)  
        **Taille image** : 224 × 224 px
        """)
    with col2:
        classes = load_class_names()
        if classes:
            plants = sorted({c.split("___")[0].replace("_", " ") for c in classes})
            st.success(f"**Plantes couvertes** : {', '.join(plants)}")
            st.caption(f"{len(classes)} classes de maladies détectables")

    if config.MODEL_PATH.exists():
        st.success(f"✅ Modèle chargé : `{config.MODEL_PATH.name}`")
    else:
        st.error("❌ Modèle introuvable. Lancez d'abord `python main.py train`.")


def page_predict() -> None:
    st.markdown('<p class="section-header">🔮 Prédiction sur une image</p>', unsafe_allow_html=True)

    tab_upload, tab_dataset = st.tabs(["📤 Upload d'image", "🖼️ Images du dataset"])

    with tab_upload:
        uploaded = st.file_uploader(
            "Choisissez une image de feuille",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Formats acceptés : JPG, PNG, BMP, WEBP",
        )
        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption=uploaded.name, width=300)

            if st.button("🔍 Analyser l'image", type="primary", use_container_width=True):
                with st.spinner("Analyse en cours…"):
                    with tempfile.NamedTemporaryFile(
                        suffix=Path(uploaded.name).suffix, delete=False
                    ) as tmp:
                        image.save(tmp.name)
                        result = run_prediction(tmp.name)
                    Path(tmp.name).unlink(missing_ok=True)
                render_prediction_result(result, image, caption=uploaded.name)

    with tab_dataset:
        classes = list_dataset_classes()
        if not classes:
            st.warning("Aucune image trouvée dans `data/PlantVillage/`.")
            return

        col_sel, col_info = st.columns([2, 1])
        with col_sel:
            selected_class = st.selectbox(
                "Choisir une classe",
                classes,
                format_func=lambda c: format_class_name(c)[0],
            )
        with col_info:
            images = list_images_in_class(selected_class)
            st.metric("Images disponibles", len(images))

        if not images:
            st.warning("Cette classe ne contient pas d'images.")
            return

        sample_size = min(12, len(images))
        st.caption(f"Aperçu de {sample_size} images (sur {len(images)})")

        cols = st.columns(4)
        for idx, img_path in enumerate(images[:sample_size]):
            with cols[idx % 4]:
                st.image(img_path, caption=Path(img_path).name[:20] + "…", use_container_width=True)

        selected_image = st.selectbox(
            "Sélectionner une image à analyser",
            images,
            format_func=lambda p: Path(p).name,
        )

        if st.button("🔍 Prédire sur l'image sélectionnée", type="primary", use_container_width=True):
            with st.spinner("Prédiction en cours…"):
                result = run_prediction(selected_image)
            true_label = format_class_name(selected_class)[0]
            pred_label = format_class_name(result["class"])[0]
            is_correct = result["class"] == selected_class

            if is_correct:
                st.success(f"✅ Prédiction correcte ! ({pred_label})")
            else:
                st.warning(f"⚠️ Vraie classe : **{true_label}** — Prédiction : **{pred_label}**")

            render_prediction_result(
                result,
                selected_image,
                caption=f"Vraie classe : {true_label}",
            )


def page_performance() -> None:
    st.markdown('<p class="section-header">📊 Performances du modèle</p>', unsafe_allow_html=True)

    history = load_training_history()

    if history:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(build_training_chart(history, "loss"), use_container_width=True)
        with col2:
            st.plotly_chart(build_training_chart(history, "accuracy"), use_container_width=True)

        transition = history.get("phase_transition_epoch")
        if transition:
            st.caption(f"🔄 Transition Phase 1 → Phase 2 (fine-tuning) à l'époque **{transition}**")
    else:
        st.warning("Fichier `training_history.json` introuvable.")

    st.markdown('<p class="section-header">🎯 Matrice de confusion</p>', unsafe_allow_html=True)
    if config.CONFUSION_MATRIX_PATH.exists():
        st.image(str(config.CONFUSION_MATRIX_PATH), use_container_width=True)
    else:
        st.warning("Matrice de confusion non disponible.")

    st.markdown('<p class="section-header">📋 Rapport de classification</p>', unsafe_allow_html=True)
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
            title="Métriques par classe",
            barmode="group",
            height=450,
            xaxis_tickangle=-45,
        ))
        st.plotly_chart(fig, use_container_width=True)
    else:
        if config.CLASSIFICATION_REPORT_PATH.exists():
            st.text(config.CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8"))
        else:
            st.warning("Rapport de classification non disponible.")

    st.markdown('<p class="section-header">❌ Top 10 erreurs de classification</p>', unsafe_allow_html=True)
    if config.MISCLASSIFIED_PLOT_PATH.exists():
        st.image(str(config.MISCLASSIFIED_PLOT_PATH), use_container_width=True)
    else:
        st.info("Aucune image d'erreurs disponible.")

    st.markdown('<p class="section-header">📈 Courbes d\'entraînement (image exportée)</p>', unsafe_allow_html=True)
    if config.TRAINING_PLOT_PATH.exists():
        st.image(str(config.TRAINING_PLOT_PATH), use_container_width=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    with st.sidebar:
        st.markdown("## 🌿 Navigation")
        page = st.radio(
            "Menu",
            ["🏠 Accueil", "🔮 Prédiction", "📊 Performances"],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("**Projet M2I — Deep Learning**")
        st.caption("EfficientNetB0 · PlantVillage")
        if st.button("🔄 Recharger le modèle"):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()

    if page == "🏠 Accueil":
        page_home()
    elif page == "🔮 Prédiction":
        page_predict()
    else:
        page_performance()


main()
