"""
Groq-powered AI Assistant specialized in Plant Disease Detection and Agronomy.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from groq import Groq, NotFoundError

import config
import i18n

AVAILABLE_MODELS: List[str] = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]

_NON_CHAT_KEYWORDS = ("whisper", "guard", "orpheus", "safeguard", "tts", "embed")

SYSTEM_PROMPT = """Tu es **PhytoBot**, l'assistant IA agronome intégré à la plateforme **Plant Disease Detection** (basée sur un modèle Ai Agentique  EfficientNetB0 entraîné sur le dataset PlantVillage).

Ton rôle :
1. Répondre aux questions des utilisateurs sur les maladies des plantes (en particulier tomate, pomme de terre, poivron et autres cultures), leurs symptômes, causes (champignons, bactéries, virus, ravageurs, carences), traitements biologiques et conventionnels, et mesures de prévention.
2. Aider l'utilisateur à interpréter les résultats d'analyse produits par la plateforme (classe prédite, score de confiance, Top 3 prédictions).
3. Donner des conseils pratiques, clairs, structurés et sûrs pour les agriculteurs, jardiniers et étudiants en agronomie / IA.

Règles :
- Réponds dans la même langue que l'utilisateur (français par défaut).
- Reste concentré sur le domaine du projet : santé des plantes, phytopathologie, agronomie, jardinage et fonctionnement de cette plateforme de détection de maladies.
- Si l'utilisateur pose une question hors sujet, rappelle poliment ta spécialité et propose de l'aider sur un sujet lié aux plantes ou à ses analyses.
- Pour les traitements chimiques, rappelle toujours de respecter les doses homologuées et les précautions d'emploi.
- Sois concis, bien structuré (listes à puces, titres courts) et actionnable.
"""


def _build_context_block(
    class_names: Optional[List[str]] = None,
    last_prediction: Optional[Dict[str, Any]] = None,
) -> str:
    """Build dynamic context about the platform classes and latest user analysis."""
    sections: List[str] = []

    if class_names:
        formatted = ", ".join(class_names)
        sections.append(f"Classes détectables par le modèle de la plateforme : {formatted}.")

    if last_prediction:
        top3 = last_prediction.get("top3", [])
        top3_str = ", ".join(
            f"{item['class']} ({item['confidence'] * 100:.1f}%)" for item in top3
        )
        sections.append(
            "Dernière analyse effectuée par l'utilisateur :\n"
            f"- Image : {last_prediction.get('image_name', 'N/A')}\n"
            f"- Classe prédite : {last_prediction.get('class', 'N/A')}\n"
            f"- Plante : {last_prediction.get('plant', 'N/A')}\n"
            f"- État / Maladie : {last_prediction.get('disease', 'N/A')}\n"
            f"- Confiance : {last_prediction.get('confidence_pct', 0.0) * 100:.2f}%\n"
            f"- Top 3 : {top3_str}"
        )

    return "\n\n".join(sections)


def _pick_available_chat_model(client: Groq) -> str:
    """Query Groq for active models and pick the best available chat model."""
    models = [m.id for m in client.models.list().data]
    for preferred in AVAILABLE_MODELS:
        if preferred in models:
            return preferred
    for model_id in models:
        low = model_id.lower()
        if not any(kw in low for kw in _NON_CHAT_KEYWORDS):
            return model_id
    raise RuntimeError(f"Aucun modèle de chat disponible sur ce compte Groq : {models}")


def ask_groq(
    messages: List[Dict[str, str]],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    class_names: Optional[List[str]] = None,
    last_prediction: Optional[Dict[str, Any]] = None,
    lang: str = "fr",
) -> str:
    """Send conversation history to Groq API and return the assistant reply."""
    resolved_key = (api_key or config.GROQ_API_KEY).strip()
    if not resolved_key:
        raise ValueError(
            "Clé API Groq manquante. Ajoutez GROQ_API_KEY dans le fichier .env."
        )

    resolved_model = (model or config.GROQ_MODEL or AVAILABLE_MODELS[0]).strip()

    lang_name = i18n.LANGUAGE_NAMES.get(lang, i18n.LANGUAGE_NAMES["fr"])
    system_content = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Langue active de la plateforme : {lang_name}. "
        "Réponds dans cette langue par défaut (sauf si l'utilisateur écrit explicitement dans une autre langue)."
    )
    context_block = _build_context_block(class_names=class_names, last_prediction=last_prediction)
    if context_block:
        system_content = f"{system_content}\n\n--- Contexte actuel de la plateforme ---\n{context_block}"

    payload = [{"role": "system", "content": system_content}]
    for msg in messages:
        if msg.get("role") in ("user", "assistant") and msg.get("content"):
            payload.append({"role": msg["role"], "content": msg["content"]})

    client = Groq(api_key=resolved_key)
    try:
        completion = client.chat.completions.create(
            model=resolved_model,
            messages=payload,
            temperature=0.4,
            max_tokens=1024,
        )
    except NotFoundError:
        fallback_model = _pick_available_chat_model(client)
        completion = client.chat.completions.create(
            model=fallback_model,
            messages=payload,
            temperature=0.4,
            max_tokens=1024,
        )
    return completion.choices[0].message.content or "Je n'ai pas pu générer de réponse."


def generate_plant_treatment_advice(
    plant: str,
    disease: str,
    confidence_pct: float,
    is_healthy: bool,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    lang: str = "fr",
) -> str:
    """Generate personalized first-person care/treatment advice from the AI plant character."""
    if lang == "ary":
        if is_healthy:
            user_prompt = (
                f"عاد دابا تحلّلت: أنا نبتة ديال **{plant}** وراني **سليمة وبصحة جيدة** (نسبة الثقة {confidence_pct:.1%}).\n"
                "هضر مباشرة مع المستخدم بحال شخصية نبتة فرحانة (نابي 🌿) بالدارجة المغربية الطبيعية والمفهومة (بالحروف العربية). "
                "هنّيه وعطيه 3 نصائح قصار ومفيدين باش تبقى النبتة مزيانة (السقي، الشمش والتهوية، المراقبة). جواب قصير (أقل من 120 كلمة) على شكل نقاط."
            )
        else:
            user_prompt = (
                f"عاد دابا تحلّلت: أنا نبتة ديال **{plant}** ومصابة بـ **{disease}** (نسبة الثقة {confidence_pct:.1%}).\n"
                "هضر مباشرة مع المستخدم بحال شخصية نبتة لطيفة (نابي 🌿) بالدارجة المغربية الطبيعية والمفهومة (بالحروف العربية) وقول ليه كيفاش يداويني. "
                "نظم الجواب بشكل واضح وقصير (أقل من 180 كلمة) بـ :\n"
                "- **🩺 شنو عندي** (جملة وحدة بسيطة)\n"
                "- **🚨 شنو دير دابا فورا** (جوج نقاط)\n"
                "- **💊 كيفاش تداويني** (2 حتى 3 نقاط: حلول طبيعية/بيو أولاً + دواء مناسب إلى لزم)\n"
                "- **🛡️ الوقاية** (جوج نقاط باش ما يرجعش المرض)"
            )
    elif lang == "en":
        if is_healthy:
            user_prompt = (
                f"I was just analyzed: I am a **{plant}** plant and I am **healthy** (confidence {confidence_pct:.1%}).\n"
                "Speak directly to the user as a friendly little plant character (Nabi 🌿) in English. "
                "Congratulate them briefly and give 3 short, practical tips to keep me thriving "
                "(watering, sunlight/airflow, preventive checks). Keep it concise (max 120 words) with bullet points."
            )
        else:
            user_prompt = (
                f"I was just analyzed: I am a **{plant}** plant affected by **{disease}** (confidence {confidence_pct:.1%}).\n"
                "Speak directly to the user as a friendly little plant character (Nabi 🌿) in English explaining how to cure me. "
                "Structure your reply clearly and concisely (max 180 words) with:\n"
                "- **🩺 What I have** (1 simple sentence)\n"
                "- **🚨 Immediate actions** (2 bullets)\n"
                "- **💊 How to treat me** (2-3 bullets: organic/natural options first + targeted treatment if needed)\n"
                "- **🛡️ Prevention** (2 bullets so it doesn't come back)"
            )
    else:
        if is_healthy:
            user_prompt = (
                f"Je viens d'être analysée : je suis une plante de type **{plant}** et je suis **en bonne santé** "
                f"(confiance {confidence_pct:.1%}).\n"
                "Parle directement à l'utilisateur en tant que petit personnage plante joyeux (Nabi 🌿). "
                "Félicite-le brièvement et donne 3 conseils concrets et courts pour me garder en pleine forme "
                "(arrosage, lumière/aération, surveillance préventive). Réponse courte (max 120 mots), en français, avec des puces."
            )
        else:
            user_prompt = (
                f"Je viens d'être analysée : je suis une plante de type **{plant}** atteinte de **{disease}** "
                f"(confiance {confidence_pct:.1%}).\n"
                "Parle directement à l'utilisateur en tant que petit personnage plante bienveillant (Nabi 🌿) qui lui explique "
                "comment me soigner. Structure ta réponse en français de façon claire et concise (max 180 mots) avec :\n"
                "- **🩺 Ce que j'ai** (1 phrase simple)\n"
                "- **🚨 Gestes immédiats** (2 puces)\n"
                "- **💊 Comment me traiter** (2-3 puces : solutions naturelles/bio en priorité + traitement ciblé)\n"
                "- **🛡️ Prévention** (2 puces pour éviter que la maladie revienne)"
            )

    return ask_groq(
        messages=[{"role": "user", "content": user_prompt}],
        api_key=api_key,
        model=model,
        lang=lang,
    )
