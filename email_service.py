"""
Gmail SMTP notification service for sending Plant Disease Detection analysis reports.
Uses a Google App Password associated with the configured Gmail account.
"""

from __future__ import annotations

import re
import smtplib
from datetime import datetime
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from io import BytesIO
from typing import Any, Dict, Optional

from PIL import Image

import config

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def is_valid_email(email: str) -> bool:
    """Return True if the provided string looks like a valid email address."""
    return bool(email and EMAIL_REGEX.match(email.strip()))


def _build_html_body(
    display_name: str,
    plant: str,
    disease: str,
    confidence_pct: float,
    is_healthy: bool,
    top3: list[Dict[str, Any]],
    image_name: str,
    timestamp: str,
    has_image: bool,
) -> str:
    badge_bg = "#56ab2f" if is_healthy else "#e74c3c"
    badge_text = "✅ Plante saine" if is_healthy else "⚠️ Maladie détectée"

    top3_rows = "".join(
        f"""
        <tr>
            <td style="padding:8px 12px; border-bottom:1px solid #e5e7eb;">{idx}</td>
            <td style="padding:8px 12px; border-bottom:1px solid #e5e7eb;">{item['display']}</td>
            <td style="padding:8px 12px; border-bottom:1px solid #e5e7eb; font-weight:600; text-align:right;">{item['confidence'] * 100:.2f}%</td>
        </tr>
        """
        for idx, item in enumerate(top3, start=1)
    )

    image_block = (
        '<div style="text-align:center; margin:18px 0;">'
        '<img src="cid:analyzed_leaf" alt="Feuille analysée" '
        'style="max-width:320px; border-radius:12px; border:2px solid #d1fae5;" />'
        "</div>"
        if has_image
        else ""
    )

    return f"""
    <html>
      <body style="font-family: Arial, Helvetica, sans-serif; background-color:#f4f7f6; padding:24px; color:#1f2937;">
        <div style="max-width:600px; margin:0 auto; background:#ffffff; border-radius:14px; overflow:hidden; box-shadow:0 4px 16px rgba(0,0,0,0.08);">
          <div style="background:linear-gradient(90deg, #0f2027, #203a43, #2c5364); padding:22px 28px; color:#ffffff;">
            <h2 style="margin:0; font-size:22px;">🌿 Plant Disease Detection</h2>
            <p style="margin:6px 0 0 0; color:#b8d4e3; font-size:13px;">Rapport automatique d'analyse foliaire — {timestamp}</p>
          </div>
          <div style="padding:24px 28px;">
            <div style="margin-bottom:14px;">
              <span style="background:{badge_bg}; color:#ffffff; padding:6px 14px; border-radius:20px; font-size:13px; font-weight:600;">
                {badge_text}
              </span>
            </div>
            <h3 style="margin:0 0 8px 0; color:#111827; font-size:20px;">{display_name}</h3>
            <p style="margin:0 0 16px 0; color:#4b5563; font-size:14px;">
              <b>Plante :</b> {plant}<br/>
              <b>État / Diagnostic :</b> {disease}<br/>
              <b>Confiance du modèle :</b> <span style="color:#059669; font-weight:700;">{confidence_pct * 100:.2f}%</span><br/>
              <b>Fichier analysé :</b> {image_name}
            </p>
            {image_block}
            <h4 style="margin:20px 0 8px 0; color:#111827;">Top 3 Prédictions</h4>
            <table style="width:100%; border-collapse:collapse; font-size:14px;">
              <thead>
                <tr style="background:#f3f4f6; text-align:left;">
                  <th style="padding:8px 12px;">#</th>
                  <th style="padding:8px 12px;">Classe</th>
                  <th style="padding:8px 12px; text-align:right;">Confiance</th>
                </tr>
              </thead>
              <tbody>
                {top3_rows}
              </tbody>
            </table>
            <p style="margin-top:22px; font-size:12px; color:#6b7280; border-top:1px solid #e5e7eb; padding-top:14px;">
              Cet email a été envoyé automatiquement par la plateforme Plant Disease Detection (EfficientNetB0).
              Vous pouvez poser des questions sur ce diagnostic à l'Assistant IA directement sur la plateforme.
            </p>
          </div>
        </div>
      </body>
    </html>
    """


def send_analysis_email(
    recipient_email: str,
    display_name: str,
    plant: str,
    disease: str,
    confidence_pct: float,
    is_healthy: bool,
    top3_formatted: list[Dict[str, Any]],
    image_name: str = "image.jpg",
    image: Optional[Image.Image] = None,
    sender_email: Optional[str] = None,
    app_password: Optional[str] = None,
) -> None:
    """Send an HTML analysis report email via Gmail SMTP SSL."""
    recipient = recipient_email.strip()
    if not is_valid_email(recipient):
        raise ValueError(f"Adresse email destinataire invalide : '{recipient_email}'.")

    sender = (sender_email or config.GMAIL_SENDER_EMAIL).strip()
    password = (app_password or config.GMAIL_APP_PASSWORD).replace(" ", "").strip()

    if not sender:
        raise ValueError("Adresse email expéditeur (GMAIL_SENDER_EMAIL) non configurée.")
    if not password:
        raise ValueError(
            "Clé Google (App Password) manquante. Ajoutez GMAIL_APP_PASSWORD dans le fichier .env "
            "ou renseignez-la dans les paramètres Email de la barre latérale."
        )

    timestamp = datetime.now().strftime("%d/%m/%Y à %H:%M")
    status_label = "Plante saine" if is_healthy else "Maladie détectée"

    msg = MIMEMultipart("related")
    msg["Subject"] = f"🌿 Analyse Plant Disease Detection : {display_name} ({confidence_pct * 100:.1f}%)"
    msg["From"] = f"Plant Disease Detection <{sender}>"
    msg["To"] = recipient

    alt_part = MIMEMultipart("alternative")
    msg.attach(alt_part)

    top3_text = "\n".join(
        f"  {idx}. {item['display']} — {item['confidence'] * 100:.2f}%"
        for idx, item in enumerate(top3_formatted, start=1)
    )
    plain_body = (
        f"Rapport d'analyse — Plant Disease Detection ({timestamp})\n"
        f"{'=' * 52}\n"
        f"Statut      : {status_label}\n"
        f"Diagnostic  : {display_name}\n"
        f"Plante      : {plant}\n"
        f"État        : {disease}\n"
        f"Confiance   : {confidence_pct * 100:.2f}%\n"
        f"Fichier     : {image_name}\n\n"
        f"Top 3 Prédictions :\n{top3_text}\n"
    )
    alt_part.attach(MIMEText(plain_body, "plain", "utf-8"))

    has_image = image is not None
    html_body = _build_html_body(
        display_name=display_name,
        plant=plant,
        disease=disease,
        confidence_pct=confidence_pct,
        is_healthy=is_healthy,
        top3=top3_formatted,
        image_name=image_name,
        timestamp=timestamp,
        has_image=has_image,
    )
    alt_part.attach(MIMEText(html_body, "html", "utf-8"))

    if image is not None:
        buf = BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=85)
        img_part = MIMEImage(buf.getvalue(), _subtype="jpeg")
        img_part.add_header("Content-ID", "<analyzed_leaf>")
        img_part.add_header("Content-Disposition", "inline", filename="analyzed_leaf.jpg")
        msg.attach(img_part)

    with smtplib.SMTP_SSL(config.SMTP_HOST, config.SMTP_PORT, timeout=20) as server:
        server.login(sender, password)
        server.sendmail(sender, [recipient], msg.as_string())
