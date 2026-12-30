"""
Mobile Camera Scanner Server for Plant Disease Detection.

Serves a mobile-friendly web page on the local network (default port 8502)
so users can scan a QR code from their phone, take a photo of a plant leaf
inside a camera viewfinder square, send it to the PC for EfficientNetB0 + AI
analysis, and view the diagnosis simultaneously on the phone and the PC platform.

Can be started automatically by Streamlit (via `ensure_mobile_server_running()`)
or run standalone from the terminal:
    python mobile_server.py
"""

from __future__ import annotations

import json
import socket
import threading
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import qrcode
import uvicorn
from PIL import Image
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

import ai_assistant
import config

_PREDICT_LOCK = threading.Lock()
_SERVER_THREAD: Optional[threading.Thread] = None
_SERVER_START_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Network & QR Helpers
# ---------------------------------------------------------------------------


def get_local_ip() -> str:
    """Return the PC's primary LAN IP address (Wi-Fi / Ethernet)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((host, port)) == 0


def generate_qr_png_bytes(url: str) -> bytes:
    """Generate a crisp PNG QR code for `url`."""
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0f2027", back_color="#ffffff")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def print_qr_terminal(url: str) -> None:
    """Print an ASCII QR code directly in the terminal."""
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.make(fit=True)
    qr.print_ascii(invert=True)


def _format_class_name(class_name: str) -> tuple[str, str, str]:
    parts = class_name.split("___")
    plant = parts[0].replace("_", " ")
    if len(parts) > 1 and parts[1]:
        disease = parts[1].replace("_", " ")
        display = f"{plant} — {disease}"
    else:
        disease = "Healthy"
        display = f"{plant} — Healthy"
    return display, plant, disease


def load_latest_scan() -> Optional[Dict[str, Any]]:
    """Read the latest mobile scan result if present."""
    if not config.MOBILE_LATEST_SCAN_PATH.exists():
        return None
    try:
        return json.loads(config.MOBILE_LATEST_SCAN_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Mobile Web UI (HTML + CSS + JS)
# ---------------------------------------------------------------------------

MOBILE_HTML = r"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>🌿 Plant Disease Scanner</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: linear-gradient(160deg, #0f2027 0%, #203a43 55%, #2c5364 100%);
      color: #e6f4f1;
      min-height: 100vh;
      padding: 16px 14px 36px 14px;
    }
    .container { max-width: 460px; margin: 0 auto; }
    .topbar {
      display: flex; align-items: center; justify-content: space-between;
      margin-bottom: 14px; gap: 8px;
    }
    .brand { font-size: 1.25rem; font-weight: 700; color: #a8e063; }
    .lang-bar { display: flex; gap: 5px; }
    .lang-btn {
      background: rgba(255,255,255,0.08); color: #cde8f6;
      border: 1px solid rgba(255,255,255,0.18); border-radius: 10px;
      padding: 5px 10px; font-size: 0.78rem; font-weight: 600; cursor: pointer;
    }
    .lang-btn.active {
      background: linear-gradient(90deg, #56ab2f, #00d2ff);
      color: #0b1920; border-color: transparent;
    }
    .subtitle {
      color: #b8d4e3; font-size: 0.9rem; margin-bottom: 16px; text-align: center;
    }

    /* Square Camera Viewfinder */
    .scanner-box {
      position: relative;
      width: 100%;
      aspect-ratio: 1 / 1;
      border-radius: 22px;
      overflow: hidden;
      background: rgba(10, 22, 28, 0.85);
      border: 2px solid rgba(168, 224, 99, 0.45);
      box-shadow: 0 12px 36px rgba(0,0,0,0.45);
      display: flex; align-items: center; justify-content: center;
      margin-bottom: 14px;
    }
    .scanner-box video, .scanner-box img {
      width: 100%; height: 100%; object-fit: cover; display: none;
    }
    .scanner-placeholder {
      text-align: center; padding: 24px; color: #9cc5d8;
    }
    .scanner-placeholder .cam-icon { font-size: 3.2rem; margin-bottom: 10px; }

    /* Glowing square corner brackets */
    .corner {
      position: absolute; width: 32px; height: 32px;
      border-color: #a8e063; border-style: solid; pointer-events: none; z-index: 4;
    }
    .tl { top: 14px; left: 14px; border-width: 4px 0 0 4px; border-radius: 8px 0 0 0; }
    .tr { top: 14px; right: 14px; border-width: 4px 4px 0 0; border-radius: 0 8px 0 0; }
    .bl { bottom: 14px; left: 14px; border-width: 0 0 4px 4px; border-radius: 0 0 0 8px; }
    .br { bottom: 14px; right: 14px; border-width: 0 4px 4px 0; border-radius: 0 0 8px 0; }

    .btn-row { display: flex; gap: 10px; margin-bottom: 12px; }
    .btn {
      flex: 1; padding: 14px 16px; border-radius: 14px; border: none;
      font-size: 1rem; font-weight: 700; cursor: pointer;
      display: flex; align-items: center; justify-content: center; gap: 8px;
      transition: transform 0.15s ease, opacity 0.15s ease;
    }
    .btn:active { transform: scale(0.97); }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-primary {
      background: linear-gradient(90deg, #56ab2f, #a8e063);
      color: #0b1920;
    }
    .btn-accent {
      background: linear-gradient(90deg, #00b4db, #00d2ff);
      color: #081a24;
    }
    .btn-secondary {
      background: rgba(255,255,255,0.12);
      color: #e6f4f1;
      border: 1px solid rgba(255,255,255,0.2);
    }
    .hidden { display: none !important; }

    .status-msg {
      text-align: center; font-size: 0.9rem; color: #00d2ff;
      min-height: 22px; margin-bottom: 12px;
    }

    /* Result Card */
    .result-card {
      background: rgba(15, 32, 39, 0.92);
      border: 1.5px solid rgba(168, 224, 99, 0.5);
      border-radius: 20px; padding: 18px;
      box-shadow: 0 12px 32px rgba(0,0,0,0.4);
      margin-top: 12px;
    }
    .badge {
      display: inline-block; padding: 5px 14px; border-radius: 20px;
      font-size: 0.85rem; font-weight: 700; color: #fff; margin-bottom: 10px;
    }
    .badge-healthy { background: linear-gradient(90deg, #56ab2f, #a8e063); }
    .badge-disease { background: linear-gradient(90deg, #e74c3c, #f39c12); }
    .res-title { font-size: 1.35rem; font-weight: 700; color: #a8e063; margin-bottom: 4px; }
    .res-conf { font-size: 1rem; color: #00d2ff; margin-bottom: 12px; }
    .top3-item { margin-bottom: 8px; }
    .top3-label {
      display: flex; justify-content: space-between; font-size: 0.82rem; color: #cde8f6; margin-bottom: 3px;
    }
    .bar-bg {
      height: 7px; border-radius: 6px; background: rgba(255,255,255,0.12); overflow: hidden;
    }
    .bar-fill {
      height: 100%; background: linear-gradient(90deg, #56ab2f, #00d2ff); border-radius: 6px;
    }
    .advice-box {
      margin-top: 14px; padding: 12px 14px; border-radius: 14px;
      background: rgba(255,255,255,0.06); border: 1px solid rgba(168, 224, 99, 0.3);
      font-size: 0.9rem; line-height: 1.55; white-space: pre-wrap;
    }
    .advice-title { color: #a8e063; font-weight: 700; margin-bottom: 6px; }
    .sync-pill {
      margin-top: 12px; text-align: center; font-size: 0.8rem; color: #a8e063;
      background: rgba(86, 171, 47, 0.16); padding: 7px 10px; border-radius: 10px;
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="topbar">
      <div class="brand">🌿 Plant Scanner</div>
      <div class="lang-bar">
        <button class="lang-btn active" data-lang="fr">FR</button>
        <button class="lang-btn" data-lang="en">EN</button>
        <button class="lang-btn" data-lang="ary">الدارجة</button>
      </div>
    </div>

    <p class="subtitle" id="subtitle">Placez la feuille dans le carré et prenez une photo.</p>

    <div class="scanner-box" id="scannerBox">
      <div class="corner tl"></div>
      <div class="corner tr"></div>
      <div class="corner bl"></div>
      <div class="corner br"></div>
      <video id="video" autoplay playsinline muted></video>
      <img id="preview" alt="Preview" />
      <div class="scanner-placeholder" id="placeholder">
        <div class="cam-icon">📷</div>
        <div id="placeholderText">Appuyez sur le bouton ci-dessous pour ouvrir la caméra</div>
      </div>
    </div>

    <input type="file" id="fileInput" accept="image/*" capture="environment" class="hidden" />
    <input type="file" id="galleryInput" accept="image/*" class="hidden" />
    <canvas id="canvas" class="hidden"></canvas>

    <div class="btn-row" id="startRow">
      <button class="btn btn-primary" id="openCamBtn">📷 Caméra</button>
      <button class="btn btn-secondary" id="openGalleryBtn">🖼️ Importer</button>
    </div>

    <div class="btn-row hidden" id="liveRow">
      <button class="btn btn-primary" id="captureBtn">📸 Capturer</button>
      <button class="btn btn-secondary" id="cancelCamBtn">✕</button>
    </div>

    <div class="btn-row hidden" id="sendRow">
      <button class="btn btn-secondary" id="retakeBtn">🔄 Reprendre</button>
      <button class="btn btn-accent" id="sendBtn">🚀 Envoyer</button>
    </div>

    <div class="status-msg" id="statusMsg"></div>

    <div class="result-card hidden" id="resultCard">
      <span class="badge" id="resBadge"></span>
      <div class="res-title" id="resTitle"></div>
      <div class="res-conf" id="resConf"></div>
      <div id="top3List"></div>
      <div class="advice-box">
        <div class="advice-title" id="adviceTitle">🌱 Conseils de Nabi</div>
        <div id="adviceBody"></div>
      </div>
      <div class="sync-pill" id="syncPill">✅ Résultat affiché aussi sur la plateforme PC !</div>
    </div>
  </div>

  <script>
    const I18N = {
      fr: {
        subtitle: "Placez la feuille dans le carré ou importez une photo.",
        placeholder: "Prenez une photo ou importez une image de votre téléphone",
        openCam: "📷 Caméra",
        openGallery: "🖼️ Importer",
        capture: "📸 Capturer",
        retake: "🔄 Changer",
        send: "🚀 Envoyer",
        analyzing: "⏳ Analyse IA en cours sur le PC…",
        healthy: "✅ Plante saine",
        disease: "⚠️ Maladie détectée",
        conf: "Confiance",
        adviceTitle: "🌱 Conseils de Nabi",
        syncPill: "✅ Résultat synchronisé avec la plateforme PC !",
        errPrefix: "❌ Erreur : "
      },
      en: {
        subtitle: "Frame the leaf in the square or import a photo.",
        placeholder: "Take a photo or import an image from your phone",
        openCam: "📷 Camera",
        openGallery: "🖼️ Import",
        capture: "📸 Capture",
        retake: "🔄 Change",
        send: "🚀 Send",
        analyzing: "⏳ Analyzing on your PC…",
        healthy: "✅ Healthy plant",
        disease: "⚠️ Disease detected",
        conf: "Confidence",
        adviceTitle: "🌱 Advice from Nabi",
        syncPill: "✅ Result synced live with the PC platform!",
        errPrefix: "❌ Error: "
      },
      ary: {
        subtitle: "صوّر ورقة النبتة وسط المربع أو جيب تصويرة من التيليفون.",
        placeholder: "صوّر النبتة بالكاميرا أو اختار تصويرة من التيليفون ديالك",
        openCam: "📷 صوّر",
        openGallery: "🖼️ جيب تصويرة",
        capture: "📸 صوّر",
        retake: "🔄 بدّل",
        send: "🚀 صيفط وحلّل",
        analyzing: "⏳ جاري التحليل في البيسي…",
        healthy: "✅ النبتة مزيانة وسليمة",
        disease: "⚠️ كاين مرض في النبتة",
        conf: "نسبة الثقة",
        adviceTitle: "🌱 نصائح نابي باش تداوي النبتة",
        syncPill: "✅ النتيجة طلعات حتى في الـ platform ديال البيسي !",
        errPrefix: "❌ وقع مشكل : "
      }
    };

    let currentLang = "fr";
    let mediaStream = null;
    let capturedBlob = null;

    const video = document.getElementById("video");
    const preview = document.getElementById("preview");
    const placeholder = document.getElementById("placeholder");
    const fileInput = document.getElementById("fileInput");
    const galleryInput = document.getElementById("galleryInput");
    const canvas = document.getElementById("canvas");
    const startRow = document.getElementById("startRow");
    const liveRow = document.getElementById("liveRow");
    const sendRow = document.getElementById("sendRow");
    const statusMsg = document.getElementById("statusMsg");
    const resultCard = document.getElementById("resultCard");

    function applyLang(lang) {
      currentLang = lang;
      const t = I18N[lang] || I18N.fr;
      document.body.dir = lang === "ary" ? "rtl" : "ltr";
      document.getElementById("subtitle").textContent = t.subtitle;
      document.getElementById("placeholderText").textContent = t.placeholder;
      document.getElementById("openCamBtn").textContent = t.openCam;
      document.getElementById("openGalleryBtn").textContent = t.openGallery;
      document.getElementById("captureBtn").textContent = t.capture;
      document.getElementById("retakeBtn").textContent = t.retake;
      document.getElementById("sendBtn").textContent = t.send;
      document.getElementById("adviceTitle").textContent = t.adviceTitle;
      document.getElementById("syncPill").textContent = t.syncPill;
      document.querySelectorAll(".lang-btn").forEach(b => {
        b.classList.toggle("active", b.dataset.lang === lang);
      });
    }

    document.querySelectorAll(".lang-btn").forEach(btn => {
      btn.addEventListener("click", () => applyLang(btn.dataset.lang));
    });

    function stopStream() {
      if (mediaStream) {
        mediaStream.getTracks().forEach(tr => tr.stop());
        mediaStream = null;
      }
      video.style.display = "none";
    }

    function showPreview(blob) {
      capturedBlob = blob;
      preview.src = URL.createObjectURL(blob);
      preview.style.display = "block";
      placeholder.style.display = "none";
      stopStream();
      startRow.classList.add("hidden");
      liveRow.classList.add("hidden");
      sendRow.classList.remove("hidden");
      statusMsg.textContent = "";
    }

    async function openCamera() {
      resultCard.classList.add("hidden");
      statusMsg.textContent = "";

      // Try live in-square viewfinder (works on HTTPS / localhost)
      if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        try {
          mediaStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: { ideal: "environment" }, width: { ideal: 1080 }, height: { ideal: 1080 } },
            audio: false
          });
          video.srcObject = mediaStream;
          video.style.display = "block";
          preview.style.display = "none";
          placeholder.style.display = "none";
          startRow.classList.add("hidden");
          sendRow.classList.add("hidden");
          liveRow.classList.remove("hidden");
          return;
        } catch (err) {
          // Fall back to native phone camera input (works reliably over plain HTTP on LAN)
        }
      }
      fileInput.click();
    }

    document.getElementById("openCamBtn").addEventListener("click", openCamera);
    document.getElementById("openGalleryBtn").addEventListener("click", () => {
      resultCard.classList.add("hidden");
      statusMsg.textContent = "";
      galleryInput.value = "";
      galleryInput.click();
    });

    document.getElementById("cancelCamBtn").addEventListener("click", () => {
      stopStream();
      placeholder.style.display = "block";
      liveRow.classList.add("hidden");
      startRow.classList.remove("hidden");
    });

    document.getElementById("captureBtn").addEventListener("click", () => {
      const size = Math.min(video.videoWidth || 720, video.videoHeight || 720);
      canvas.width = size;
      canvas.height = size;
      const ctx = canvas.getContext("2d");
      const sx = ((video.videoWidth || size) - size) / 2;
      const sy = ((video.videoHeight || size) - size) / 2;
      ctx.drawImage(video, sx, sy, size, size, 0, 0, size, size);
      canvas.toBlob(blob => { if (blob) showPreview(blob); }, "image/jpeg", 0.9);
    });

    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        showPreview(fileInput.files[0]);
      }
    });

    galleryInput.addEventListener("change", () => {
      if (galleryInput.files && galleryInput.files[0]) {
        showPreview(galleryInput.files[0]);
      }
    });

    document.getElementById("retakeBtn").addEventListener("click", () => {
      capturedBlob = null;
      preview.style.display = "none";
      placeholder.style.display = "block";
      sendRow.classList.add("hidden");
      startRow.classList.remove("hidden");
      fileInput.value = "";
      galleryInput.value = "";
    });

    document.getElementById("sendBtn").addEventListener("click", async () => {
      if (!capturedBlob) return;
      const t = I18N[currentLang] || I18N.fr;
      const sendBtn = document.getElementById("sendBtn");
      sendBtn.disabled = true;
      statusMsg.textContent = t.analyzing;

      try {
        const formData = new FormData();
        formData.append("image", capturedBlob, "mobile_leaf.jpg");
        formData.append("lang", currentLang);

        const resp = await fetch("/api/analyze", { method: "POST", body: formData });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || "Server error");

        const badge = document.getElementById("resBadge");
        badge.className = "badge " + (data.is_healthy ? "badge-healthy" : "badge-disease");
        badge.textContent = data.is_healthy ? t.healthy : t.disease;

        document.getElementById("resTitle").textContent = data.display;
        document.getElementById("resConf").textContent = `${t.conf} : ${(data.confidence_pct * 100).toFixed(1)}%`;

        const top3El = document.getElementById("top3List");
        top3El.innerHTML = "";
        (data.top3 || []).forEach(item => {
          const pct = (item.confidence * 100).toFixed(1);
          top3El.innerHTML += `
            <div class="top3-item">
              <div class="top3-label"><span>${item.display}</span><span>${pct}%</span></div>
              <div class="bar-bg"><div class="bar-fill" style="width:${pct}%"></div></div>
            </div>`;
        });

        document.getElementById("adviceBody").textContent = (data.advice || "").replace(/\*\*/g, "");
        resultCard.classList.remove("hidden");
        statusMsg.textContent = "";
      } catch (err) {
        statusMsg.textContent = t.errPrefix + err.message;
      } finally {
        sendBtn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Starlette Endpoints
# ---------------------------------------------------------------------------


async def mobile_index(request: Request) -> HTMLResponse:
    return HTMLResponse(MOBILE_HTML)


async def api_health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "port": config.MOBILE_SERVER_PORT})


async def api_analyze(request: Request) -> JSONResponse:
    try:
        form = await request.form()
        upload = form.get("image")
        lang = str(form.get("lang") or "fr").strip()
        if upload is None:
            return JSONResponse({"error": "No image provided."}, status_code=400)

        raw_bytes = await upload.read()
        img = Image.open(BytesIO(raw_bytes)).convert("RGB")

        scan_id = uuid.uuid4().hex[:10]
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        image_path = config.MOBILE_SCANS_DIR / f"scan_{scan_id}.jpg"
        img.save(image_path, format="JPEG", quality=90)

        import model as model_module

        with _PREDICT_LOCK:
            model_module._load_resources()
            result = model_module.predict_single(str(image_path), show=False)

        display, plant, disease = _format_class_name(result["class"])
        is_healthy = "healthy" in result["class"].lower()
        top3_formatted = [
            {
                "class": item["class"],
                "display": _format_class_name(item["class"])[0],
                "confidence": float(item["confidence"]),
            }
            for item in result["top3"]
        ]

        try:
            advice = ai_assistant.generate_plant_treatment_advice(
                plant=plant,
                disease=disease,
                confidence_pct=float(result["confidence_pct"]),
                is_healthy=is_healthy,
                lang=lang,
            )
        except Exception as exc:
            advice = f"Conseils IA indisponibles : {exc}"

        payload: Dict[str, Any] = {
            "scan_id": scan_id,
            "timestamp": timestamp,
            "image_path": str(image_path),
            "image_name": image_path.name,
            "class": result["class"],
            "display": display,
            "plant": plant,
            "disease": disease,
            "confidence_pct": float(result["confidence_pct"]),
            "is_healthy": is_healthy,
            "top3": top3_formatted,
            "advice": advice,
            "lang": lang,
        }

        tmp_json = config.MOBILE_SCANS_DIR / f".latest_{scan_id}.tmp"
        tmp_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_json.replace(config.MOBILE_LATEST_SCAN_PATH)

        return JSONResponse(payload)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


starlette_app = Starlette(
    routes=[
        Route("/", mobile_index, methods=["GET"]),
        Route("/health", api_health, methods=["GET"]),
        Route("/api/analyze", api_analyze, methods=["POST"]),
    ]
)


def ensure_mobile_server_running(port: int = config.MOBILE_SERVER_PORT) -> str:
    """Start the mobile scanner Uvicorn server in a daemon thread if not already running."""
    global _SERVER_THREAD
    with _SERVER_START_LOCK:
        if not is_port_in_use(port):
            server_config = uvicorn.Config(
                starlette_app,
                host="0.0.0.0",
                port=port,
                log_level="warning",
            )
            server = uvicorn.Server(server_config)
            _SERVER_THREAD = threading.Thread(
                target=server.run,
                name="mobile-scanner-server",
                daemon=True,
            )
            _SERVER_THREAD.start()

    return f"http://{get_local_ip()}:{port}"


if __name__ == "__main__":
    local_ip = get_local_ip()
    url = f"http://{local_ip}:{config.MOBILE_SERVER_PORT}"
    print("\n" + "=" * 58)
    print("  🌿 Plant Disease Detection — Mobile Camera Server")
    print("=" * 58)
    print(f"  📱 Scannez ce QR code avec votre téléphone (même Wi-Fi) :")
    print(f"  🔗 {url}\n")
    print_qr_terminal(url)
    print("=" * 58 + "\n")
    uvicorn.run(starlette_app, host="0.0.0.0", port=config.MOBILE_SERVER_PORT)
