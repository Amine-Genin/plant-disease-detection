"""
Internationalization (i18n) module supporting French (fr), English (en), and Moroccan Darija (ary).
"""

from __future__ import annotations

from typing import Dict

LANGUAGE_OPTIONS: Dict[str, str] = {
    "fr": "Français",
    "en": "English",
    "ary": "الدارجة",
}

LANGUAGE_NAMES: Dict[str, str] = {
    "fr": "français",
    "en": "English",
    "ary": "Moroccan Darija (الدارجة المغربية en alphabet arabe, claire et naturelle)",
}

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "fr": {
        # Navigation & Sidebar
        "nav_title": "🌿 Navigation",
        "nav_home": "🏠 Accueil",
        "nav_predict": "🔮 Prédiction",
        "nav_mobile": "📱 Scanner Mobile",
        "nav_perf": "📊 Performances",
        "email_section": "📧 Notification Email",
        "email_toggle": "Envoyer les résultats par email",
        "email_toggle_help": "Activez pour recevoir automatiquement le rapport d'analyse par email dès la fin d'une prédiction.",
        "email_input_label": "Votre adresse email",
        "email_input_placeholder": "ex: nom@gmail.com",
        "sidebar_project": "Projet M2I — AI Agentique",
        "reload_model": "🔄 Recharger le modèle",
        # Home page
        "hero_title": "🌿 Plant Disease Detection",
        "hero_subtitle": "Détection intelligente de maladies végétales — EfficientNetB0 + Transfer Learning",
        "about_model": "À propos du modèle",
        "about_model_body": (
            "**Architecture** : EfficientNetB0 (ImageNet)  \n"
            "**Entraînement** : 2 phases (gel → fine-tuning)  \n"
            "**Dataset** : PlantVillage (15 classes)  \n"
            "**Taille image** : 224 × 224 px"
        ),
        "covered_plants": "Plantes couvertes",
        "detectable_classes": "{n} classes de maladies détectables",
        "model_loaded": "✅ Modèle chargé : `{name}`",
        "model_missing": "❌ Modèle introuvable. Lancez d'abord `python main.py train`.",
        "metric_test_acc": "🎯 Test Accuracy",
        "metric_val_acc": "📈 Best Val Acc.",
        "metric_loss": "📉 Final Loss",
        "metric_classes": "🏷️ Classes",
        # Predict page
        "predict_header": "🔮 Prédiction sur une image",
        "tab_upload": "📤 Upload d'image",
        "tab_dataset": "🖼️ Images du dataset",
        "uploader_label": "Choisissez une image de feuille",
        "uploader_help": "Formats acceptés : JPG, PNG, BMP, WEBP",
        "btn_analyze": "🔍 Analyser l'image",
        "spinner_analyzing": "Analyse en cours…",
        "no_dataset_images": "Aucune image trouvée dans `data/PlantVillage/`.",
        "select_class": "Choisir une classe",
        "available_images": "Images disponibles",
        "empty_class": "Cette classe ne contient pas d'images.",
        "preview_caption": "Aperçu de {sample} images (sur {total})",
        "select_image": "Sélectionner une image à analyser",
        "btn_predict_selected": "🔍 Prédire sur l'image sélectionnée",
        "spinner_predicting": "Prédiction en cours…",
        "pred_correct": "✅ Prédiction correcte ! ({pred})",
        "pred_mismatch": "⚠️ Vraie classe : **{true}** — Prédiction : **{pred}**",
        "true_class_caption": "Vraie classe : {label}",
        "analyzed_image_caption": "Image analysée",
        # Result box
        "badge_healthy": "✅ Plante saine",
        "badge_disease": "⚠️ Maladie détectée",
        "confidence_label": "Confiance",
        "plant_label": "Plante",
        "status_label": "État",
        "top3_title": "Top 3 Prédictions",
        "confidence_axis": "Confiance (%)",
        "prob_details": "Détail des probabilités",
        # Email feedback
        "email_missing_addr": "📧 Notification email activée, mais aucune adresse destinataire n'est renseignée dans la barre latérale.",
        "email_invalid_addr": "📧 Adresse email destinataire invalide : `{email}`.",
        "email_sending": "Envoi du rapport par email à {email}…",
        "email_sent_ok": "📧 Rapport d'analyse envoyé avec succès à **{email}** !",
        "email_sent_err": "❌ Échec de l'envoi de l'email : {err}",
        # Plant Doctor Character (Nabi)
        "nabi_section": "🌱 Conseils de Nabi — Ton Compagnon Plante IA",
        "nabi_name": "Nabi la Plante",
        "nabi_role_healthy": "Plante heureuse ✨",
        "nabi_role_sick": "Besoin de soins 🩺",
        "nabi_title_healthy": "🌿 Nabi ({plant}) : « Je suis en pleine forme ! »",
        "nabi_title_sick": "🩺 Nabi ({plant}) : « Voici comment me soigner de : {disease} »",
        "nabi_spinner": "🌿 Nabi prépare ses conseils de soin…",
        "nabi_error": "Impossible de générer les conseils IA pour le moment : `{err}`",
        # Floating Chatbot
        "chat_welcome": "Bonjour ! 🌿 Je suis **PhytoBot**, votre assistant IA spécialisé en maladies des plantes. Comment puis-je vous aider ?",
        "chat_sub": "Assistant IA · Maladies des plantes",
        "chat_fab_help": "PhytoBot — Assistant IA",
        "chat_clear_help": "Effacer la conversation",
        "chat_close_help": "Fermer",
        "chat_context": "🔬 Dernière analyse : **{display}** ({conf})",
        "chat_placeholder": "Posez votre question…",
        # Performance page
        "perf_header": "📊 Performances du modèle",
        "perf_transition": "🔄 Transition Phase 1 → Phase 2 (fine-tuning) à l'époque **{epoch}**",
        "perf_no_history": "Fichier `training_history.json` introuvable.",
        "perf_cm_header": "🎯 Matrice de confusion",
        "perf_no_cm": "Matrice de confusion non disponible.",
        "perf_report_header": "📋 Rapport de classification",
        "perf_no_report": "Rapport de classification non disponible.",
        "perf_metrics_chart": "Métriques par classe",
        "perf_errors_header": "❌ Top 10 erreurs de classification",
        "perf_no_errors": "Aucune image d'erreurs disponible.",
        "perf_curves_header": "📈 Courbes d'entraînement (image exportée)",
        "chart_curves_prefix": "Courbes de {metric}",
        "chart_epoch": "Époque",
        "loading_model": "Chargement du modèle…",
        # Mobile scanner page
        "mobile_header": "📱 Scanner depuis votre téléphone (QR Code)",
        "mobile_qr_title": "Scannez ce QR Code",
        "mobile_steps": (
            "1. Connectez votre téléphone au **même Wi-Fi** que ce PC.  \n"
            "2. **Scannez le QR code** avec la caméra de votre téléphone.  \n"
            "3. Prenez la plante en photo dans le **carré caméra** et cliquez sur **Envoyer**.  \n"
            "4. Le résultat s'affiche **en même temps** sur le téléphone et ici !"
        ),
        "mobile_server_active": "🟢 Serveur mobile actif",
        "mobile_firewall_tip": "💡 Si la page ne charge pas sur le téléphone, autorisez le port `{port}` dans le Pare-feu Windows.",
        "mobile_live_header": "📡 Résultat en direct du téléphone",
        "mobile_waiting": "📡 En attente d'une photo envoyée depuis votre téléphone… (mise à jour automatique)",
        "mobile_received": "📸 Dernière photo reçue du téléphone le **{ts}**",
    },
    "en": {
        # Navigation & Sidebar
        "nav_title": "🌿 Navigation",
        "nav_home": "🏠 Home",
        "nav_predict": "🔮 Prediction",
        "nav_mobile": "📱 Mobile Scanner",
        "nav_perf": "📊 Performance",
        "email_section": "📧 Email Notification",
        "email_toggle": "Send results by email",
        "email_toggle_help": "Enable to automatically receive the analysis report by email right after each prediction.",
        "email_input_label": "Your email address",
        "email_input_placeholder": "e.g. name@gmail.com",
        "sidebar_project": "M2I Project — Agentic AI",
        "reload_model": "🔄 Reload model",
        # Home page
        "hero_title": "🌿 Plant Disease Detection",
        "hero_subtitle": "Intelligent plant disease detection — EfficientNetB0 + Transfer Learning",
        "about_model": "About the model",
        "about_model_body": (
            "**Architecture**: EfficientNetB0 (ImageNet)  \n"
            "**Training**: 2 phases (frozen → fine-tuning)  \n"
            "**Dataset**: PlantVillage (15 classes)  \n"
            "**Image size**: 224 × 224 px"
        ),
        "covered_plants": "Covered plants",
        "detectable_classes": "{n} detectable disease classes",
        "model_loaded": "✅ Model loaded: `{name}`",
        "model_missing": "❌ Model not found. Run `python main.py train` first.",
        "metric_test_acc": "🎯 Test Accuracy",
        "metric_val_acc": "📈 Best Val Acc.",
        "metric_loss": "📉 Final Loss",
        "metric_classes": "🏷️ Classes",
        # Predict page
        "predict_header": "🔮 Single Image Prediction",
        "tab_upload": "📤 Upload image",
        "tab_dataset": "🖼️ Dataset images",
        "uploader_label": "Choose a leaf image",
        "uploader_help": "Supported formats: JPG, PNG, BMP, WEBP",
        "btn_analyze": "🔍 Analyze image",
        "spinner_analyzing": "Analyzing…",
        "no_dataset_images": "No images found in `data/PlantVillage/`.",
        "select_class": "Choose a class",
        "available_images": "Available images",
        "empty_class": "This class contains no images.",
        "preview_caption": "Previewing {sample} images (out of {total})",
        "select_image": "Select an image to analyze",
        "btn_predict_selected": "🔍 Predict on selected image",
        "spinner_predicting": "Predicting…",
        "pred_correct": "✅ Correct prediction! ({pred})",
        "pred_mismatch": "⚠️ True class: **{true}** — Prediction: **{pred}**",
        "true_class_caption": "True class: {label}",
        "analyzed_image_caption": "Analyzed image",
        # Result box
        "badge_healthy": "✅ Healthy plant",
        "badge_disease": "⚠️ Disease detected",
        "confidence_label": "Confidence",
        "plant_label": "Plant",
        "status_label": "Condition",
        "top3_title": "Top 3 Predictions",
        "confidence_axis": "Confidence (%)",
        "prob_details": "Probability breakdown",
        # Email feedback
        "email_missing_addr": "📧 Email notification is enabled, but no recipient email is entered in the sidebar.",
        "email_invalid_addr": "📧 Invalid recipient email address: `{email}`.",
        "email_sending": "Sending analysis report to {email}…",
        "email_sent_ok": "📧 Analysis report sent successfully to **{email}**!",
        "email_sent_err": "❌ Failed to send email: {err}",
        # Plant Doctor Character (Nabi)
        "nabi_section": "🌱 Advice from Nabi — Your AI Plant Companion",
        "nabi_name": "Nabi the Plant",
        "nabi_role_healthy": "Happy plant ✨",
        "nabi_role_sick": "Needs care 🩺",
        "nabi_title_healthy": "🌿 Nabi ({plant}): \"I'm feeling super healthy!\"",
        "nabi_title_sick": "🩺 Nabi ({plant}): \"Here is how to treat me for: {disease}\"",
        "nabi_spinner": "🌿 Nabi is preparing care advice…",
        "nabi_error": "Unable to generate AI advice right now: `{err}`",
        # Floating Chatbot
        "chat_welcome": "Hello! 🌿 I'm **PhytoBot**, your AI assistant specialized in plant diseases. How can I help you?",
        "chat_sub": "AI Assistant · Plant Health",
        "chat_fab_help": "PhytoBot — AI Assistant",
        "chat_clear_help": "Clear conversation",
        "chat_close_help": "Close",
        "chat_context": "🔬 Latest analysis: **{display}** ({conf})",
        "chat_placeholder": "Ask your question…",
        # Performance page
        "perf_header": "📊 Model Performance",
        "perf_transition": "🔄 Phase 1 → Phase 2 (fine-tuning) transition at epoch **{epoch}**",
        "perf_no_history": "`training_history.json` file not found.",
        "perf_cm_header": "🎯 Confusion Matrix",
        "perf_no_cm": "Confusion matrix not available.",
        "perf_report_header": "📋 Classification Report",
        "perf_no_report": "Classification report not available.",
        "perf_metrics_chart": "Metrics per class",
        "perf_errors_header": "❌ Top 10 Misclassifications",
        "perf_no_errors": "No error visualization available.",
        "perf_curves_header": "📈 Training Curves (exported image)",
        "chart_curves_prefix": "{metric} Curves",
        "chart_epoch": "Epoch",
        "loading_model": "Loading model…",
        # Mobile scanner page
        "mobile_header": "📱 Scan from Your Phone (QR Code)",
        "mobile_qr_title": "Scan this QR Code",
        "mobile_steps": (
            "1. Connect your phone to the **same Wi-Fi** as this PC.  \n"
            "2. **Scan the QR code** with your phone camera.  \n"
            "3. Frame the plant leaf in the **camera square** and tap **Send**.  \n"
            "4. The diagnosis appears **simultaneously** on your phone and right here!"
        ),
        "mobile_server_active": "🟢 Mobile server active",
        "mobile_firewall_tip": "💡 If the page doesn't load on your phone, allow port `{port}` in Windows Firewall.",
        "mobile_live_header": "📡 Live Result from Phone",
        "mobile_waiting": "📡 Waiting for a photo from your phone… (auto-updating)",
        "mobile_received": "📸 Latest photo received from phone on **{ts}**",
    },
    "ary": {
        # Navigation & Sidebar
        "nav_title": "🌿 القائمة",
        "nav_home": "🏠 الرئيسية",
        "nav_predict": "🔮 التشخيص",
        "nav_mobile": "📱 سْكانير بالتليفون",
        "nav_perf": "📊 الأداء",
        "email_section": "📧 إرسال النتيجة بالإيميل",
        "email_toggle": "صيفط النتيجة للإيميل",
        "email_toggle_help": "فعّل هاد الخاصية باش يوصلك تقرير التحليل للإيميل ديالك أوتوماتيكياً فاش تسالي.",
        "email_input_label": "الإيميل ديالك",
        "email_input_placeholder": "مثال: name@gmail.com",
        "sidebar_project": "مشروع M2I — الذكاء الاصطناعي",
        "reload_model": "🔄 عاود حمّل الموديل",
        # Home page
        "hero_title": "🌿 كشف أمراض النباتات",
        "hero_subtitle": "تشخيص ذكي لأمراض النباتات — EfficientNetB0 + Transfer Learning",
        "about_model": "معلومات على الموديل",
        "about_model_body": (
            "**البنية** : EfficientNetB0 (ImageNet)  \n"
            "**التدريب** : جوج مراحل (تثبيت ← تحسين دقيق)  \n"
            "**قاعدة البيانات** : PlantVillage (15 صنف)  \n"
            "**حجم الصورة** : 224 × 224 بيكسل"
        ),
        "covered_plants": "النباتات المشمولة",
        "detectable_classes": "{n} صنف ديال الأمراض اللي كيعرفها الموديل",
        "model_loaded": "✅ الموديل واجد : `{name}`",
        "model_missing": "❌ الموديل ما كاينش. خاصك تدربو أولاً بـ `python main.py train`.",
        "metric_test_acc": "🎯 دقة الاختبار",
        "metric_val_acc": "📈 أحسن دقة تحقق",
        "metric_loss": "📉 الخسارة النهائية",
        "metric_classes": "🏷️ الأصناف",
        # Predict page
        "predict_header": "🔮 تشخيص صورة ورقة نبتة",
        "tab_upload": "📤 رفع صورة",
        "tab_dataset": "🖼️ صور من قاعدة البيانات",
        "uploader_label": "اختار صورة ديال ورقة النبتة",
        "uploader_help": "الصيغ المقبولة : JPG, PNG, BMP, WEBP",
        "btn_analyze": "🔍 حلّل الصورة",
        "spinner_analyzing": "جاري التحليل…",
        "no_dataset_images": "ما كاين حتى صورة في `data/PlantVillage/`.",
        "select_class": "اختار صنف",
        "available_images": "الصور المتوفرة",
        "empty_class": "هاد الصنف ما فيهش صور.",
        "preview_caption": "عرض {sample} صورة (من أصل {total})",
        "select_image": "اختار صورة باش تحللها",
        "btn_predict_selected": "🔍 شخّص الصورة المختارة",
        "spinner_predicting": "جاري التشخيص…",
        "pred_correct": "✅ التشخيص صحيح ! ({pred})",
        "pred_mismatch": "⚠️ الصنف الحقيقي : **{true}** — التوقع : **{pred}**",
        "true_class_caption": "الصنف الحقيقي : {label}",
        "analyzed_image_caption": "الصورة المحللة",
        # Result box
        "badge_healthy": "✅ النبتة مزيانة وسليمة",
        "badge_disease": "⚠️ كاين مرض في النبتة",
        "confidence_label": "نسبة الثقة",
        "plant_label": "النبتة",
        "status_label": "الحالة",
        "top3_title": "أقرب 3 توقعات",
        "confidence_axis": "نسبة الثقة (%)",
        "prob_details": "تفاصيل الاحتمالات",
        # Email feedback
        "email_missing_addr": "📧 خاصية الإيميل مفعّلة، ولكن ما دخلتيش الإيميل ديالك في القائمة الجانبية.",
        "email_invalid_addr": "📧 الإيميل اللي دخلتي ما صحيحش : `{email}`.",
        "email_sending": "جاري إرسال التقرير إلى {email}…",
        "email_sent_ok": "📧 التقرير تصيفط بنجاح للإيميل **{email}** !",
        "email_sent_err": "❌ وقع مشكل في إرسال الإيميل : {err}",
        # Plant Doctor Character (Nabi)
        "nabi_section": "🌱 نصائح نابي — صاحبك النبتة بالذكاء الاصطناعي",
        "nabi_name": "نابي النبتة",
        "nabi_role_healthy": "نبتة فرحانة ✨",
        "nabi_role_sick": "محتاجة للعناية 🩺",
        "nabi_title_healthy": "🌿 نابي ({plant}) : « راني مزيانة وبصحة جيدة ! »",
        "nabi_title_sick": "🩺 نابي ({plant}) : « ها شنو تقدر دير باش تداويني من : {disease} »",
        "nabi_spinner": "🌿 نابي كيوجد لك النصائح باش تداوي النبتة…",
        "nabi_error": "ما قدرناش نجيبو النصائح دابا : `{err}`",
        # Floating Chatbot
        "chat_welcome": "السلام ! 🌿 أنا **PhytoBot**، المساعد الذكي ديالك فـ أمراض النباتات. سولني أي حاجة بغيتي !",
        "chat_sub": "مساعد ذكي · صحة النباتات",
        "chat_fab_help": "PhytoBot — المساعد الذكي",
        "chat_clear_help": "مسح المحادثة",
        "chat_close_help": "سد",
        "chat_context": "🔬 آخر تحليل : **{display}** ({conf})",
        "chat_placeholder": "كتب السؤال ديالك هنا…",
        # Performance page
        "perf_header": "📊 أداء الموديل",
        "perf_transition": "🔄 الانتقال من المرحلة 1 للمرحلة 2 (Fine-tuning) في الدورة **{epoch}**",
        "perf_no_history": "ملف `training_history.json` ما كاينش.",
        "perf_cm_header": "🎯 مصفوفة الالتباس (Confusion Matrix)",
        "perf_no_cm": "مصفوفة الالتباس ما متوفراش.",
        "perf_report_header": "📋 تقرير التصنيف",
        "perf_no_report": "تقرير التصنيف ما متوفرش.",
        "perf_metrics_chart": "المقاييس حسب كل صنف",
        "perf_errors_header": "❌ أكثر 10 أخطاء في التصنيف",
        "perf_no_errors": "ما كايناش صورة الأخطاء.",
        "perf_curves_header": "📈 منحنيات التدريب",
        "chart_curves_prefix": "منحنيات {metric}",
        "chart_epoch": "الدورة (Epoch)",
        "loading_model": "جاري تحميل الموديل…",
        # Mobile scanner page
        "mobile_header": "📱 صوّر النبتة من التيليفون (QR Code)",
        "mobile_qr_title": "سكاني هاد الـ QR Code",
        "mobile_steps": (
            "1. كونيكطي التيليفون ديالك في **نفس الـ Wi-Fi** اللي فيه هاد البيسي.  \n"
            "2. **سكاني الـ QR code** بالكاميرا ديال التيليفون.  \n"
            "3. صوّر النبتة وسط **المربع ديال الكاميرا** وبرك على **صيفط وحلّل**.  \n"
            "4. النتيجة غتطلع **في نفس الوقت** في التيليفون وهنا في الـ platform !"
        ),
        "mobile_server_active": "🟢 السيرفر ديال التيليفون خدام",
        "mobile_firewall_tip": "💡 إلى ما بغاتش تحل الصفحة في التيليفون، سمح للـ port `{port}` في Windows Firewall.",
        "mobile_live_header": "📡 النتيجة المباشرة من التيليفون",
        "mobile_waiting": "📡 كنتسناو شي صورة تصيفطها من التيليفون… (كتتحدث أوتوماتيكياً)",
        "mobile_received": "📸 آخر صورة وصلات من التيليفون بتاريخ **{ts}**",
    },
}


def t(key: str, lang: str = "fr", **kwargs) -> str:
    """Return translated string for `key` in `lang` (fallback to French)."""
    table = TRANSLATIONS.get(lang, TRANSLATIONS["fr"])
    text = table.get(key, TRANSLATIONS["fr"].get(key, key))
    return text.format(**kwargs) if kwargs else text
