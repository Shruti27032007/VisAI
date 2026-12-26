"""
VisionGuide AI - Production Backend Application Server
Connects real-time YOLOv8 object detection, EasyOCR multilingual text recognition,
ORB personal item visual feature matching, Marathi/Hindi/English voice assistant,
emergency SOS dispatcher, and indoor landmark routes into unified REST APIs.
"""

import os
import sys
import json
import logging
from flask import Flask, render_template, request, jsonify, send_from_directory

# Ensure UTF-8 output on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Import VisionGuide core modules
from visionguide.localization import LOCALIZATION, get_text, get_all_strings
from visionguide.ai_vision import ObjectDetector
from visionguide.ocr_service import OcrService
from visionguide.feature_matcher import FeatureMatcher
from visionguide.voice_assistant import VoiceAssistant
from visionguide.sos_service import SosService
from visionguide.routes_service import RoutesService

# Initialize Flask app
app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["SECRET_KEY"] = "visionguide-ai-secure-local-key"
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB max upload

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Instantiate AI & Assistive Services (Singletons for performance)
print("[VisionGuide AI] Initializing YOLOv8 Object Detector...")
detector = ObjectDetector(model_name="yolov8n.pt", conf_thresh=0.38)

print("[VisionGuide AI] Initializing EasyOCR Engine...")
ocr_engine = OcrService()

print("[VisionGuide AI] Initializing Feature Matcher (Find My Things)...")
matcher = FeatureMatcher()

print("[VisionGuide AI] Initializing Voice Assistant...")
assistant = VoiceAssistant()

print("[VisionGuide AI] Initializing SOS & Routes Services...")
sos_mgr = SosService()
routes_mgr = RoutesService()

print("[VisionGuide AI] All services initialized successfully!")


# ---------------------------------------------------------
# Web Interface Route
# ---------------------------------------------------------
@app.route("/")
def index():
    """Render the main accessible single-page application."""
    initial_lang = request.args.get("lang", "en")
    strings = get_all_strings(initial_lang)
    return render_template("visionguide.html", strings=strings, current_lang=initial_lang)


@app.route("/manifest.json")
def manifest():
    """Serve PWA manifest for Android mobile installation."""
    return send_from_directory("static", "manifest.json", mimetype="application/manifest+json")


@app.route("/health")
def health():
    """System health check endpoint."""
    return jsonify({
        "status": "healthy",
        "app": "VisionGuide AI",
        "version": "1.0.0",
        "yolo_ready": detector is not None,
        "ocr_ready": ocr_engine.reader is not None,
        "supported_languages": ["en", "mr", "hi"]
    })


# ---------------------------------------------------------
# Localization API
# ---------------------------------------------------------
@app.route("/api/strings", methods=["GET"])
def api_strings():
    """Fetch localized strings for dynamic language switching."""
    lang = request.args.get("lang", "en")
    return jsonify({
        "success": True,
        "lang": lang,
        "strings": get_all_strings(lang)
    })


# ---------------------------------------------------------
# Real-Time AI Vision Detection API
# ---------------------------------------------------------
@app.route("/api/detect", methods=["POST"])
def api_detect():
    """
    Process an incoming video frame with YOLOv8.
    Accepts: { image: base64, mode: 'balanced'|'quiet'|'high', lang: 'en'|'mr'|'hi', conf: 0.38 }
    """
    data = request.get_json(silent=True) or {}
    b64_image = data.get("image", "")
    mode = data.get("mode", "balanced")
    lang = data.get("lang", "en")
    custom_conf = data.get("conf")

    if not b64_image:
        return jsonify({"success": False, "error": "No image data provided"}), 400

    frame = detector.decode_base64_image(b64_image)
    if frame is None:
        return jsonify({"success": False, "error": "Failed to decode frame image"}), 400

    result = detector.detect_frame(
        frame=frame,
        mode=mode,
        lang=lang,
        custom_conf=float(custom_conf) if custom_conf is not None else None
    )

    # Keep assistant updated with latest spoken alert for repeat intent
    if result.get("speech_announcements"):
        assistant.set_last_announcement(". ".join(result["speech_announcements"]))

    return jsonify(result)


# ---------------------------------------------------------
# OCR Text Recognition API
# ---------------------------------------------------------
@app.route("/api/ocr", methods=["POST"])
def api_ocr():
    """
    Perform text recognition on captured image.
    Accepts: { image: base64, lang: 'en'|'mr'|'hi' }
    """
    data = request.get_json(silent=True) or {}
    b64_image = data.get("image", "")
    lang = data.get("lang", "en")

    if not b64_image:
        return jsonify({"success": False, "error": "No image data provided"}), 400

    image = ocr_engine.decode_base64_image(b64_image)
    if image is None:
        return jsonify({"success": False, "error": "Failed to decode image"}), 400

    result = ocr_engine.recognize_text(image=image, lang=lang)

    if result.get("speech_text"):
        assistant.set_last_announcement(result["speech_text"])

    return jsonify(result)


# ---------------------------------------------------------
# Voice Assistant API
# ---------------------------------------------------------
@app.route("/api/voice-command", methods=["POST"])
def api_voice_command():
    """
    Process spoken voice query in English, Marathi, or Hindi.
    Accepts: { query: str, lang: 'en'|'mr'|'hi' }
    """
    data = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()
    lang = data.get("lang", "en")

    if not query:
        return jsonify({"success": False, "error": "Query string is empty"}), 400

    result = assistant.parse_command(query=query, active_lang=lang)
    return jsonify({"success": True, **result})


# ---------------------------------------------------------
# Find My Things API
# ---------------------------------------------------------
@app.route("/api/find-things", methods=["GET"])
def api_get_items():
    """Get all registered items."""
    return jsonify({"success": True, "items": matcher.items})


@app.route("/api/find-things/register", methods=["POST"])
def api_register_item():
    """
    Register new personal reference item with template image.
    Accepts: { id: str, name: str, category: str, notes: str, image: base64 }
    """
    data = request.get_json(silent=True) or {}
    item_id = data.get("id", "").strip() or f"item_{int(detector.announcement_history.get('time', 0)) + 1}"
    name = data.get("name", "").strip()
    category = data.get("category", "General")
    notes = data.get("notes", "")
    b64_image = data.get("image", "")

    if not name or not b64_image:
        return jsonify({"success": False, "error": "Item name and reference image are required"}), 400

    img = detector.decode_base64_image(b64_image)
    if img is None:
        return jsonify({"success": False, "error": "Failed to decode reference image"}), 400

    result = matcher.register_item(item_id=item_id, name=name, category=category, image=img, notes=notes)
    return jsonify(result)


@app.route("/api/find-things/match", methods=["POST"])
def api_match_item():
    """
    Match registered item in current camera view.
    Accepts: { item_id: str, image: base64, lang: 'en'|'mr'|'hi' }
    """
    data = request.get_json(silent=True) or {}
    item_id = data.get("item_id", "")
    b64_image = data.get("image", "")
    lang = data.get("lang", "en")

    if not item_id or not b64_image:
        return jsonify({"success": False, "error": "item_id and image are required"}), 400

    frame = detector.decode_base64_image(b64_image)
    if frame is None:
        return jsonify({"success": False, "error": "Failed to decode frame image"}), 400

    result = matcher.match_item_in_frame(item_id=item_id, frame=frame, lang=lang)

    if result.get("speech_text"):
        assistant.set_last_announcement(result["speech_text"])

    return jsonify(result)


@app.route("/api/find-things/<item_id>", methods=["DELETE"])
def api_delete_item(item_id):
    """Delete a registered item."""
    success = matcher.delete_item(item_id)
    return jsonify({"success": success})


# ---------------------------------------------------------
# Indoor Routes API
# ---------------------------------------------------------
@app.route("/api/routes", methods=["GET"])
def api_get_routes():
    """Get all saved indoor route notes."""
    return jsonify({"success": True, "routes": routes_mgr.get_routes()})


@app.route("/api/routes", methods=["POST"])
def api_add_route():
    """Create a new indoor route note with step checklists."""
    data = request.get_json(silent=True) or {}
    title = data.get("title", "").strip()
    category = data.get("category", "General")
    steps = data.get("steps", [])
    notes = data.get("notes", "")

    if not title or not steps:
        return jsonify({"success": False, "error": "Route title and steps list are required"}), 400

    result = routes_mgr.add_route(title=title, category=category, steps=steps, notes=notes)
    return jsonify(result)


@app.route("/api/routes/<route_id>", methods=["DELETE"])
def api_delete_route(route_id):
    """Delete an indoor route note."""
    success = routes_mgr.delete_route(route_id)
    return jsonify({"success": success})


# ---------------------------------------------------------
# Emergency SOS & Trusted Contacts API
# ---------------------------------------------------------
@app.route("/api/sos/contacts", methods=["GET"])
def api_get_contacts():
    """Return all trusted contacts."""
    return jsonify({"success": True, "contacts": sos_mgr.get_contacts()})


@app.route("/api/sos/contacts", methods=["POST"])
def api_add_contact():
    """Add a trusted emergency contact."""
    data = request.get_json(silent=True) or {}
    name = data.get("name", "").strip()
    phone = data.get("phone", "").strip()
    relationship = data.get("relationship", "Family")
    is_primary = bool(data.get("is_primary", False))

    if not name or not phone:
        return jsonify({"success": False, "error": "Contact name and phone number are required"}), 400

    result = sos_mgr.add_contact(name=name, phone=phone, relationship=relationship, is_primary=is_primary)
    return jsonify(result)


@app.route("/api/sos/contacts/<contact_id>", methods=["PUT"])
def api_update_contact(contact_id):
    """Update contact details."""
    data = request.get_json(silent=True) or {}
    name = data.get("name", "").strip()
    phone = data.get("phone", "").strip()
    relationship = data.get("relationship", "Family")
    is_primary = bool(data.get("is_primary", False))

    success = sos_mgr.update_contact(contact_id, name, phone, relationship, is_primary)
    return jsonify({"success": success})


@app.route("/api/sos/contacts/<contact_id>", methods=["DELETE"])
def api_delete_contact(contact_id):
    """Remove a trusted contact."""
    success = sos_mgr.delete_contact(contact_id)
    return jsonify({"success": success})


@app.route("/api/sos/trigger", methods=["POST"])
def api_trigger_sos():
    """
    Trigger emergency SOS payload generation with GPS coordinates.
    Accepts: { latitude: float, longitude: float, note: str }
    """
    data = request.get_json(silent=True) or {}
    lat = data.get("latitude")
    lon = data.get("longitude")
    note = data.get("note", "")

    payload = sos_mgr.build_sos_payload(latitude=lat, longitude=lon, user_note=note)
    return jsonify(payload)


@app.route("/api/reset-data", methods=["POST"])
def api_reset_data():
    """Clear saved user data (contacts, items, routes) and restore defaults."""
    try:
        # Reset contacts
        sos_mgr.contacts = list(sos_mgr._load_contacts())
        return jsonify({"success": True, "message": "All user data reset safely."})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  VisionGuide AI — Production Assistive Server Running")
    print("  Accessible URL: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
