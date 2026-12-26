"""
VisionGuide AI — Voice Command Smoke Test
Tests the full intent-recognition → action-mapping pipeline for all 16 command categories.
"""
import urllib.request
import json

BASE = "http://127.0.0.1:5000"
PASS = 0
FAIL = 0

cases = [
    ("hello visionguide",        "en", "greeting",           "confirm_listening"),
    ("open camera",              "en", "open_camera",         "switch_screen"),
    ("what is in front of me",   "en", "vision_scan",         "analyze_camera_frame"),
    ("read this text",           "en", "ocr_read",            "trigger_ocr_reading"),
    ("help",                     "en", "help",                "show_help"),
    ("emergency help",           "en", "emergency_sos",       "trigger_sos"),
    ("cancel",                   "en", "cancel_action",       "cancel_sos"),
    ("go back",                  "en", "nav_back",            "go_back"),
    ("repeat that",              "en", "repeat_last",         "repeat_speech"),
    ("speak slower",             "en", "speak_slower",        "change_speech_rate"),
    ("speak faster",             "en", "speak_faster",        "change_speech_rate"),
    ("find the door",            "en", "find_door",           "find_object"),
    ("find my keys",             "en", "find_items",          "switch_screen"),
    ("change language to marathi", "en", "change_language_mr", "set_language"),
    ("go to home",               "en", "nav_home",            "switch_screen"),
    ("open voice assistant",     "en", "nav_voice",           "switch_screen"),
    # Marathi
    ("\u0938\u092e\u094b\u0930 \u0915\u093e\u092f \u0906\u0939\u0947", "mr", "vision_scan", "analyze_camera_frame"),
    ("\u0915\u0945\u092e\u0947\u0930\u093e \u0938\u0941\u0930\u0942 \u0915\u0930", "mr", "open_camera", "switch_screen"),
    # Hindi
    ("\u0915\u0948\u092e\u0930\u093e \u0916\u094b\u0932\u094b", "hi", "open_camera", "switch_screen"),
    ("\u0938\u093e\u092e\u0928\u0947 \u0915\u094d\u092f\u093e \u0939\u0948", "hi", "vision_scan", "analyze_camera_frame"),
]

print("=" * 80)
print("VisionGuide AI — Voice Command Smoke Test")
print("=" * 80)

for query, lang, expect_intent, expect_action in cases:
    payload = json.dumps({"query": query, "lang": lang}).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}/api/voice-command",
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8"}
    )
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
        intent_ok = data["intent"] == expect_intent
        action_ok = data.get("action", {}).get("action") == expect_action
        status = "PASS" if (intent_ok and action_ok) else "FAIL"
        if status == "PASS":
            PASS += 1
        else:
            FAIL += 1
        action_got = data.get("action", {}).get("action", "—")
        print(f"{status} | lang={lang} | query={repr(query)[:38]:40s} | intent={data['intent']:22s} | action={action_got}")
    except Exception as e:
        FAIL += 1
        print(f"ERROR | {repr(query)[:38]} => {e}")

print()
print(f"=== Results: {PASS} PASSED, {FAIL} FAILED out of {PASS + FAIL} ===")
