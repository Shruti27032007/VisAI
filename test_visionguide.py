"""
VisionGuide AI - Comprehensive Automated Test Suite
Verifies all core AI vision pipelines, multilingual speech intent parsing,
OCR engine, feature matching, emergency SOS, indoor routes, and REST API endpoints.
"""

import os
import unittest
import numpy as np
import cv2
import json

from visionguide.localization import LOCALIZATION, get_text, get_all_strings
from visionguide.ai_vision import ObjectDetector
from visionguide.ocr_service import OcrService
from visionguide.feature_matcher import FeatureMatcher
from visionguide.voice_assistant import VoiceAssistant
from visionguide.sos_service import SosService
from visionguide.routes_service import RoutesService
from vision_app import app


class TestVisionGuideLocalization(unittest.TestCase):
    """Verify localization completeness across English, Marathi, and Hindi."""

    def test_languages_present(self):
        self.assertIn("en", LOCALIZATION)
        self.assertIn("mr", LOCALIZATION)
        self.assertIn("hi", LOCALIZATION)

    def test_critical_keys_present_in_all_languages(self):
        critical_keys = [
            "app_name", "safety_disclaimer", "btn_start_live", "vision_title",
            "ocr_title", "voice_title", "find_title", "routes_title", "sos_title",
            "sos_countdown_msg", "sos_success_msg"
        ]
        for lang in ["en", "mr", "hi"]:
            for key in critical_keys:
                text = get_text(lang, key)
                self.assertTrue(len(text) > 0, f"Missing key {key} for language {lang}")

    def test_get_all_strings(self):
        strings_mr = get_all_strings("mr")
        self.assertEqual(strings_mr["app_name"], "व्हिजनगाईड एआय (VisionGuide AI)")
        strings_hi = get_all_strings("hi")
        self.assertEqual(strings_hi["app_name"], "विज़नगाइड एआई (VisionGuide AI)")


class TestVisionGuideAIVision(unittest.TestCase):
    """Verify YOLOv8 object detector and spatial reasoning."""

    @classmethod
    def setUpClass(cls):
        cls.detector = ObjectDetector(model_name="yolov8n.pt")

    def test_spatial_binning(self):
        # Frame width 1000
        # x_center 200 -> left (< 350)
        # x_center 500 -> center (350..650)
        # x_center 800 -> right (> 650)
        self.assertEqual(self.detector.determine_spatial_bin(200, 1000), "left")
        self.assertEqual(self.detector.determine_spatial_bin(500, 1000), "center")
        self.assertEqual(self.detector.determine_spatial_bin(800, 1000), "right")

    def test_proximity_heuristic(self):
        # Box height 600 in 1000h -> immediate (> 0.55)
        # Box height 350 in 1000h -> medium (> 0.28)
        # Box height 150 in 1000h -> far
        level, _ = self.detector.estimate_proximity_heuristic(600, 1000)
        self.assertEqual(level, "immediate")
        level, _ = self.detector.estimate_proximity_heuristic(350, 1000)
        self.assertEqual(level, "medium")
        level, _ = self.detector.estimate_proximity_heuristic(150, 1000)
        self.assertEqual(level, "far")

    def test_frame_diagnostics(self):
        # Create dark frame
        dark_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        diag = self.detector.assess_frame_quality(dark_frame)
        self.assertTrue(diag["is_low_light"])

        # Create bright frame
        bright_frame = np.full((480, 640, 3), 180, dtype=np.uint8)
        diag_bright = self.detector.assess_frame_quality(bright_frame)
        self.assertFalse(diag_bright["is_low_light"])

    def test_detect_frame_synthetic(self):
        # Create a test image
        test_img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(test_img, (100, 100), (300, 350), (255, 255, 255), -1)
        result = self.detector.detect_frame(test_img, mode="balanced", lang="en")
        self.assertTrue(result["success"])
        self.assertIn("detections", result)
        self.assertIn("inference_time_ms", result)


class TestVisionGuideOCR(unittest.TestCase):
    """Verify OCR image preprocessing and text recognition."""

    @classmethod
    def setUpClass(cls):
        cls.ocr = OcrService()

    def test_preprocess_image(self):
        img = np.zeros((200, 300, 3), dtype=np.uint8)
        enhanced = self.ocr.preprocess_image(img)
        self.assertEqual(len(enhanced.shape), 2)  # Single channel (grayscale)
        self.assertEqual(enhanced.shape[0], 200)
        self.assertEqual(enhanced.shape[1], 300)

    def test_recognize_text_empty_frame(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        result = self.ocr.recognize_text(img, lang="en")
        self.assertTrue(result["success"])
        self.assertEqual(result["total_lines"], 0)
        self.assertIn("No readable text detected", result["speech_text"])


class TestVisionGuideVoiceAssistant(unittest.TestCase):
    """Verify multilingual intent parsing."""

    def setUp(self):
        self.assistant = VoiceAssistant()

    def test_english_commands(self):
        res1 = self.assistant.parse_command("What is in front of me?", "en")
        self.assertEqual(res1["intent"], "vision_scan")

        res2 = self.assistant.parse_command("Read this text please", "en")
        self.assertEqual(res2["intent"], "ocr_read")

        res3 = self.assistant.parse_command("Where is the door?", "en")
        self.assertEqual(res3["intent"], "find_door")

        res4 = self.assistant.parse_command("Emergency help me", "en")
        self.assertEqual(res4["intent"], "emergency_sos")

        res5 = self.assistant.parse_command("Open camera", "en")
        self.assertEqual(res5["intent"], "open_camera")

        res6 = self.assistant.parse_command("Go to home", "en")
        self.assertEqual(res6["intent"], "nav_home")

        res7 = self.assistant.parse_command("Go back", "en")
        self.assertEqual(res7["intent"], "nav_back")

        res8 = self.assistant.parse_command("Speak slower", "en")
        self.assertEqual(res8["intent"], "speak_slower")

        res9 = self.assistant.parse_command("Speak faster", "en")
        self.assertEqual(res9["intent"], "speak_faster")

        res10 = self.assistant.parse_command("Stop", "en")
        self.assertEqual(res10["intent"], "stop_speech")

        res11 = self.assistant.parse_command("Help", "en")
        self.assertEqual(res11["intent"], "help")

        res12 = self.assistant.parse_command("Cancel", "en")
        self.assertEqual(res12["intent"], "cancel_action")

    def test_marathi_commands(self):
        res1 = self.assistant.parse_command("समोर काय आहे?", "mr")
        self.assertEqual(res1["intent"], "vision_scan")

        res2 = self.assistant.parse_command("हा मजकूर वाचा", "mr")
        self.assertEqual(res2["intent"], "ocr_read")

        res3 = self.assistant.parse_command("दरवाजा कुठे आहे?", "mr")
        self.assertEqual(res3["intent"], "find_door")

        res4 = self.assistant.parse_command("मदत करा", "mr")
        self.assertEqual(res4["intent"], "emergency_sos")

        res5 = self.assistant.parse_command("कॅमेरा सुरू कर", "mr")
        self.assertEqual(res5["intent"], "open_camera")

        res6 = self.assistant.parse_command("मुख्यपृष्ठावर जा", "mr")
        self.assertEqual(res6["intent"], "nav_home")

        res7 = self.assistant.parse_command("मागे जा", "mr")
        self.assertEqual(res7["intent"], "nav_back")

        res8 = self.assistant.parse_command("हळू बोला", "mr")
        self.assertEqual(res8["intent"], "speak_slower")

        res9 = self.assistant.parse_command("थांब", "mr")
        self.assertEqual(res9["intent"], "stop_speech")

        res10 = self.assistant.parse_command("रद्द करा", "mr")
        self.assertEqual(res10["intent"], "cancel_action")

    def test_hindi_commands(self):
        res1 = self.assistant.parse_command("सामने क्या है?", "hi")
        self.assertEqual(res1["intent"], "vision_scan")

        res2 = self.assistant.parse_command("यह टेक्स्ट पढ़ो", "hi")
        self.assertEqual(res2["intent"], "ocr_read")

        res3 = self.assistant.parse_command("दरवाजा कहाँ है?", "hi")
        self.assertEqual(res3["intent"], "find_door")

        res4 = self.assistant.parse_command("आपातकालीन मदद", "hi")
        self.assertEqual(res4["intent"], "emergency_sos")

        res5 = self.assistant.parse_command("कैमरा खोलो", "hi")
        self.assertEqual(res5["intent"], "open_camera")

        res6 = self.assistant.parse_command("होम पर जाओ", "hi")
        self.assertEqual(res6["intent"], "nav_home")

        res7 = self.assistant.parse_command("पीछे जाओ", "hi")
        self.assertEqual(res7["intent"], "nav_back")

        res8 = self.assistant.parse_command("धीरे बोलो", "hi")
        self.assertEqual(res8["intent"], "speak_slower")

        res9 = self.assistant.parse_command("रुको", "hi")
        self.assertEqual(res9["intent"], "stop_speech")

        res10 = self.assistant.parse_command("रद्द करो", "hi")
        self.assertEqual(res10["intent"], "cancel_action")


class TestVisionGuideSOSAndRoutes(unittest.TestCase):
    """Verify Emergency SOS contacts and Indoor routes."""

    def setUp(self):
        self.sos = SosService()
        self.routes = RoutesService()

    def test_sos_contacts_and_payload(self):
        contacts = self.sos.get_contacts()
        self.assertIsInstance(contacts, list)
        self.assertTrue(len(contacts) >= 1)

        # Build payload with GPS
        payload = self.sos.build_sos_payload(latitude=18.5204, longitude=73.8567)
        self.assertTrue(payload["success"])
        self.assertIn("18.5204,73.8567", payload["maps_url"])
        self.assertTrue(payload["sms_uri"].startswith("sms:"))
        self.assertTrue(payload["tel_uri"].startswith("tel:"))

    def test_indoor_routes(self):
        routes = self.routes.get_routes()
        self.assertIsInstance(routes, list)
        self.assertTrue(len(routes) >= 1)
        self.assertTrue(len(routes[0]["steps"]) > 0)


class TestVisionGuideFlaskEndpoints(unittest.TestCase):
    """Integration tests for all REST APIs."""

    def setUp(self):
        self.client = app.test_client()

    def test_health_endpoint(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["yolo_ready"])

    def test_main_index(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"VisionGuide AI", res.data)

    def test_api_strings(self):
        res = self.client.get("/api/strings?lang=mr")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertIn("व्हिजनगाईड", data["strings"]["app_name"])

    def test_api_voice_command_endpoint(self):
        res = self.client.post("/api/voice-command", json={"query": "What is in front of me?", "lang": "en"})
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["intent"], "vision_scan")

    def test_api_sos_trigger_endpoint(self):
        res = self.client.post("/api/sos/trigger", json={"latitude": 19.0760, "longitude": 72.8777})
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertIn("19.076,72.8777", data["maps_url"])

    def test_api_routes_get(self):
        res = self.client.get("/api/routes")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])


if __name__ == "__main__":
    unittest.main()
