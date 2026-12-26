# VisionGuide AI — Intelligent & Accessible Assistant for Visually Impaired People

> **“Empowering Vision Through Intelligent Speech & Sight”**  
> An accessible, modern, and reliable assistive application designed for blind and low-vision individuals using on-device computer vision, multilingual speech, and safety controls.

---

## 🌟 Key Highlights & Capabilities

- **Real-Time AI Vision:** Real camera feed object detection using **Ultralytics YOLOv8** on CPU/GPU. Detects people, furniture, stairs, obstacles, doors, and vehicles with **spatial horizontal binning (Left, Center, Right)** and proximity scale heuristics.
- **Multilingual Voice Assistant:** Spoken instructions and command parsing in **Marathi (मराठी)**, **Hindi (हिंदी)**, and **English**. Supports hands-free questions such as *"समोर काय आहे?"* (*What is in front of me?*), *"मजकूर वाचा"* (*Read this text*), and *"मदत करा"* (*Emergency SOS*).
- **Multilingual OCR Engine:** Genuine text recognition powered by **EasyOCR** with CLAHE contrast enhancement for signs, labels, packages, and books.
- **Marathi-First Accessibility:** Dedicated one-tap Marathi toggle, complete Devanagari localization, and voice synthesis support.
- **Smart Alert Modes:** Choose between **Quiet Mode** (only critical obstacles), **Balanced Mode** (debounced alerts), and **High Assistance** (continuous announcements).
- **Find My Things:** Register personal belongings (keys, white cane, wallet) with visual reference images and detect them in the camera frame using **ORB feature matching** and directional audio cues.
- **Remembered Indoor Routes:** Save auditory landmark waypoints and follow turn-by-turn auditory guides for familiar buildings.
- **Consent-Based Emergency SOS:** Clearly labeled SOS action with a 5-second audible cancellation countdown, trusted contacts manager, and automatic GPS coordinate link generation for SMS and phone dialers.
- **WCAG 2.1 AA/AAA Compliant UI:** Premium deep navy (`#0A192F`), cyan accents (`#00E5FF`), ultra-high-contrast mode, extra-large text scaling, and stereo audio haptic beeps.
- **Dual Architecture:** Immediate runnable web/PWA assistive application + full production **Native Android Project** (`android/`) with CameraX, ML Kit, and Google Play Store build files.

---

## 🚀 Quick Run Guide (Beginner-Friendly)

### 1. Run the Application
Open PowerShell or your terminal in this project folder and run:

```powershell
python vision_app.py
```

Open your browser at:
```
http://127.0.0.1:5000/
```

> **Tip:** You can access VisionGuide AI from your Android phone on the same Wi-Fi network by opening `http://<your-computer-ip>:5000/`.

---

### 2. Run Automated Verification Tests
VisionGuide AI includes an automated test suite verifying AI vision, OCR, voice command parsing, SOS dispatch, routes, and API endpoints:

```powershell
python test_visionguide.py
```

*Expected output:*
```
Ran 20 tests in ~5s
OK
```

---

## 🧭 The 10 Main Screens

| # | Screen | Description |
|---|---|---|
| **1** | **Welcome & Onboarding** | Accessible audio walkthrough, safety primer, and language setup. |
| **2** | **Home Dashboard** | Prominent "Start Live Assistance" hero button and quick feature cards. |
| **3** | **Live AI Vision** | Real-time camera stream, YOLOv8 bounding boxes, spatial Left/Center/Right tags, and voice alerts. |
| **4** | **Read Text (OCR)** | Camera capture and continuous auto-scan to read printed text aloud with uncertainty warnings. |
| **5** | **Voice Assistant** | Pulsing microphone button, live speech recognition, and hands-free voice commands. |
| **6** | **Find My Things** | Register everyday items with reference images and locate them with ORB feature matching. |
| **7** | **Indoor Landmark Routes** | Step-by-step auditory guidance for recorded indoor paths with Next/Previous step buttons. |
| **8** | **Emergency SOS** | High-contrast distress button with 5-second audible countdown and trusted contacts manager. |
| **9** | **Language & Voice Settings** | Marathi-First switch, Marathi/Hindi/English selector, and speech rate controls. |
| **10** | **Settings & Privacy** | Smart alert modes, ultra-high contrast toggle, audio haptics, and local data reset. |

---

## 📱 Google Play Store Release (Native Android)

A complete Android Studio project is ready inside the [`android/`](file:///c:/Users/Shree/Desktop/prompt%20war%20hackethon/android) folder:
- **Application ID:** `com.visionguide.ai`
- **Target SDK:** 34 (Android 14)
- **Min SDK:** 26 (Android 8.0)
- **Features:** Native CameraX lifecycle analyzer, Google Play Services ML Kit OCR, Android TextToSpeech, and TalkBack screen reader support.

### Building the Release Android App Bundle (AAB):
1. Open the `android/` folder in Android Studio.
2. Build the signed bundle:
   ```bash
   cd android
   ./gradlew bundleRelease
   ```
3. Follow the complete checklist in [`android/PLAY_STORE_GUIDE.md`](file:///c:/Users/Shree/Desktop/prompt%20war%20hackethon/android/PLAY_STORE_GUIDE.md) and [`PRIVACY_POLICY.md`](file:///c:/Users/Shree/Desktop/prompt%20war%20hackethon/PRIVACY_POLICY.md).

---

## ⚠️ Important Safety Notice

> **Safety Disclaimer:** VisionGuide AI is an assistive visual aid, **not a replacement for a white cane, guide dog, or established physical mobility training**. Computer vision models and visual feature matching can be affected by lighting, lens cleanliness, camera angle, and hardware limitations. Users must always prioritize their physical senses and use their primary mobility aids.
