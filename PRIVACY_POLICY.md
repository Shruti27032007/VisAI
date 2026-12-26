# Privacy Policy for VisionGuide AI

**Last Updated:** October 2026  
**Application ID:** `com.visionguide.ai`  

VisionGuide AI ("we", "our", or "the app") is committed to protecting your privacy. This Privacy Policy explains our practices regarding data collection, processing, and protection when you use the VisionGuide AI mobile application.

---

## 1. On-Device Processing & Zero Data Monetization

VisionGuide AI is built from the ground up to respect user privacy and security:
- **No Account Required:** You do not need an account, email address, or phone number to use VisionGuide AI.
- **On-Device Artificial Intelligence:** Object detection (YOLOv8) and Optical Character Recognition (OCR) execute directly on your physical hardware. Video frames from your camera are processed ephemerally in volatile memory (RAM) and are **never saved to permanent disk or transmitted to external remote servers**.
- **No Advertising or Tracking:** VisionGuide AI does not contain advertisements, third-party advertising trackers, or user behavioral analytics.

---

## 2. Permissions & How They Are Used

VisionGuide AI requests only the minimum permissions necessary to deliver assistive features:

### A. Camera (`CAMERA`)
- **Purpose:** Used strictly to provide live video frames for real-time obstacle detection, reading signs, and finding registered personal belongings.
- **Storage:** No photos or videos are stored or uploaded without your explicit action.

### B. Microphone (`RECORD_AUDIO`)
- **Purpose:** Used to recognize spoken hands-free commands in Marathi, Hindi, and English.
- **Storage:** Audio streams are parsed ephemerally and are never recorded or stored.

### C. Location (`ACCESS_FINE_LOCATION`)
- **Purpose:** When the user explicitly activates the **Emergency SOS** feature, the device's GPS latitude and longitude are formatted into a Google Maps link.
- **Sharing:** This coordinate link is sent exclusively to the user's pre-configured trusted contacts via SMS. We do not receive, log, or track your location.

### D. SMS & Telephone (`SEND_SMS`, `CALL_PHONE`)
- **Purpose:** Used exclusively during confirmed Emergency SOS triggers to notify your chosen emergency contacts.
- **Protection:** Includes a 5-second audible cancellation countdown to prevent accidental dispatches.

---

## 3. Local Data Storage & User Control

The application stores trusted contacts and landmark route notes locally on your device in standard application storage (`data/`).
You can erase all saved personal contacts, reference templates, and route notes at any time by navigating to **Settings -> Clear Saved Data**.

---

## 4. Children's Privacy

VisionGuide AI does not knowingly collect or solicit personal data from children under the age of 13.

---

## 5. Contact Us

If you have questions about this Privacy Policy or accessibility feedback, please open an issue in the project's repository.
