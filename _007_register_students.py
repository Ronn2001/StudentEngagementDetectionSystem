"""
_007_register_students.py — Student Registration System

Captures a face snapshot for each student and stores:
  - Roll number
  - Name
  - Face embedding (128-d from face_recognition library)
  - Thumbnail image

All data saved to outputs/students/registry.json
Thumbnails saved to outputs/students/thumbs/<roll>.jpg

Usage:
    python _007_register_students.py              # interactive menu
    python _007_register_students.py --list       # list registered students
    python _007_register_students.py --delete R001  # remove a student
    python _007_register_students.py --export       # export registry to CSV

Requirements:
    pip install face_recognition opencv-python
    (face_recognition requires dlib — on Windows: pip install dlib‑<version>.whl first)
    Fallback: if face_recognition unavailable, stores face bbox only (no recognition).
"""

import cv2
import json
import os
import time
import argparse
import numpy as np
from datetime import datetime

REGISTRY_DIR  = "outputs/students"
THUMB_DIR     = os.path.join(REGISTRY_DIR, "thumbs")
REGISTRY_FILE = os.path.join(REGISTRY_DIR, "registry.json")

os.makedirs(REGISTRY_DIR, exist_ok=True)
os.makedirs(THUMB_DIR, exist_ok=True)

# Try to import face_recognition; fall back gracefully
try:
    import face_recognition as fr
    FR_AVAILABLE = True
except ImportError:
    FR_AVAILABLE = False
    print("⚠️  face_recognition not installed.")
    print("   Install: pip install face_recognition")
    print("   Falling back to OpenCV face detection (no identity matching).\n")

# OpenCV fallback detector
_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_cascade = cv2.CascadeClassifier(_cascade_path)

C_GREEN  = (0,   200, 100)
C_ORANGE = (0,   165, 255)
C_RED    = (30,   50, 220)
C_WHITE  = (220, 220, 220)
C_GRAY   = (120, 120, 120)


# ── Registry I/O ──────────────────────────────────────────────────────────────
def load_registry():
    if not os.path.exists(REGISTRY_FILE):
        return {}
    with open(REGISTRY_FILE) as f:
        return json.load(f)


def save_registry(reg):
    with open(REGISTRY_FILE, "w") as f:
        json.dump(reg, f, indent=2)


def list_students(reg):
    if not reg:
        print("No students registered yet.")
        return
    print(f"\n{'Roll':<12} {'Name':<25} {'Registered':<22} {'Has Embedding'}")
    print("-" * 72)
    for roll, s in sorted(reg.items()):
        has_emb = "✅" if s.get("embedding") else "❌ (no face_recognition)"
        print(f"  {roll:<10} {s['name']:<25} {s['registered_at']:<22} {has_emb}")
    print(f"\nTotal: {len(reg)} students")


# ── Face capture UI ───────────────────────────────────────────────────────────
def capture_face(roll, name):
    """
    Opens webcam, shows live feed with face detection guide,
    captures on SPACE. Returns (embedding_list_or_None, thumbnail_bgr).
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam"); return None, None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)

    print(f"\n  Registering: {roll} — {name}")
    print("  Position face in the green circle.")
    print("  SPACE = capture  |  R = retry  |  Q = cancel\n")

    captured_emb   = None
    captured_thumb = None
    status_msg     = "Position your face and press SPACE"
    status_col     = C_WHITE
    countdown      = None
    t_count        = None

    while True:
        ret, frame = cap.read()
        if not ret: break
        h, w = frame.shape[:2]
        disp = frame.copy()

        # Guide circle
        cx, cy, r = w//2, h//2, min(w,h)//3
        cv2.circle(disp, (cx, cy), r, C_GREEN, 2)
        cv2.circle(disp, (cx, cy), r+2, (0,0,0), 1)

        # Face detection preview
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = _cascade.detectMultiScale(gray, 1.1, 5, minSize=(80,80))
        face_in_circle = False
        for (fx, fy, fw, fh) in faces:
            fcx, fcy = fx + fw//2, fy + fh//2
            dist = np.sqrt((fcx - cx)**2 + (fcy - cy)**2)
            in_circle = dist < r * 0.7
            col = C_GREEN if in_circle else C_ORANGE
            cv2.rectangle(disp, (fx, fy), (fx+fw, fy+fh), col, 2)
            if in_circle: face_in_circle = True

        # Header
        cv2.rectangle(disp, (0,0), (w,55), (20,20,20), -1)
        cv2.putText(disp, f"Registering: {roll}  —  {name}",
                    (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                    C_WHITE, 1, cv2.LINE_AA)

        # Status
        cv2.rectangle(disp, (0, h-50), (w, h), (20,20,20), -1)
        cv2.putText(disp, status_msg,
                    (12, h-18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    status_col, 1, cv2.LINE_AA)
        cv2.putText(disp, "SPACE:capture  R:retry  Q:cancel",
                    (w-280, h-18), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    C_GRAY, 1, cv2.LINE_AA)

        # Face hint
        if not face_in_circle and len(faces) == 0:
            cv2.putText(disp, "No face detected",
                        (cx-90, cy+r+30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, C_RED, 1, cv2.LINE_AA)

        cv2.imshow("ClassSense — Student Registration", disp)
        k = cv2.waitKey(1) & 0xFF

        if k == ord("q"):
            break

        if k == ord("r"):
            captured_emb   = None
            captured_thumb = None
            status_msg     = "Retrying — position face and press SPACE"
            status_col     = C_WHITE

        if k == 32:   # SPACE
            # Attempt embedding extraction
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            emb = None

            if FR_AVAILABLE:
                locs = fr.face_locations(rgb, model="hog")
                if not locs:
                    status_msg = "❌ No face found — move closer and retry (R)"
                    status_col = C_RED
                    continue
                if len(locs) > 1:
                    status_msg = "❌ Multiple faces — only one student at a time (R)"
                    status_col = C_RED
                    continue
                encs = fr.face_encodings(rgb, locs)
                if encs:
                    emb = encs[0].tolist()

            # Crop thumbnail
            if len(faces) > 0:
                fx, fy, fw, fh = faces[0]
                pad = int(min(fw, fh) * 0.25)
                x1 = max(0, fx - pad); y1 = max(0, fy - pad)
                x2 = min(w, fx+fw+pad); y2 = min(h, fy+fh+pad)
                thumb = frame[y1:y2, x1:x2]
            else:
                # Use circle region
                x1 = max(0, cx-r); y1 = max(0, cy-r)
                x2 = min(w, cx+r); y2 = min(h, cy+r)
                thumb = frame[y1:y2, x1:x2]

            captured_emb   = emb
            captured_thumb = thumb

            if FR_AVAILABLE and emb is None:
                status_msg = "⚠️  Captured (no embedding — try better lighting)"
                status_col = C_ORANGE
            else:
                status_msg = "✅ Captured! Press SPACE again to confirm or R to retry"
                status_col = C_GREEN

            # Show captured frame briefly
            confirm_disp = disp.copy()
            cv2.rectangle(confirm_disp, (0,0), (w,h), C_GREEN, 6)
            cv2.imshow("ClassSense — Student Registration", confirm_disp)
            cv2.waitKey(600)

    cap.release()
    cv2.destroyAllWindows()
    return captured_emb, captured_thumb


# ── Registration flow ─────────────────────────────────────────────────────────
def register_student():
    reg = load_registry()

    print("\n" + "="*50)
    print("  STUDENT REGISTRATION")
    print("="*50)

    roll = input("  Enter Roll Number (e.g. R001): ").strip().upper()
    if not roll:
        print("Roll number cannot be empty."); return

    if roll in reg:
        print(f"\n  ⚠️  {roll} is already registered: {reg[roll]['name']}")
        ow = input("  Overwrite? (y/N): ").strip().lower()
        if ow != "y":
            print("  Cancelled."); return

    name = input("  Enter Student Name: ").strip()
    if not name:
        print("Name cannot be empty."); return

    emb, thumb = capture_face(roll, name)

    if thumb is None:
        print("  Registration cancelled — no face captured.")
        return

    # Save thumbnail
    thumb_path = os.path.join(THUMB_DIR, f"{roll}.jpg")
    thumb_resized = cv2.resize(thumb, (120, 120))
    cv2.imwrite(thumb_path, thumb_resized)

    # Save to registry
    reg[roll] = {
        "roll"          : roll,
        "name"          : name,
        "embedding"     : emb,          # None if face_recognition unavailable
        "thumb_path"    : thumb_path,
        "registered_at" : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_registry(reg)

    print(f"\n  ✅ Registered: {roll} — {name}")
    if emb:
        print(f"     Face embedding saved ({len(emb)} dimensions)")
    else:
        print(f"     ⚠️  No embedding — recognition will use bbox position only")
    print(f"     Thumbnail: {thumb_path}")


def delete_student(roll):
    reg = load_registry()
    roll = roll.upper()
    if roll not in reg:
        print(f"Roll {roll} not found."); return
    name = reg[roll]["name"]
    thumb = reg[roll].get("thumb_path","")
    del reg[roll]
    save_registry(reg)
    if thumb and os.path.exists(thumb):
        os.remove(thumb)
    print(f"Deleted: {roll} — {name}")


def export_registry_csv():
    reg = load_registry()
    if not reg:
        print("No students registered."); return
    path = os.path.join(REGISTRY_DIR, "students_export.csv")
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["roll","name","registered_at","has_embedding"])
        w.writeheader()
        for s in sorted(reg.values(), key=lambda x: x["roll"]):
            w.writerow({
                "roll"          : s["roll"],
                "name"          : s["name"],
                "registered_at" : s["registered_at"],
                "has_embedding" : "yes" if s.get("embedding") else "no",
            })
    print(f"Exported → {path}")


# ── Interactive menu ──────────────────────────────────────────────────────────
def menu():
    while True:
        reg = load_registry()
        print(f"\n{'='*50}")
        print(f"  ClassSense — Student Registry  ({len(reg)} students)")
        print(f"{'='*50}")
        print("  1. Register new student")
        print("  2. List all students")
        print("  3. Delete a student")
        print("  4. Export registry to CSV")
        print("  5. Exit")
        choice = input("\n  Choice: ").strip()

        if choice == "1":
            register_student()
        elif choice == "2":
            list_students(reg)
        elif choice == "3":
            roll = input("  Roll number to delete: ").strip()
            delete_student(roll)
        elif choice == "4":
            export_registry_csv()
        elif choice == "5":
            break
        else:
            print("  Invalid choice.")

# ── Geometry signature for face recognition (no external deps) ────────────────
N_SIG = 32   # signature vector length

def compute_signature(lms, w, h):
    """
    Compute a compact geometry signature from face landmarks.
    Used for identity matching without face_recognition library.
    Returns normalized numpy array of length N_SIG.
    """
    import numpy as np

    def pt(idx):
        return np.array([lms[idx].x * w, lms[idx].y * h])

    # Key landmark pairs — distances normalized by inter-ocular distance
    left_eye_c  = np.mean([pt(i) for i in [33, 133]], axis=0)
    right_eye_c = np.mean([pt(i) for i in [362, 263]], axis=0)
    iod = np.linalg.norm(right_eye_c - left_eye_c) + 1e-6

    nose_tip  = pt(4)
    chin      = pt(152)
    mouth_l   = pt(61)
    mouth_r   = pt(291)
    l_ear     = pt(234)
    r_ear     = pt(454)
    forehead  = pt(10)
    l_brow_c  = np.mean([pt(i) for i in [336, 296, 334]], axis=0)
    r_brow_c  = np.mean([pt(i) for i in [107,  66, 105]], axis=0)

    face_c = (left_eye_c + right_eye_c) / 2.0

    # Build feature vector of normalized distances and ratios
    sig = np.array([
        np.linalg.norm(nose_tip  - face_c)    / iod,
        np.linalg.norm(chin      - face_c)    / iod,
        np.linalg.norm(mouth_l   - mouth_r)   / iod,
        np.linalg.norm(l_ear     - r_ear)     / iod,
        np.linalg.norm(forehead  - face_c)    / iod,
        np.linalg.norm(l_brow_c  - left_eye_c)  / iod,
        np.linalg.norm(r_brow_c  - right_eye_c) / iod,
        np.linalg.norm(nose_tip  - chin)      / iod,
        np.linalg.norm(mouth_l   - face_c)    / iod,
        np.linalg.norm(mouth_r   - face_c)    / iod,
        (nose_tip[0]  - face_c[0]) / iod,
        (nose_tip[1]  - face_c[1]) / iod,
        (chin[1]      - face_c[1]) / iod,
        (forehead[1]  - face_c[1]) / iod,
        (l_brow_c[1]  - left_eye_c[1])  / iod,
        (r_brow_c[1]  - right_eye_c[1]) / iod,
        np.linalg.norm(mouth_l   - chin)      / iod,
        np.linalg.norm(mouth_r   - chin)      / iod,
        np.linalg.norm(l_brow_c  - nose_tip)  / iod,
        np.linalg.norm(r_brow_c  - nose_tip)  / iod,
        np.linalg.norm(l_ear     - nose_tip)  / iod,
        np.linalg.norm(r_ear     - nose_tip)  / iod,
        np.linalg.norm(forehead  - nose_tip)  / iod,
        np.linalg.norm(l_ear     - chin)      / iod,
        np.linalg.norm(r_ear     - chin)      / iod,
        (left_eye_c[1]  - forehead[1]) / iod,
        (right_eye_c[1] - forehead[1]) / iod,
        np.linalg.norm(left_eye_c  - nose_tip) / iod,
        np.linalg.norm(right_eye_c - nose_tip) / iod,
        np.linalg.norm(left_eye_c  - chin)     / iod,
        np.linalg.norm(right_eye_c - chin)     / iod,
        np.linalg.norm(l_brow_c    - r_brow_c) / iod,
    ], dtype=np.float64)

    norm = np.linalg.norm(sig)
    return sig / norm if norm > 0 else sig


def signature_similarity(sig_a, sig_b_normalized):
    """Cosine similarity between two signatures. sig_b must be pre-normalized."""
    norm_a = np.linalg.norm(sig_a)
    if norm_a == 0:
        return 0.0
    return float(np.dot(sig_a / norm_a, sig_b_normalized))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--list",   action="store_true")
    parser.add_argument("--delete", metavar="ROLL")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    if args.list:
        list_students(load_registry())
    elif args.delete:
        delete_student(args.delete)
    elif args.export:
        export_registry_csv()
    else:
        menu()