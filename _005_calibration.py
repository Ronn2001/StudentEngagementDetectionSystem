"""
_05_calibration.py

Personal baseline calibration for a student.
Captures reference face geometry so all signal thresholds are
normalised to THAT person's face — not a population average.

Usage (standalone):
    python _05_calibration.py --name "Student1"

Usage (import):
    from _05_calibration import run_calibration, load_baseline
    baseline = run_calibration(student_id="stu_001")
    # then pass to FaceMeshContext:
    FaceMeshContext(..., personal_baseline=baseline)

Calibration poses captured:
  1. Neutral (resting face, looking at camera)
  2. Eyes fully open (wide awake)
  3. Eyes half-closed (drowsy)
  4. Mouth closed + relaxed
  5. Mouth wide open (yawn)
  6. Looking left
  7. Looking right
  8. Frowning
  9. Eyebrows raised

Each pose: 3-second capture → averages ~90 frames.
Total time: ~2 minutes per student.
"""

import cv2
import time
import json
import os
import numpy as np
import collections
import argparse

from _001_feature_extractor import (
    FaceMeshContext,
    eye_aspect_ratio, mouth_aspect_ratio, brow_raise, head_pose,
    LEFT_EYE, RIGHT_EYE,
)

BASELINE_DIR = "outputs/baselines"
os.makedirs(BASELINE_DIR, exist_ok=True)

# ── Poses to capture ──────────────────────────────────────────────────────────
POSES = [
    {
        "key"        : "neutral",
        "instruction": "Look straight at the camera. Relax your face.",
        "duration"   : 3,
        "color"      : (0, 200, 100),
    },
    {
        "key"        : "eyes_open",
        "instruction": "Open your eyes as wide as comfortably possible.",
        "duration"   : 3,
        "color"      : (0, 200, 100),
    },
    {
        "key"        : "eyes_drowsy",
        "instruction": "Half-close your eyes, like you are drowsy or sleepy.",
        "duration"   : 3,
        "color"      : (0, 165, 255),
    },
    {
        "key"        : "eyes_closed",
        "instruction": "Close your eyes fully (like sleeping).",
        "duration"   : 3,
        "color"      : (30, 50, 220),
    },
    {
        "key"        : "mouth_closed",
        "instruction": "Close your mouth naturally. No expression.",
        "duration"   : 3,
        "color"      : (0, 200, 100),
    },
    {
        "key"        : "mouth_yawn",
        "instruction": "Open your mouth WIDE — like a big yawn.",
        "duration"   : 3,
        "color"      : (0, 165, 255),
    },
    {
        "key"        : "looking_left",
        "instruction": "Turn your head to look to your LEFT.",
        "duration"   : 2,
        "color"      : (220, 140, 30),
    },
    {
        "key"        : "looking_right",
        "instruction": "Turn your head to look to your RIGHT.",
        "duration"   : 2,
        "color"      : (220, 140, 30),
    },
    {
        "key"        : "frown",
        "instruction": "Frown — pull your eyebrows together and down.",
        "duration"   : 3,
        "color"      : (30, 50, 220),
    },
    {
        "key"        : "brows_raised",
        "instruction": "Raise your eyebrows as high as possible (surprised look).",
        "duration"   : 3,
        "color"      : (0, 200, 100),
    },
]

C_WHITE = (220, 220, 220)
C_GRAY  = (130, 130, 130)
C_DARK  = (20,  20,  20)


def _avg(samples, key, default=0.0):
    vals = [s[key] for s in samples if key in s and s[key] is not None]
    return float(np.mean(vals)) if vals else default


def capture_pose(cap, fm, pose, frame_w, frame_h):
    """
    Countdown + capture frames for one pose.
    Returns list of feature dicts collected during capture window.
    """
    key         = pose["key"]
    instruction = pose["instruction"]
    duration    = pose["duration"]
    color       = pose["color"]

    collected = []
    phase     = "countdown"  # countdown → capture → done
    countdown = 3
    t_phase   = time.time()
    t_capture = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now  = time.time()
        disp = frame.copy()
        h, w = disp.shape[:2]

        # Dark overlay
        overlay = disp.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.35, disp, 0.65, 0, disp)

        # Instruction
        cv2.putText(disp, instruction,
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    color, 2, cv2.LINE_AA)

        if phase == "countdown":
            remaining = countdown - int(now - t_phase)
            if remaining <= 0:
                phase     = "capture"
                t_capture = time.time()
            else:
                cv2.putText(disp, f"Get ready: {remaining}",
                            (w//2 - 90, h//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                            C_WHITE, 3, cv2.LINE_AA)

        elif phase == "capture":
            elapsed   = now - t_capture
            remaining = duration - elapsed

            # Extract features
            feats = fm.process_frame(frame)
            if feats:
                collected.append(feats)

            # Progress bar
            prog = min(elapsed / duration, 1.0)
            bw   = w - 60
            cv2.rectangle(disp, (30, h-50), (30+bw, h-25), (50,50,50), -1)
            cv2.rectangle(disp, (30, h-50), (30+int(bw*prog), h-25), color, -1)
            cv2.putText(disp, f"Capturing... {remaining:.1f}s  ({len(collected)} frames)",
                        (30, h-58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_GRAY, 1, cv2.LINE_AA)

            if remaining <= 0:
                phase = "done"

        elif phase == "done":
            cv2.putText(disp,
                        f"Done! {len(collected)} frames captured. Press SPACE to continue.",
                        (20, h//2), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        C_WHITE, 2, cv2.LINE_AA)

        cv2.imshow("ClassSense — Calibration", disp)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            return None
        if phase == "done" and k == 32:   # SPACE
            break

    return collected if collected else []


def compute_baseline(pose_data):
    """
    From all captured pose data, compute the personal threshold values.
    Returns a dict that can be passed as `personal_baseline` to FaceMeshContext.
    """
    b = {}

    # ── EAR thresholds ────────────────────────────────────────────────────────
    if "eyes_open" in pose_data and pose_data["eyes_open"]:
        b["ear_open"]   = _avg(pose_data["eyes_open"],   "ear_avg", 0.30)
    else:
        b["ear_open"]   = _avg(pose_data.get("neutral", []), "ear_avg", 0.30)

    if "eyes_drowsy" in pose_data and pose_data["eyes_drowsy"]:
        b["ear_drowsy"] = _avg(pose_data["eyes_drowsy"], "ear_avg", 0.18)
    else:
        b["ear_drowsy"] = b["ear_open"] * 0.60

    if "eyes_closed" in pose_data and pose_data["eyes_closed"]:
        b["ear_closed"] = _avg(pose_data["eyes_closed"], "ear_avg", 0.10)
    else:
        b["ear_closed"] = b["ear_open"] * 0.35

    # ── MAR thresholds ────────────────────────────────────────────────────────
    # if "mouth_closed" in pose_data and pose_data["mouth_closed"]:
    #     b["mar_closed"]       = _avg(pose_data["mouth_closed"], "mar",             0.20)
    #     b["inner_mar_closed"] = _avg(pose_data["mouth_closed"], "inner_mar",       0.05)
    #     b["lip_compression"]  = _avg(pose_data["mouth_closed"], "lip_compression", 0.07)
    # else:
    #     b["mar_closed"]       = 0.20
    #     b["inner_mar_closed"] = 0.05
    #     b["lip_compression"]  = 0.07

    # if "mouth_yawn" in pose_data and pose_data["mouth_yawn"]:
    #     b["mar_yawn"]       = _avg(pose_data["mouth_yawn"], "mar",       0.55)
    #     b["inner_mar_yawn"] = _avg(pose_data["mouth_yawn"], "inner_mar", 0.35)
    # else:
    #     b["mar_yawn"]       = 0.55
    #     b["inner_mar_yawn"] = 0.35
    if "mouth_closed" in pose_data and pose_data["mouth_closed"]:
        b["mar_closed"] = _avg(pose_data["mouth_closed"], "mar", 0.20)
    else:
        b["mar_closed"] = 0.20

    if "mouth_yawn" in pose_data and pose_data["mouth_yawn"]:
        b["mar_yawn"] = _avg(pose_data["mouth_yawn"], "mar", 0.55)
    else:
        b["mar_yawn"] = 0.55

    # ── Brow thresholds ───────────────────────────────────────────────────────
    # if "neutral" in pose_data and pose_data["neutral"]:
    #     b["brow_raise_avg"]   = _avg(pose_data["neutral"], "brow_raise_avg",   0.18)
    #     b["inner_brow_ratio"] = _avg(pose_data["neutral"], "inner_brow_ratio", 0.30)
    #     b["brow_to_bridge"]   = _avg(pose_data["neutral"], "brow_to_bridge",   0.08)

    # if "brows_raised" in pose_data and pose_data["brows_raised"]:
    #     b["brow_raise_max"] = _avg(pose_data["brows_raised"], "brow_raise_avg", 0.28)

    # if "frown" in pose_data and pose_data["frown"]:
    #     b["inner_brow_frown"] = _avg(pose_data["frown"], "inner_brow_ratio", 0.22)
    #     b["brow_bridge_frown"]= _avg(pose_data["frown"], "brow_to_bridge",   0.13)
    if "neutral" in pose_data and pose_data["neutral"]:
        b["brow_raise_neutral"] = _avg(pose_data["neutral"], "brow_raise_avg", 0.18)

    if "brows_raised" in pose_data and pose_data["brows_raised"]:
        b["brow_raise_max"] = _avg(pose_data["brows_raised"], "brow_raise_avg", 0.28)

    if "frown" in pose_data and pose_data["frown"]:
        b["brow_raise_frown"] = _avg(pose_data["frown"], "brow_raise_avg", 0.10)

    # ── Head pose thresholds ──────────────────────────────────────────────────
    if "looking_left" in pose_data and pose_data["looking_left"]:
        b["yaw_left"]  = abs(_avg(pose_data["looking_left"],  "head_yaw",  25.0))
    if "looking_right" in pose_data and pose_data["looking_right"]:
        b["yaw_right"] = abs(_avg(pose_data["looking_right"], "head_yaw", -25.0))

    b["yaw_threshold"] = (b.get("yaw_left", 25) + b.get("yaw_right", 25)) / 2 * 0.6

    print("\n=== Computed personal baseline ===")
    for k, v in sorted(b.items()):
        print(f"  {k:<25} {v:.4f}")

    return b


def run_calibration(student_id="student"):
    """
    Full calibration flow. Returns baseline dict.
    Also saves to outputs/baselines/<student_id>.json
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam."); return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)

    print(f"\nStarting calibration for: {student_id}")
    print(f"Poses to capture: {len(POSES)}")
    print("Press SPACE to proceed, Q to quit.\n")

    pose_data = {}

    with FaceMeshContext(static_image_mode=False,
                         min_detection_confidence=0.4,
                         refine_landmarks=True) as fm:

        for i, pose in enumerate(POSES):
            # Show intro screen for this pose
            while True:
                ret, frame = cap.read()
                if not ret: break
                disp = frame.copy()
                h, w = disp.shape[:2]
                overlay = disp.copy()
                cv2.rectangle(overlay, (0,0), (w,h), (0,0,0), -1)
                cv2.addWeighted(overlay, 0.5, disp, 0.5, 0, disp)
                cv2.putText(disp,
                    f"Pose {i+1}/{len(POSES)}: {pose['key'].upper()}",
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    pose["color"], 2, cv2.LINE_AA)
                cv2.putText(disp, pose["instruction"],
                    (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    C_WHITE, 1, cv2.LINE_AA)
                cv2.putText(disp, "Press SPACE when ready",
                    (20, h-30), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    C_GRAY, 1, cv2.LINE_AA)
                cv2.imshow("ClassSense — Calibration", disp)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    cap.release(); cv2.destroyAllWindows(); return None
                if k == 32:
                    break

            samples = capture_pose(cap, fm, pose,
                                   int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                   int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            if samples is None:
                cap.release(); cv2.destroyAllWindows(); return None

            pose_data[pose["key"]] = samples
            print(f"  [{pose['key']}] {len(samples)} frames captured")

    cap.release()
    cv2.destroyAllWindows()

    baseline = compute_baseline(pose_data)
    baseline["student_id"]    = student_id
    baseline["calibrated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    path = os.path.join(BASELINE_DIR, f"{student_id}.json")
    with open(path, "w") as f:
        json.dump(baseline, f, indent=2)
    print(f"\nBaseline saved → {path}")
    return baseline


def load_baseline(student_id):
    """Load a previously saved baseline. Returns dict or None."""
    path = os.path.join(BASELINE_DIR, f"{student_id}.json")
    if not os.path.exists(path):
        print(f"No baseline found for '{student_id}' at {path}")
        return None
    with open(path) as f:
        b = json.load(f)
    print(f"Loaded baseline for '{b['student_id']}' "
          f"(calibrated {b.get('calibrated_at','?')})")
    return b


def list_baselines():
    files = [f for f in os.listdir(BASELINE_DIR) if f.endswith(".json")]
    if not files:
        print("No baselines found in", BASELINE_DIR)
        return []
    ids = [f.replace(".json","") for f in files]
    print(f"Available baselines: {ids}")
    return ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="student",
                        help="Student ID / name for the baseline file")
    parser.add_argument("--list", action="store_true",
                        help="List all saved baselines")
    args = parser.parse_args()

    if args.list:
        list_baselines()
    else:
        run_calibration(student_id=args.name)