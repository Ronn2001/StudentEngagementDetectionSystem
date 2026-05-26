"""
_006_classroom_monitor.py  (v2) — Multi-face Classroom Engagement Monitor

Changes from v1:
  - Loads student registry from _007_register_students.py
  - Matches detected faces to registered students using face embeddings
  - Labels each box with "Roll — Name" instead of "Student-N"
  - Ghost-frame lag fixed: frame is only captured once per loop,
    display is always drawn on a fresh copy, no stale frame reuse
  - CSV now saves ONE summary row per student at session end:
    roll, name, avg_engagement, duration_detected_s
  - IoU tracker stabilised: tracks persist up to 90 missing frames
    before being dropped (reduces ID flickering)

Usage:
    python _006_classroom_monitor.py
    python _006_classroom_monitor.py --faces 6
    python _006_classroom_monitor.py --source 1
    python _006_classroom_monitor.py --source lecture.mp4

Controls: Q quit | S screenshot | D debug | R reset | P pause
"""

import cv2
import time
import pickle
import argparse
import collections
import numpy as np
import os, csv, math, json

import mediapipe as mp
from mediapipe.tasks import python as _mp_tasks
from mediapipe.tasks.python import vision as _mp_vision
from mediapipe.tasks.python.core.base_options import BaseOptions as _BaseOptions

from _001_feature_extractor import (
    ensure_model, _TASK_MODEL_PATH,
    eye_aspect_ratio, mouth_aspect_ratio, inner_mouth_ratio,
    lip_compression_ratio, gaze_direction, iris_centers,
    brow_raise, head_pose, inter_ocular_distance,
    classify_eye_state, classify_mouth_state,
    classify_brow_state, classify_head_pitch,
    LEFT_EYE, RIGHT_EYE, LEFT_IRIS, RIGHT_IRIS,
    LEFT_BROW, RIGHT_BROW, NOSE_TIP, CHIN, LEFT_EAR_PT, RIGHT_EAR_PT,
)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_TYPE    = "mlp"
MODEL_PATH    = f"outputs/models/{MODEL_TYPE}_model.pkl"
SCALER_PATH   = "outputs/models/scaler.pkl"
FEAT_NAMES    = "outputs/models/feature_names.txt"
REGISTRY_FILE = "outputs/students/registry.json"
OUTPUT_DIR    = "outputs"
MAX_FACES     = 4
BUFFER_SIZE   = 30
MAX_MISSING   = 90    # frames before dropping a lost track (~3s at 30fps)

C_GREEN  = (0,   210, 100)
C_ORANGE = (0,   165, 255)
C_RED    = (30,   50, 220)
C_WHITE  = (220, 220, 220)
C_GRAY   = (120, 120, 120)
C_DARK   = (18,   18,  18)

# Geometry-based identity matching (no external deps)
from _007_register_students import (
    compute_signature, signature_similarity, N_SIG
)
RECOG_SIM_THRESH = 0.982   # cosine similarity threshold (higher = stricter)


# ── Helpers ───────────────────────────────────────────────────────────────────
def eng_color(p):
    return C_GREEN if p >= 0.65 else (C_ORANGE if p >= 0.45 else C_RED)


def eng_label(p, last_feats, personal=None):
    eye   = last_feats.get("_eye_state",    "open")
    brow  = last_feats.get("_brow_state",   "neutral")
    pitch = last_feats.get("_pitch_class",  "normal")
    away  = last_feats.get("gaze_away_ratio", 0.0)
    mouth = last_feats.get("_mouth_state",  "closed")
    yaw   = abs(last_feats.get("head_yaw",  0.0))
    yaw_thresh = personal.get("yaw_threshold", 25) if personal else 25

    if eye   == "closed":            return "SLEEPING",     C_RED
    if eye   == "drowsy":            return "DROWSY",       C_ORANGE
    if pitch == "sleeping_posture":  return "DROWSY",       C_ORANGE
    if away  >= 1.0:                 return "LOOKING AWAY", C_ORANGE
    if away  > 0.5:                  p = p * (1.0 - (away - 0.5))
    if pitch == "writing_posture":   p = max(p, 0.42)
    if eye   == "open" and yaw < yaw_thresh: p = max(p, 0.35)
    if brow  == "raised":            p = min(p + 0.07, 1.0)

    note = " (yawning)" if mouth == "yawning" else ""
    if p >= 0.65: return f"ENGAGED{note}",    C_GREEN
    if p >= 0.40: return f"NEUTRAL{note}",    C_ORANGE
    return f"DISENGAGED{note}", C_RED


# ── Registry loader ───────────────────────────────────────────────────────────
def load_registry():
    if not os.path.exists(REGISTRY_FILE):
        print("⚠️  No student registry found. Run _007_register_students.py first.")
        return {}
    with open(REGISTRY_FILE) as f:
        reg = json.load(f)
    # Pre-convert geometry signatures to numpy for fast dot-product matching
    for s in reg.values():
        if s.get("signature"):
            sig = np.array(s["signature"], dtype=np.float64)
            norm = np.linalg.norm(sig)
            s["_sig_np"] = sig / norm if norm > 0 else sig
        else:
            s["_sig_np"] = None
    print(f"Registry loaded: {len(reg)} students")
    return reg


def identify_face(lms, w, h, registry):
    """
    Match face landmarks to registry using geometry signature cosine similarity.
    Returns (roll, name) or (None, None) if no confident match.
    """
    if not registry or not lms:
        return None, None

    try:
        sig = compute_signature(lms, w, h)
    except Exception:
        return None, None

    best_sim  = RECOG_SIM_THRESH
    best_roll = None
    for roll, s in registry.items():
        if s.get("_sig_np") is None:
            continue
        sim = signature_similarity(sig, s["_sig_np"])
        if sim > best_sim:
            best_sim  = sim
            best_roll = roll

    if best_roll:
        return best_roll, registry[best_roll]["name"]
    return None, None


# ── Model loader ──────────────────────────────────────────────────────────────
def load_model():
    with open(MODEL_PATH,  "rb") as f: model  = pickle.load(f)
    with open(SCALER_PATH, "rb") as f: scaler = pickle.load(f)
    with open(FEAT_NAMES,  "r")  as f:
        feat_names = [l.strip() for l in f if l.strip()]
    print(f"Loaded {MODEL_TYPE.upper()}  |  {len(feat_names)} features")
    return model, scaler, feat_names


# ── Per-face state ────────────────────────────────────────────────────────────
def new_track(track_id, roll=None, name=None):
    return {
        "track_id"         : track_id,
        "roll"             : roll,         # None until identified
        "name"             : name,
        # temporal
        "ear_window"       : collections.deque([0.25]*8, maxlen=8),
        "blink_sm"         : "open",
        "blink_count"      : 0,
        "brow_baseline"    : None,
        "smoothed_iris_vel": 0.0,
        "prev_iris"        : None,
        "mouth_open_frames": 0,
        "gaze_away_frames" : 0,
        # ML
        "feat_buffer"      : collections.deque(maxlen=BUFFER_SIZE),
        # output
        "eng_history"      : [],           # full list for summary averaging
        "last_prob"        : 0.5,
        "last_label"       : "WAITING",
        "last_color"       : C_GRAY,
        "last_feats"       : {},
        # tracking
        "bbox"             : None,
        "frames_missing"   : 0,
        "frames_tracked"   : 0,
        # timing — for duration_detected_s
        "first_seen"       : time.time(),
        "last_seen"        : time.time(),
        "identified"       : False,        # True once face matched to registry
        "id_attempts"      : 0,            # recognition attempts made
    }


# ── IoU tracker ──────────────────────────────────────────────────────────────
def iou(a, b):
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[2], b[2]); yB = min(a[3], b[3])
    inter = max(0, xB-xA) * max(0, yB-yA)
    aA = (a[2]-a[0]) * (a[3]-a[1])
    aB = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (aA + aB - inter + 1e-6)


def match_detections(tracks, det_boxes, iou_thresh=0.35):
    if not tracks or not det_boxes:
        return [], list(range(len(det_boxes))), list(tracks.keys())
    tids = list(tracks.keys())
    scored = []
    for tid in tids:
        for di, db in enumerate(det_boxes):
            scored.append((iou(tracks[tid]["bbox"], db), tid, di))
    scored.sort(reverse=True)
    matched, used_t, used_d = [], set(), set()
    for s, tid, di in scored:
        if s < iou_thresh: break
        if tid in used_t or di in used_d: continue
        matched.append((tid, di)); used_t.add(tid); used_d.add(di)
    unmatched = [i for i in range(len(det_boxes)) if i not in used_d]
    lost      = [tid for tid in tids if tid not in used_t]
    return matched, unmatched, lost


def lms_to_bbox(lms, w, h, pad=0.15):
    xs = [lm.x * w for lm in lms]
    ys = [lm.y * h for lm in lms]
    pw = (max(xs) - min(xs)) * pad
    ph = (max(ys) - min(ys)) * pad
    return (int(max(0,   min(xs)-pw)),
            int(max(0,   min(ys)-ph)),
            int(min(w-1, max(xs)+pw)),
            int(min(h-1, max(ys)+ph)))


# ── Per-face feature extraction ───────────────────────────────────────────────
def extract_face_feats(lms, h, w, state, personal=None):
    ear_l = eye_aspect_ratio(lms, LEFT_EYE,  w, h)
    ear_r = eye_aspect_ratio(lms, RIGHT_EYE, w, h)
    ear_a = (ear_l + ear_r) / 2.0
    mar   = mouth_aspect_ratio(lms, w, h)
    imar  = inner_mouth_ratio(lms, w, h)
    lipc  = lip_compression_ratio(lms, w, h)
    gx, gv = gaze_direction(lms, w, h)
    bl, br = brow_raise(lms, w, h)
    brow_a = (bl + br) / 2.0
    yaw, pitch, roll = head_pose(lms, w, h)
    iod  = inter_ocular_distance(lms, w, h)

    (lx, ly), (rx, ry) = iris_centers(lms, w, h)
    iris_cx = (lx + rx) / 2.0
    iris_cy = (ly + ry) / 2.0

    # Iris velocity
    if state["prev_iris"] is None:
        state["prev_iris"] = (iris_cx, iris_cy)
    vel = math.sqrt((iris_cx - state["prev_iris"][0])**2 +
                    (iris_cy - state["prev_iris"][1])**2) / iod
    state["prev_iris"] = (iris_cx, iris_cy)
    sv = 0.7 * state["smoothed_iris_vel"] + 0.3 * vel
    state["smoothed_iris_vel"] = sv

    # Blink
    state["ear_window"].append(ear_a)
    wmax = max(state["ear_window"])
    bsm  = state["blink_sm"]
    bev  = 0
    if bsm == "open":
        if ear_a < wmax * 0.68: bsm = "closing"
    elif bsm == "closing":
        if ear_a >= wmax * 0.85:
            bsm = "open"; bev = 1
    state["blink_sm"] = bsm
    state["blink_count"] += bev

    # Brow baseline
    if state["brow_baseline"] is None:
        state["brow_baseline"] = brow_a
    elif ear_a > 0.18:
        state["brow_baseline"] = 0.985 * state["brow_baseline"] + 0.015 * brow_a
    bb = state["brow_baseline"]

    # Mouth duration
    state["mouth_open_frames"] = (state["mouth_open_frames"] + 1
                                  if imar > 0.07 else 0)

    # Gaze-away
    GAWAY_THRESH = 270
    yt = personal.get("yaw_threshold", 25) if personal else 25
    if abs(yaw) > yt:
        state["gaze_away_frames"] = min(state["gaze_away_frames"]+1, GAWAY_THRESH+60)
    else:
        state["gaze_away_frames"] = max(0, state["gaze_away_frames"]-4)
    gaway_r = float(np.clip(state["gaze_away_frames"] / GAWAY_THRESH, 0, 1))

    eye_s   = classify_eye_state(ear_a, personal)
    mth_s   = classify_mouth_state(mar, imar, state["mouth_open_frames"], personal)
    brow_s  = classify_brow_state(brow_a, bb)
    pitch_s = classify_head_pitch(pitch)

    return {
        "ear_left": ear_l, "ear_right": ear_r, "ear_avg": ear_a,
        "iris_vel_norm": vel, "iris_vel_smooth": sv,
        "is_blink": float(bev),
        "mar": mar, "inner_mar": imar, "lip_compression": lipc,
        "mouth_open_frames": float(state["mouth_open_frames"]),
        "gaze_horiz": gx, "gaze_vert": gv,
        "gaze_away_frames": float(state["gaze_away_frames"]),
        "gaze_away_ratio": gaway_r,
        "brow_raise_left": bl, "brow_raise_right": br,
        "brow_raise_avg": brow_a, "brow_baseline": bb,
        "head_yaw": yaw, "head_pitch": pitch, "head_roll": roll,
        "eyes_open":          1.0 if eye_s  == "open"    else 0.0,
        "is_yawning":         1.0 if mth_s  == "yawning" else 0.0,
        "is_talking":         1.0 if mth_s  == "open"    else 0.0,
        "is_writing_posture": 1.0 if pitch_s == "writing_posture"  else 0.0,
        "is_sleeping_posture":1.0 if pitch_s == "sleeping_posture" else 0.0,
        "gaze_away_sustained":1.0 if state["gaze_away_frames"] >= GAWAY_THRESH else 0.0,
        "_eye_state":   eye_s,
        "_mouth_state": mth_s,
        "_brow_state":  brow_s,
        "_pitch_class": pitch_s,
    }


# ── ML inference ──────────────────────────────────────────────────────────────
def predict_engagement(feat_buffer, model, scaler, feat_names):
    """Mirrors aggregate_clip_features() exactly — same as _004_demo predict()."""
    import pandas as pd
    df  = pd.DataFrame(list(feat_buffer))
    num = [c for c in df.columns if not c.startswith("_")]
    df  = df[num]
    agg = {}

    for col in df.columns:
        agg[f"{col}_mean"] = df[col].mean()
        agg[f"{col}_std"]  = df[col].std()
        agg[f"{col}_min"]  = df[col].min()
        agg[f"{col}_max"]  = df[col].max()

    if "ear_avg" in df.columns:
        buf_max = max(df["ear_avg"].max(), 1e-6)
        below   = (df["ear_avg"] < buf_max * 0.72).astype(int)
        blinks  = float((below.diff() == 1).sum())
        agg["blink_count"] = blinks
        agg["blink_rate"]  = blinks / max(len(df), 1)

    if "head_yaw" in df.columns and "head_pitch" in df.columns:
        agg["head_movement"] = df["head_yaw"].std() + df["head_pitch"].std()

    for vel_col in ["iris_vel_norm", "iris_vel_mag"]:
        if vel_col not in df.columns: continue
        agg["iris_movement_mean"] = df[vel_col].mean()
        agg["iris_movement_std"]  = df[vel_col].std()
        lo, hi = (0.005,0.03) if vel_col=="iris_vel_norm" else (1.5,8.0)
        agg["iris_still_rate"]  = float((df[vel_col]<lo).mean())
        agg["iris_active_rate"] = float(((df[vel_col]>=lo)&(df[vel_col]<hi)).mean())
        agg["iris_hyper_rate"]  = float((df[vel_col]>=hi).mean())
        break

    for col in ["eyes_open","is_yawning","is_talking","is_writing_posture",
                "is_sleeping_posture","gaze_away_sustained","is_blink",
                "eye_state_open","eye_state_drowsy","eye_state_closed",
                "looking_fwd","is_pouting"]:
        if col in df.columns:
            agg[f"{col}_rate"] = df[col].mean()
    agg["face_detection_rate"] = 1.0

    x = np.array([agg.get(f, 0.0) for f in feat_names],
                 dtype=np.float64).reshape(1,-1)
    return float(model.predict_proba(scaler.transform(x))[0][1])


# ── Drawing ───────────────────────────────────────────────────────────────────
def draw_track(frame, t, show_debug):
    x1, y1, x2, y2 = t["bbox"]
    col   = t["last_color"]
    prob  = t["last_prob"]
    label = t["last_label"]
    roll  = t["roll"]  or f"#{t['track_id']}"
    name  = t["name"]  or "Unknown"

    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)

    # Chip above box: "R001 — Alice  ENGAGED  72%"
    chip_text = f"{roll} {name}  |  {label}  {prob:.0%}"
    (tw, _), _ = cv2.getTextSize(chip_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    chip_y = max(0, y1 - 30)
    cv2.rectangle(frame, (x1, chip_y), (x1+tw+10, chip_y+26), C_DARK, -1)
    cv2.rectangle(frame, (x1, chip_y), (x1+tw+10, chip_y+26), col, 1)
    cv2.putText(frame, chip_text,
                (x1+5, chip_y+18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    # Engagement mini-bar at box bottom
    bw     = x2 - x1
    filled = int(np.clip(prob, 0, 1) * bw)
    cv2.rectangle(frame, (x1, y2-8), (x2, y2), (40,40,40), -1)
    if filled > 0:
        cv2.rectangle(frame, (x1, y2-8), (x1+filled, y2), col, -1)

    # Debug lines inside box
    if show_debug and t["last_feats"]:
        f  = t["last_feats"]
        lines = [
            f"EAR:{f.get('ear_avg',0):.2f}  Blinks:{t['blink_count']}",
            f"Yaw:{f.get('head_yaw',0):+.0f} Pitch:{f.get('head_pitch',0):+.0f}",
            f"Eye:{f.get('_eye_state','?')}  Brow:{f.get('_brow_state','?')}",
            f"Away:{f.get('gaze_away_ratio',0):.2f}  Vel:{f.get('iris_vel_smooth',0):.3f}",
        ]
        ty = y1 + 16
        bar_top = y2 - 10
        for line in lines:
            if ty + 13 >= bar_top: break
            cv2.putText(frame, line, (x1+4, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                        (200,200,200), 1, cv2.LINE_AA)
            ty += 15


def draw_hud(frame, tracks, history, session_start, show_debug):
    h, w = frame.shape[:2]
    elapsed = time.time() - session_start
    mins, secs = divmod(int(elapsed), 60)

    # ── Top status bar ────────────────────────────────────────────────────────
    cv2.rectangle(frame, (0,0), (w,42), C_DARK, -1)
    n  = len(tracks)
    ne = sum(1 for t in tracks.values() if t["last_prob"] >= 0.65)
    cv2.putText(frame,
                f"Students:{n}   Engaged:{ne}/{n}   Time:{mins:02d}:{secs:02d}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                C_WHITE, 1, cv2.LINE_AA)
    cv2.putText(frame, "Q:quit  S:shot  D:debug  R:reset  P:pause",
                (w-335, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                C_GRAY, 1, cv2.LINE_AA)

    # ── Bottom sparkline ──────────────────────────────────────────────────────
    gh = 48
    gy = h - gh
    cv2.rectangle(frame, (0, gy), (w, h), C_DARK, -1)
    if len(history) > 1:
        hist = list(history)
        pts  = [(int(j/max(len(hist)-1,1)*(w-20))+10,
                 int(gy+gh-6-v*(gh-14)))
                for j,v in enumerate(hist)]
        for j in range(len(pts)-1):
            cv2.line(frame, pts[j], pts[j+1], eng_color(hist[j]), 1)
        avg   = np.mean(hist)
        avg_y = int(gy+gh-6-avg*(gh-14))
        cv2.line(frame, (10,avg_y), (w-10,avg_y), (80,80,80), 1)
        cv2.putText(frame, f"class avg {avg:.0%}",
                    (w-115, avg_y-3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_GRAY, 1, cv2.LINE_AA)


# ── MediaPipe multi-face landmarker ──────────────────────────────────────────
class MultiLandmarker:
    def __init__(self, max_faces=4, min_conf=0.4):
        ensure_model()
        opts = _mp_vision.FaceLandmarkerOptions(
            base_options=_BaseOptions(model_asset_path=_TASK_MODEL_PATH),
            running_mode=_mp_vision.RunningMode.VIDEO,
            num_faces=max_faces,
            min_face_detection_confidence=min_conf,
            min_face_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._lm = _mp_vision.FaceLandmarker.create_from_options(opts)
        self._ts = 0

    def detect(self, bgr):
        rgb    = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._ts += 33
        return self._lm.detect_for_video(mp_img, self._ts).face_landmarks

    def close(self):
        self._lm.close()


# ── Session CSV — ONE row per student ────────────────────────────────────────
def save_session_csv(tracks, session_start):
    ts       = time.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(OUTPUT_DIR, f"session_{ts}.csv")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    rows = []
    for tid, t in sorted(tracks.items()):
        if not t["eng_history"]:
            continue
        probs    = t["eng_history"]
        avg_eng  = float(np.mean(probs))
        duration = round(t["last_seen"] - t["first_seen"], 1)

        rows.append({
            "roll"              : t["roll"]  or f"Unknown-{tid}",
            "name"              : t["name"]  or "Unknown",
            "avg_engagement"    : round(avg_eng, 4),
            "engagement_level"  : ("Engaged"    if avg_eng >= 0.65 else
                                   "Neutral"    if avg_eng >= 0.45 else
                                   "Disengaged"),
            "duration_detected_s": duration,
        })

    if not rows:
        print("No engagement data to save."); return

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "roll","name","avg_engagement",
            "engagement_level","duration_detected_s"
        ])
        w.writeheader()
        w.writerows(rows)

    print(f"\n📊 Session report saved → {out_path}")
    print(f"\n{'Roll':<12} {'Name':<22} {'Avg Eng':>8}  {'Level':<12} {'Duration':>10}")
    print("-"*68)
    for r in rows:
        print(f"  {r['roll']:<10} {r['name']:<22} {r['avg_engagement']:>7.1%}"
              f"  {r['engagement_level']:<12} {r['duration_detected_s']:>8.1f}s")
    overall = np.mean([r["avg_engagement"] for r in rows])
    print(f"\n  Class average engagement : {overall:.1%}")


# ── Main ──────────────────────────────────────────────────────────────────────
def run(source=0, max_faces=MAX_FACES):
    model, scaler, feat_names = load_model()
    registry  = load_registry()
    detector  = MultiLandmarker(max_faces=max_faces)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Cannot open source: {source}"); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    tracks        = {}
    next_tid      = 1
    class_history = collections.deque(maxlen=200)
    session_start = time.time()
    t_prev        = time.time()
    fps           = 0.0
    show_debug    = True
    paused        = False

    print(f"\nMonitoring — max {max_faces} faces | registry: {len(registry)} students")
    print("Q:quit  S:screenshot  D:debug  R:reset  P:pause\n")

    while True:
        # ── Frame capture ─────────────────────────────────────────────────────
        if not paused:
            ret, frame = cap.read()
            if not ret: break

        h, w = frame.shape[:2]
        now  = time.time()
        fps  = 0.85*fps + 0.15/max(now-t_prev, 1e-6)
        t_prev = now

        if not paused:
            all_lms   = detector.detect(frame)
            det_boxes = [lms_to_bbox(lms, w, h) for lms in all_lms]

            matched, unmatched, lost = match_detections(tracks, det_boxes)

            # Update matched tracks
            for tid, di in matched:
                lms = all_lms[di]
                t   = tracks[tid]
                t["bbox"]           = det_boxes[di]
                t["frames_missing"] = 0
                t["frames_tracked"] += 1
                t["last_seen"]      = now

                feats = extract_face_feats(lms, h, w, t)
                t["last_feats"] = feats
                t["feat_buffer"].append(
                    {k: v for k, v in feats.items() if not k.startswith("_")}
                )

                # Face identification — geometry matching, attempt first 10 frames
                if (not t["identified"] and
                        t["id_attempts"] < 10 and registry):
                    roll, name = identify_face(all_lms[di], w, h, registry)
                    t["id_attempts"] += 1
                    if roll:
                        already = any(
                            ot["roll"] == roll
                            for otid, ot in tracks.items()
                            if otid != tid
                        )
                        if not already:
                            t["roll"]       = roll
                            t["name"]       = name
                            t["identified"] = True
                            print(f"  ✅ Identified: Track {tid} → {roll} {name}")

            # Spawn new tracks
            for di in unmatched:
                if len(tracks) >= max_faces: break
                tid = next_tid; next_tid += 1
                tracks[tid] = new_track(tid)
                tracks[tid]["bbox"] = det_boxes[di]
                lms = all_lms[di]
                feats = extract_face_feats(lms, h, w, tracks[tid])
                tracks[tid]["last_feats"] = feats
                tracks[tid]["feat_buffer"].append(
                    {k: v for k, v in feats.items() if not k.startswith("_")}
                )

            # Increment missing, remove dead tracks
            for tid in lost:
                tracks[tid]["frames_missing"] += 1
            tracks = {tid: t for tid, t in tracks.items()
                      if t["frames_missing"] <= MAX_MISSING}

            # ML prediction + engagement history
            for tid, t in tracks.items():
                if len(t["feat_buffer"]) >= max(BUFFER_SIZE//3, 5):
                    try:
                        p = predict_engagement(
                            t["feat_buffer"], model, scaler, feat_names)
                        t["last_prob"] = p
                        t["eng_history"].append(p)      # full history for CSV
                        lbl, col = eng_label(p, t["last_feats"])
                        t["last_label"] = lbl
                        t["last_color"] = col
                    except Exception:
                        pass

            if tracks:
                class_history.append(
                    np.mean([t["last_prob"] for t in tracks.values()]))

        # ── Draw on fresh copy of current frame ───────────────────────────────
        disp = frame.copy()

        for t in tracks.values():
            if t["bbox"]: draw_track(disp, t, show_debug)

        draw_hud(disp, tracks, class_history, session_start, show_debug)

        cv2.putText(disp, f"FPS:{fps:.0f}",
                    (w-65, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, C_GRAY, 1, cv2.LINE_AA)

        if paused:
            cv2.putText(disp, "PAUSED",
                        (w//2-55, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                        C_ORANGE, 3, cv2.LINE_AA)

        cv2.imshow("ClassSense — Classroom Monitor", disp)

        k = cv2.waitKey(1) & 0xFF
        if   k == ord("q"): break
        elif k == ord("s"):
            fn = os.path.join(OUTPUT_DIR, f"screenshot_{int(time.time())}.png")
            cv2.imwrite(fn, disp); print(f"→ {fn}")
        elif k == ord("d"): show_debug = not show_debug
        elif k == ord("p"):
            paused = not paused
            print("Paused." if paused else "Resumed.")
        elif k == ord("r"):
            tracks.clear(); class_history.clear()
            next_tid = 1; print("Tracks reset.")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    save_session_csv(tracks, session_start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--faces",  type=int, default=MAX_FACES)
    parser.add_argument("--source", default="0",
                        help="Camera index or video file path")
    args = parser.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    run(source=src, max_faces=args.faces)