"""
_001_feature_extractor.py  (v5 - stable)

Key fixes in this version:
  - Blink: threshold is now a drop from a SHORT rolling window max (last 8 frames),
    not a slow exponential peak. A normal blink drops EAR to ~60-70% for 2-4 frames;
    this is now reliably caught regardless of glasses or face shape.
  - Brow baseline: rolling neutral brow tracked per-session; "raised" = 6% above
    resting, "frown" = 10% below resting. Subtle raises now register.
  - Iris velocity: normalized by inter-ocular distance (face-size independent).
  - EAR thresholds: kept as simple fixed values (0.21 open, 0.15 drowsy) which
    work for glasses. Calibration overrides these when available.
  - Gaze-away: sustained counter with 8-10s threshold, unchanged.
  - All classifier state (brow_baseline, blink window, etc.) lives in the
    per-FaceMeshContext state dict so it resets cleanly on each new session.
"""

import cv2
import numpy as np
import os
import urllib.request
import collections

import mediapipe as mp
from mediapipe.tasks import python as _mp_tasks
from mediapipe.tasks.python import vision as _mp_vision
from mediapipe.tasks.python.core.base_options import BaseOptions as _BaseOptions

# ── Model file ────────────────────────────────────────────────────────────────
_TASK_MODEL_PATH = "outputs/face_landmarker.task"
_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
              "face_landmarker/face_landmarker/float16/1/face_landmarker.task")


def ensure_model():
    if os.path.exists(_TASK_MODEL_PATH):
        return
    os.makedirs("outputs", exist_ok=True)
    print("Downloading face_landmarker.task (~30 MB) — one time only...")
    try:
        urllib.request.urlretrieve(_MODEL_URL, _TASK_MODEL_PATH)
        print(f"Model saved → {_TASK_MODEL_PATH}")
    except Exception as e:
        raise RuntimeError(
            f"Failed to download model: {e}\n"
            f"Download manually from:\n  {_MODEL_URL}\n"
            f"Save to: {os.path.abspath(_TASK_MODEL_PATH)}"
        )


# ── Landmark indices (MediaPipe 478-point model with irises) ──────────────────
LEFT_EYE   = [362, 385, 387, 263, 373, 380]
RIGHT_EYE  = [33,  160, 158, 133, 153, 144]
LEFT_IRIS  = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

MOUTH_CORNERS      = [61, 291]
MOUTH_TOP          = 0
MOUTH_BOTTOM       = 17
INNER_MOUTH_TOP    = 13
INNER_MOUTH_BOTTOM = 14
INNER_MOUTH_LEFT   = 78
INNER_MOUTH_RIGHT  = 308
UPPER_LIP_TOP      = 0
LOWER_LIP_BOTTOM   = 17

LEFT_BROW  = [336, 296, 334, 293, 300]
RIGHT_BROW = [107,  66, 105,  63,  70]

NOSE_TIP     = 4
CHIN         = 152
LEFT_EAR_PT  = 234
RIGHT_EAR_PT = 454


# ── Geometry helpers ──────────────────────────────────────────────────────────
def _xy(lm, idx, w, h):
    return (lm[idx].x * w, lm[idx].y * h)


def _dist(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))


# ── Signal functions ──────────────────────────────────────────────────────────
def eye_aspect_ratio(lm, eye_idx, w, h):
    pts = [_xy(lm, i, w, h) for i in eye_idx]
    A = _dist(pts[1], pts[5])
    B = _dist(pts[2], pts[4])
    C = _dist(pts[0], pts[3]) + 1e-6
    return (A + B) / (2.0 * C)


def mouth_aspect_ratio(lm, w, h):
    top   = _xy(lm, MOUTH_TOP,        w, h)
    bot   = _xy(lm, MOUTH_BOTTOM,     w, h)
    left  = _xy(lm, MOUTH_CORNERS[0], w, h)
    right = _xy(lm, MOUTH_CORNERS[1], w, h)
    return _dist(top, bot) / (_dist(left, right) + 1e-6)


def inner_mouth_ratio(lm, w, h):
    top   = _xy(lm, INNER_MOUTH_TOP,    w, h)
    bot   = _xy(lm, INNER_MOUTH_BOTTOM, w, h)
    left  = _xy(lm, INNER_MOUTH_LEFT,   w, h)
    right = _xy(lm, INNER_MOUTH_RIGHT,  w, h)
    return _dist(top, bot) / (_dist(left, right) + 1e-6)


def lip_compression_ratio(lm, w, h):
    ul_top = _xy(lm, UPPER_LIP_TOP,    w, h)
    ll_bot = _xy(lm, LOWER_LIP_BOTTOM, w, h)
    left   = _xy(lm, MOUTH_CORNERS[0], w, h)
    right  = _xy(lm, MOUTH_CORNERS[1], w, h)
    return _dist(ul_top, ll_bot) / (_dist(left, right) + 1e-6)


def gaze_direction(lm, w, h):
    """
    Iris center relative to full eye-corner span.
    Returns (horiz, vert) each in approx [-0.5, +0.5].
      horiz > 0 → looking right,  horiz < 0 → looking left
      vert  > 0 → looking down,   vert  < 0 → looking up
    """
    def _ratio(iris_idx, eye_idx):
        iris_cx = np.mean([lm[i].x * w for i in iris_idx])
        iris_cy = np.mean([lm[i].y * h for i in iris_idx])
        x_inner = lm[eye_idx[0]].x * w
        x_outer = lm[eye_idx[3]].x * w
        x_left  = min(x_inner, x_outer)
        x_right = max(x_inner, x_outer)
        eye_w   = x_right - x_left + 1e-6
        ys      = [lm[i].y * h for i in eye_idx]
        eye_h   = max(ys) - min(ys) + 1e-6
        return (iris_cx - x_left) / eye_w - 0.5, \
               (iris_cy - min(ys)) / eye_h - 0.5

    lh, lv = _ratio(LEFT_IRIS,  LEFT_EYE)
    rh, rv = _ratio(RIGHT_IRIS, RIGHT_EYE)
    return (lh + rh) / 2.0, (lv + rv) / 2.0


def iris_centers(lm, w, h):
    lx = np.mean([lm[i].x * w for i in LEFT_IRIS])
    ly = np.mean([lm[i].y * h for i in LEFT_IRIS])
    rx = np.mean([lm[i].x * w for i in RIGHT_IRIS])
    ry = np.mean([lm[i].y * h for i in RIGHT_IRIS])
    return (lx, ly), (rx, ry)


def brow_raise(lm, w, h):
    """
    Returns brow-to-eye distance normalised by nose-chin face height.
    Higher value = brows further above eyes = more raised.
    """
    l_eye_y  = np.mean([lm[i].y * h for i in LEFT_EYE])
    r_eye_y  = np.mean([lm[i].y * h for i in RIGHT_EYE])
    eye_y    = (l_eye_y + r_eye_y) / 2.0
    l_brow_y = np.mean([lm[i].y * h for i in LEFT_BROW])
    r_brow_y = np.mean([lm[i].y * h for i in RIGHT_BROW])
    nose_y   = lm[NOSE_TIP].y * h
    chin_y   = lm[CHIN].y * h
    face_h   = abs(chin_y - nose_y) + 1e-6
    return (eye_y - l_brow_y) / face_h, (eye_y - r_brow_y) / face_h


def head_pose(lm, w, h):
    nose  = np.array(_xy(lm, NOSE_TIP,     w, h))
    chin  = np.array(_xy(lm, CHIN,         w, h))
    l_ear = np.array(_xy(lm, LEFT_EAR_PT,  w, h))
    r_ear = np.array(_xy(lm, RIGHT_EAR_PT, w, h))
    ear_vec  = r_ear - l_ear
    roll     = float(np.degrees(np.arctan2(ear_vec[1], ear_vec[0])))
    face_cx  = (l_ear[0] + r_ear[0]) / 2.0
    ear_span = float(np.linalg.norm(ear_vec)) + 1e-6
    yaw      = float(np.clip((nose[0] - face_cx) / (ear_span / 2.0) * 45.0, -90, 90))
    face_cy  = (nose[1] + chin[1]) / 2.0
    nc_dist  = float(np.linalg.norm(chin - nose)) + 1e-6
    pitch    = float(np.clip(-(nose[1] - face_cy) / nc_dist * 60.0, -90, 90))
    return yaw, pitch, float(np.clip(roll, -90, 90))


def inter_ocular_distance(lm, w, h):
    """Distance between eye centres — used to normalise iris velocity."""
    l_eye_cx = np.mean([lm[i].x * w for i in LEFT_EYE])
    l_eye_cy = np.mean([lm[i].y * h for i in LEFT_EYE])
    r_eye_cx = np.mean([lm[i].x * w for i in RIGHT_EYE])
    r_eye_cy = np.mean([lm[i].y * h for i in RIGHT_EYE])
    return _dist((l_eye_cx, l_eye_cy), (r_eye_cx, r_eye_cy)) + 1e-6


# ── State classifiers ─────────────────────────────────────────────────────────
def classify_eye_state(ear, personal=None):
    """
    Simple fixed thresholds, tuned for glasses wearers.
    Calibration values override when available.
    """
    if personal:
        t_open   = personal.get("ear_open",   0.28) * 0.82
        t_drowsy = personal.get("ear_drowsy", 0.18)
    else:
        t_open   = 0.21
        t_drowsy = 0.15
    if ear >= t_open:   return "open"
    if ear >= t_drowsy: return "drowsy"
    return "closed"


def classify_mouth_state(mar, inner_mar, mouth_open_frames, personal=None):
    """
    Talking vs yawning split by sustained duration.
    A single open-mouth frame = talking (neutral).
    Wide open + sustained 15+ frames = yawning.
    """
    YAWN_FRAMES = 15
    t_yawn = personal.get("mar_yawn", 0.50) if personal else 0.50
    if mar > t_yawn and inner_mar > 0.18 and mouth_open_frames >= YAWN_FRAMES:
        return "yawning"
    if inner_mar > 0.07:
        return "open"
    return "closed"


def classify_brow_state(brow_avg, brow_baseline):
    """
    Uses rolling per-session brow baseline so subtle raises register.
    raised  = 6% above resting neutral
    frown   = 10% below resting neutral
    """
    t_raised = brow_baseline * 1.06
    t_frown  = brow_baseline * 0.90
    if brow_avg > t_raised: return "raised"
    if brow_avg < t_frown:  return "frown"
    return "neutral"


def classify_head_pitch(pitch):
    """
    Writing posture (head moderately down) is neutral — don't penalise.
    Sleeping posture (far down) is a negative signal.
    """
    if pitch < -38:  return "sleeping_posture"
    if pitch < -18:  return "writing_posture"
    return "normal"


# ── Master feature builder ────────────────────────────────────────────────────
def _compute_features(lm, h, w, state, personal=None):
    """
    state: dict maintained by FaceMeshContext across frames.
    All temporal signals live here and reset on session start.
    """
    # ── Raw geometry ──────────────────────────────────────────────────────────
    ear_l = eye_aspect_ratio(lm, LEFT_EYE,  w, h)
    ear_r = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
    ear_a = (ear_l + ear_r) / 2.0
    mar   = mouth_aspect_ratio(lm, w, h)
    imar  = inner_mouth_ratio(lm, w, h)
    lipc  = lip_compression_ratio(lm, w, h)
    gx, gv = gaze_direction(lm, w, h)
    bl, br = brow_raise(lm, w, h)
    brow_a = (bl + br) / 2.0
    yaw, pitch, roll = head_pose(lm, w, h)
    iod    = inter_ocular_distance(lm, w, h)

    # Iris centers
    (lx, ly), (rx, ry) = iris_centers(lm, w, h)
    iris_cx = (lx + rx) / 2.0
    iris_cy = (ly + ry) / 2.0

    # ── Iris velocity (normalised by face size) ───────────────────────────────
    prev_iris = state.get("prev_iris", (iris_cx, iris_cy))
    raw_vel_x = iris_cx - prev_iris[0]
    raw_vel_y = iris_cy - prev_iris[1]
    raw_vel   = float(np.sqrt(raw_vel_x**2 + raw_vel_y**2))
    # Normalise: divide by IOD so value is face-size independent
    iris_vel_norm = raw_vel / iod
    state["prev_iris"] = (iris_cx, iris_cy)

    smoothed_vel = state.get("smoothed_iris_vel", 0.0)
    smoothed_vel = 0.7 * smoothed_vel + 0.3 * iris_vel_norm
    state["smoothed_iris_vel"] = smoothed_vel

    # ── Blink detection: short rolling window max ─────────────────────────────
    # Keep a deque of the last 8 EAR values.
    # When current EAR drops below 68% of that window-max, blink is starting.
    # When it recovers above 85% of window-max, blink is complete.
    # 68% threshold: normal blink drops to ~60-70% of open EAR value.
    ear_window = state.get("ear_window", collections.deque([ear_a]*8, maxlen=8))
    ear_window.append(ear_a)
    state["ear_window"] = ear_window
    window_max = max(ear_window)

    blink_thresh_close = window_max * 0.68
    blink_thresh_open  = window_max * 0.85

    blink_sm    = state.get("blink_sm", "open")
    blink_event = 0
    if blink_sm == "open":
        if ear_a < blink_thresh_close:
            blink_sm = "closing"
    elif blink_sm == "closing":
        if ear_a >= blink_thresh_open:
            blink_sm    = "open"
            blink_event = 1
    state["blink_sm"]    = blink_sm
    state["blink_count"] = state.get("blink_count", 0) + blink_event
    is_blink = float(blink_event)

    # ── Brow baseline (rolling neutral) ──────────────────────────────────────
    # Slow EMA updated only when eyes are open (not squinting/blinking).
    # Gives each person's individual resting brow position.
    brow_baseline = state.get("brow_baseline", brow_a)
    if ear_a > 0.18:  # only update when eyes clearly open
        brow_baseline = 0.985 * brow_baseline + 0.015 * brow_a
    state["brow_baseline"] = brow_baseline

    # ── Mouth open duration ───────────────────────────────────────────────────
    if imar > 0.07:
        state["mouth_open_frames"] = state.get("mouth_open_frames", 0) + 1
    else:
        state["mouth_open_frames"] = 0
    mouth_open_frames = state["mouth_open_frames"]

    # ── Sustained gaze-away counter (8-10s threshold) ────────────────────────
    GAZE_AWAY_THRESHOLD = 270   # frames @ ~30fps ≈ 9s
    yaw_thresh = personal.get("yaw_threshold", 25) if personal else 25
    if abs(yaw) > yaw_thresh:
        state["gaze_away_frames"] = state.get("gaze_away_frames", 0) + 1
    else:
        # Decay faster than accumulate so brief look-aways clear quickly
        state["gaze_away_frames"] = max(0, state.get("gaze_away_frames", 0) - 4)
    gaze_away_frames   = state["gaze_away_frames"]
    gaze_away_ratio    = float(np.clip(gaze_away_frames / GAZE_AWAY_THRESHOLD, 0, 1))
    gaze_away_sustained = float(gaze_away_frames >= GAZE_AWAY_THRESHOLD)

    # ── Head pitch class ──────────────────────────────────────────────────────
    pitch_class         = classify_head_pitch(pitch)
    is_writing_posture  = 1.0 if pitch_class == "writing_posture"  else 0.0
    is_sleeping_posture = 1.0 if pitch_class == "sleeping_posture" else 0.0

    # ── State classifiers ─────────────────────────────────────────────────────
    eye_state   = classify_eye_state(ear_a, personal)
    mouth_state = classify_mouth_state(mar, imar, mouth_open_frames, personal)
    brow_state  = classify_brow_state(brow_a, brow_baseline)
    is_talking  = 1.0 if mouth_state == "open"    else 0.0
    is_yawning  = 1.0 if mouth_state == "yawning" else 0.0

    return {
        # Eyes
        "ear_left"              : ear_l,
        "ear_right"             : ear_r,
        "ear_avg"               : ear_a,
        "ear_baseline"          : brow_baseline,  # kept for HUD compat
        # Iris movement (normalised, face-size independent)
        "iris_vel_norm"         : iris_vel_norm,
        "iris_vel_smooth"       : smoothed_vel,
        # Blink
        "is_blink"              : is_blink,
        # Mouth
        "mar"                   : mar,
        "inner_mar"             : imar,
        "lip_compression"       : lipc,
        "mouth_open_frames"     : float(mouth_open_frames),
        # Gaze
        "gaze_horiz"            : gx,
        "gaze_vert"             : gv,
        # Sustained gaze-away
        "gaze_away_frames"      : float(gaze_away_frames),
        "gaze_away_ratio"       : gaze_away_ratio,
        # Brow (positive signal)
        "brow_raise_left"       : bl,
        "brow_raise_right"      : br,
        "brow_raise_avg"        : brow_a,
        "brow_baseline"         : brow_baseline,
        # Head pose
        "head_yaw"              : yaw,
        "head_pitch"            : pitch,
        "head_roll"             : roll,
        # Binary flags
        "eyes_open"             : 1.0 if eye_state == "open" else 0.0,
        "is_yawning"            : is_yawning,
        "is_talking"            : is_talking,
        "is_writing_posture"    : is_writing_posture,
        "is_sleeping_posture"   : is_sleeping_posture,
        "gaze_away_sustained"   : gaze_away_sustained,
        # HUD-only (excluded from ML features)
        "_eye_state"            : eye_state,
        "_mouth_state"          : mouth_state,
        "_brow_state"           : brow_state,
        "_brow_baseline"        : brow_baseline,
        "_pitch_class"          : pitch_class,
        "_gaze_away_frames"     : gaze_away_frames,
        "_window_max_ear"       : window_max,
        "_blink_thresh"         : blink_thresh_close,
        "_iod"                  : iod,
    }


# ── FaceMeshContext ───────────────────────────────────────────────────────────
class FaceMeshContext:
    def __init__(self,
                 static_image_mode=True,
                 min_detection_confidence=0.4,
                 refine_landmarks=True,
                 personal_baseline=None):
        self.static_image_mode        = static_image_mode
        self.min_detection_confidence = min_detection_confidence
        self.personal                 = personal_baseline
        self._landmarker              = None
        self._state                   = {}

    def __enter__(self):
        ensure_model()
        mode = (_mp_vision.RunningMode.IMAGE
                if self.static_image_mode
                else _mp_vision.RunningMode.VIDEO)
        opts = _mp_vision.FaceLandmarkerOptions(
            base_options=_BaseOptions(model_asset_path=_TASK_MODEL_PATH),
            running_mode=mode,
            num_faces=1,
            min_face_detection_confidence=self.min_detection_confidence,
            min_face_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_detection_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = _mp_vision.FaceLandmarker.create_from_options(opts)
        self._frame_ts   = 0
        self._state      = {}
        return self

    def process_frame(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.static_image_mode:
            result = self._landmarker.detect(mp_img)
        else:
            self._frame_ts += 33
            result = self._landmarker.detect_for_video(mp_img, self._frame_ts)
        if not result.face_landmarks:
            return None
        lm = result.face_landmarks[0]
        return _compute_features(lm, h, w, self._state, self.personal)

    def __exit__(self, *args):
        if self._landmarker:
            self._landmarker.close()
            self._landmarker = None

    def close(self):
        self.__exit__(None, None, None)


# ── Video helpers ─────────────────────────────────────────────────────────────
def extract_features_from_video(video_path, n_frames=30):
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return []
    margin  = max(1, int(total * 0.05))
    indices = np.linspace(margin, total - 1 - margin, n_frames, dtype=int)
    frames  = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, f = cap.read()
        if ret:
            frames.append(f)
    cap.release()

    results = []
    with FaceMeshContext(static_image_mode=True) as fm:
        for f in frames:
            feats = fm.process_frame(f)
            if feats is not None:
                results.append({k: v for k, v in feats.items()
                                if not k.startswith("_")})
    return results


def aggregate_clip_features(features_list):
    if not features_list:
        return None
    import pandas as pd
    df = pd.DataFrame(features_list)

    continuous = [
        "ear_left", "ear_right", "ear_avg",
        "iris_vel_norm", "iris_vel_smooth",
        "mar", "inner_mar", "lip_compression", "mouth_open_frames",
        "gaze_horiz", "gaze_vert",
        "gaze_away_frames", "gaze_away_ratio",
        "brow_raise_left", "brow_raise_right", "brow_raise_avg",
        "head_yaw", "head_pitch", "head_roll",
    ]
    binary = [
        "eyes_open", "is_yawning", "is_talking",
        "is_writing_posture", "is_sleeping_posture",
        "gaze_away_sustained", "is_blink",
    ]

    agg = {}
    for col in continuous:
        if col in df.columns:
            agg[f"{col}_mean"] = df[col].mean()
            agg[f"{col}_std"]  = df[col].std()
            agg[f"{col}_min"]  = df[col].min()
            agg[f"{col}_max"]  = df[col].max()
    for col in binary:
        if col in df.columns:
            agg[f"{col}_rate"] = df[col].mean()

    # EAR-based blink count (works on static clips too)
    if "ear_avg" in df.columns:
        # Relative threshold: drop below 75% of clip max
        clip_ear_max = df["ear_avg"].max()
        below  = (df["ear_avg"] < clip_ear_max * 0.72).astype(int)
        blinks = int((below.diff() == 1).sum())
        agg["blink_count"] = blinks
        agg["blink_rate"]  = blinks / max(len(df), 1)

    if "head_yaw" in df.columns and "head_pitch" in df.columns:
        agg["head_movement"] = df["head_yaw"].std() + df["head_pitch"].std()

    if "iris_vel_norm" in df.columns:
        agg["iris_movement_mean"] = df["iris_vel_norm"].mean()
        agg["iris_movement_std"]  = df["iris_vel_norm"].std()
        agg["iris_still_rate"]    = float((df["iris_vel_norm"] < 0.005).mean())
        agg["iris_active_rate"]   = float(((df["iris_vel_norm"] >= 0.005) &
                                            (df["iris_vel_norm"] < 0.03)).mean())
        agg["iris_hyper_rate"]    = float((df["iris_vel_norm"] >= 0.03).mean())

    agg["face_detection_rate"] = 1.0
    return agg


# ── CLI / webcam test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    print(f"MediaPipe {mp.__version__}  |  v5")
    ensure_model()

    if len(sys.argv) >= 2:
        feats = extract_features_from_video(sys.argv[1], n_frames=30)
        print(f"Frames with face: {len(feats)}/30")
        if feats:
            agg = aggregate_clip_features(feats)
            for k, v in sorted(agg.items()):
                print(f"  {k:<42} {v:+.4f}")
        sys.exit(0)

    print("\nOpening webcam — Q to quit\n")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam"); sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)

    with FaceMeshContext(static_image_mode=False,
                         min_detection_confidence=0.4) as fm:
        while True:
            ret, frame = cap.read()
            if not ret: break
            feats = fm.process_frame(frame)
            disp  = frame.copy()
            h, w  = disp.shape[:2]

            if feats:
                ear   = feats["ear_avg"]
                wmax  = feats["_window_max_ear"]
                bthr  = feats["_blink_thresh"]
                eye   = feats["_eye_state"]
                mar   = feats["mar"]
                imar  = feats["inner_mar"]
                mth   = feats["_mouth_state"]
                brow  = feats["brow_raise_avg"]
                bb    = feats["_brow_baseline"]
                brw   = feats["_brow_state"]
                gx    = feats["gaze_horiz"]
                gv    = feats["gaze_vert"]
                yaw   = feats["head_yaw"]
                ptc   = feats["head_pitch"]
                pcl   = feats["_pitch_class"]
                ivel  = feats["iris_vel_norm"]
                isvel = feats["iris_vel_smooth"]
                blink = feats["is_blink"]
                gaway = feats["_gaze_away_frames"]

                print(f"\r  EAR:{ear:.3f}(wmax:{wmax:.3f} thr:{bthr:.3f})({eye:<6}) "
                      f"Brow:{brow:.3f}(base:{bb:.3f} {brw:<7}) "
                      f"Mouth:{mth:<8}(iMAR:{imar:.3f}) "
                      f"GazeH:{gx:+.3f} V:{gv:+.3f} "
                      f"IrisVel:{ivel:.4f}(sm:{isvel:.4f}) "
                      f"Yaw:{yaw:+.1f} Pitch:{ptc:+.1f}({pcl}) "
                      f"Away:{gaway}f Blink:{blink:.0f}",
                      end="", flush=True)

                def put(t, y, c=(220,220,220)):
                    cv2.putText(disp, t, (10, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, c, 1, cv2.LINE_AA)

                G  = (0, 200, 100)
                O  = (0, 165, 255)
                R  = (30,  50, 220)
                Gr = (160,160,160)

                ec = R if eye == "closed" else (O if eye == "drowsy" else G)
                mc = O if mth in ("yawning","open") else G
                bc = G if brw == "raised" else (O if brw == "frown" else Gr)
                ac = R if gaway > 270 else (O if gaway > 90 else G)

                cv2.rectangle(disp, (0,0), (w, 210), (20,20,20), -1)
                put(f"Eye    : {eye:<6}  EAR={ear:.3f}  wmax={wmax:.3f}  blink_thr={bthr:.3f}", 28, ec)
                put(f"Blink  : {'*** BLINK ***' if blink else 'no blink'}  count={feats.get('_blink_count',0)}", 54, G if blink else Gr)
                put(f"Mouth  : {mth:<10}  MAR={mar:.3f}  iMAR={imar:.3f}", 80, mc)
                put(f"Brow   : {brw:<7}  raise={brow:.3f}  base={bb:.3f}  raised_thr={bb*1.06:.3f}", 106, bc)
                put(f"Head   : Yaw={yaw:+.1f}°  Pitch={ptc:+.1f}°  ({pcl})", 132)
                put(f"Gaze   : H={gx:+.3f}  V={gv:+.3f}  away={gaway}f", 158, ac)
                put(f"IrisVel: norm={ivel:.4f}  smooth={isvel:.4f}", 184)
            else:
                cv2.rectangle(disp, (0,0), (w,50), (20,20,20), -1)
                cv2.putText(disp, "NO FACE", (10,32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30,50,220), 2, cv2.LINE_AA)
                print("\r  NO FACE" + " "*80, end="", flush=True)

            cv2.putText(disp, "Q: quit", (w-70, h-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80,80,80), 1)
            cv2.imshow("ClassSense — Feature Test v5", disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("\nDone.")

# ── Task model path (used by classroom monitor) ───────────────────────────────
_TASK_MODEL_PATH = "outputs/face_landmarker.task"

def ensure_model():
    """Download face_landmarker.task if not present."""
    import os
    if not os.path.exists(_TASK_MODEL_PATH):
        _download_task_model()

def iris_centers(lm, w, h):
    """Returns ((lx,ly), (rx,ry)) iris center coordinates."""
    lx = np.mean([lm[i].x * w for i in LEFT_IRIS])
    ly = np.mean([lm[i].y * h for i in LEFT_IRIS])
    rx = np.mean([lm[i].x * w for i in RIGHT_IRIS])
    ry = np.mean([lm[i].y * h for i in RIGHT_IRIS])
    return (lx, ly), (rx, ry)

def inter_ocular_distance(lm, w, h):
    """Distance between left and right eye centers — for normalization."""
    (lx, ly), (rx, ry) = iris_centers(lm, w, h)
    return _dist((lx, ly), (rx, ry)) + 1e-6

def classify_head_pitch(pitch):
    """Classify pitch angle into posture states."""
    if pitch < -35:   return "sleeping_posture"
    if pitch < -15:   return "writing_posture"
    return "normal"

def classify_mouth_state(mar, imar, mouth_open_frames=0, personal=None):
    """Extended mouth state with open frame count."""
    t_yawn = personal.get("mar_yawn",   0.50) if personal else 0.50
    t_open = personal.get("mar_closed", 0.28) if personal else 0.28
    if imar > 0.25 or mar > t_yawn:   return "yawning"
    if mar > t_open or mouth_open_frames > 5: return "open"
    return "closed"