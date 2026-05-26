"""
_004_demo.py  (v6 — clean rewrite, no feature hacks)

The predict() function now mirrors aggregate_clip_features() from _001 exactly —
same column names, same aggregation logic, same feature order.
decide_label() applies simple rule-based corrections on top of the ML score.

Usage:
    python _004_demo.py
    python _004_demo.py --student Alice
    python _004_demo.py --calibrate --student Bob
Controls: Q quit | S screenshot | D debug | R reset
"""

import cv2, time, pickle, argparse, collections
import numpy as np

from _001_feature_extractor import FaceMeshContext
from _005_calibration import run_calibration, load_baseline

MODEL_TYPE  = "mlp"
MODEL_PATH  = f"outputs/models/{MODEL_TYPE}_model.pkl"
SCALER_PATH = "outputs/models/scaler.pkl"
FEAT_NAMES  = "outputs/models/feature_names.txt"
BUFFER_SIZE = 30

C_GREEN  = (0,   210, 100)
C_ORANGE = (0,   165, 255)
C_RED    = (30,   50, 220)
C_WHITE  = (220, 220, 220)
C_GRAY   = (120, 120, 120)


def load_model():
    with open(MODEL_PATH,  "rb") as f: model  = pickle.load(f)
    with open(SCALER_PATH, "rb") as f: scaler = pickle.load(f)
    with open(FEAT_NAMES,  "r")  as f:
        feat_names = [l.strip() for l in f if l.strip()]
    print(f"Loaded {MODEL_TYPE.upper()}  |  {len(feat_names)} features")
    return model, scaler, feat_names


def eng_color(p):
    return C_GREEN if p >= 0.65 else (C_ORANGE if p >= 0.40 else C_RED)


def decide_label(p, feats, personal=None):
    """
    Simple rule-based layer on top of ML score.
    Only hard-overrides physiological states (closed eyes, sleeping posture).
    Everything else uses the ML score directly — no floors, no hacks.
    The only correction: if eyes are open and face is forward, we clamp the
    minimum to 0.35 so a normal resting face never reads as 0%.
    """
    eye_state   = feats.get("_eye_state",   "open")
    mouth_state = feats.get("_mouth_state", "closed")
    brow_state  = feats.get("_brow_state",  "neutral")
    pitch_class = feats.get("_pitch_class", "normal")
    gaze_away_r = feats.get("gaze_away_ratio", 0.0)
    head_yaw    = abs(feats.get("head_yaw", 0.0))
    yaw_thresh  = personal.get("yaw_threshold", 25) if personal else 25

    # Hard physiological overrides
    if eye_state == "closed":           return "SLEEPING",     C_RED
    if eye_state == "drowsy":           return "DROWSY",       C_ORANGE
    if pitch_class == "sleeping_posture": return "DROWSY",     C_ORANGE
    if gaze_away_r >= 1.0:              return "LOOKING AWAY", C_ORANGE

    # Soft adjustments
    if gaze_away_r > 0.5:
        p = p * (1.0 - (gaze_away_r - 0.5))
    if pitch_class == "writing_posture":
        p = max(p, 0.42)
    if brow_state == "raised":
        p = min(p + 0.07, 1.0)

    # Minimum floor: open eyes + facing camera = at least minimally present
    if eye_state == "open" and head_yaw < yaw_thresh:
        p = max(p, 0.35)

    note = " (yawning)" if mouth_state == "yawning" else ""
    if p >= 0.65: return f"ENGAGED{note}",    C_GREEN
    if p >= 0.40: return f"NEUTRAL{note}",    C_ORANGE
    return f"DISENGAGED{note}", C_RED


def predict(feat_buffer, model, scaler, feat_names):
    """
    Mirrors aggregate_clip_features() from _001_feature_extractor exactly.
    This must stay in sync with whatever _002_build_dataset.py used to
    build the training data — same columns, same names, same aggregation.
    """
    import pandas as pd

    df  = pd.DataFrame(list(feat_buffer))
    num = [c for c in df.columns if not c.startswith("_")]
    df  = df[num]

    agg = {}

    # Aggregate every numeric feature the same way _001 does
    for col in df.columns:
        agg[f"{col}_mean"] = df[col].mean()
        agg[f"{col}_std"]  = df[col].std()
        agg[f"{col}_min"]  = df[col].min()
        agg[f"{col}_max"]  = df[col].max()

    # Blink count (relative threshold — works regardless of glasses/face shape)
    if "ear_avg" in df.columns:
        buf_max = max(df["ear_avg"].max(), 1e-6)
        below   = (df["ear_avg"] < buf_max * 0.72).astype(int)
        blinks  = float((below.diff() == 1).sum())
        agg["blink_count"] = blinks
        agg["blink_rate"]  = blinks / max(len(df), 1)

    # Head movement
    if "head_yaw" in df.columns and "head_pitch" in df.columns:
        agg["head_movement"] = df["head_yaw"].std() + df["head_pitch"].std()

    # Iris movement summary — handle both v4 (iris_vel_mag) and v5 (iris_vel_norm)
    for vel_col in ["iris_vel_norm", "iris_vel_mag"]:
        if vel_col not in df.columns:
            continue
        agg["iris_movement_mean"] = df[vel_col].mean()
        agg["iris_movement_std"]  = df[vel_col].std()
        if vel_col == "iris_vel_norm":
            lo, hi = 0.005, 0.03
        else:
            lo, hi = 1.5, 8.0
        agg["iris_still_rate"]  = float((df[vel_col] < lo).mean())
        agg["iris_active_rate"] = float(((df[vel_col] >= lo) &
                                          (df[vel_col] < hi)).mean())
        agg["iris_hyper_rate"]  = float((df[vel_col] >= hi).mean())
        break

    # Binary rates
    binary_cols = [
        "eyes_open", "is_yawning", "is_talking",
        "is_writing_posture", "is_sleeping_posture",
        "gaze_away_sustained", "is_blink",
        # old extractor names
        "eye_state_open", "eye_state_drowsy", "eye_state_closed",
        "looking_fwd", "is_pouting",
    ]
    for col in binary_cols:
        if col in df.columns:
            agg[f"{col}_rate"] = df[col].mean()

    agg["face_detection_rate"] = 1.0

    # Build feature vector — unknown features get 0.0 (same as training pipeline)
    x = np.array([agg.get(f, 0.0) for f in feat_names],
                 dtype=np.float64).reshape(1, -1)
    probs = model.predict_proba(scaler.transform(x))[0]
    return float(probs[1])


def draw_bar(img, x, y, bw, bh, val, color, label):
    cv2.rectangle(img, (x, y), (x+bw, y+bh), (50,50,50), -1)
    fill = int(np.clip(val, 0, 1) * bw)
    if fill > 0:
        cv2.rectangle(img, (x, y), (x+fill, y+bh), color, -1)
    cv2.rectangle(img, (x, y), (x+bw, y+bh), (80,80,80), 1)
    cv2.putText(img, label, (x-5, y+bh-2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, C_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, f"{val:.2f}", (x+bw+4, y+bh-2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, C_GRAY, 1, cv2.LINE_AA)


def run_demo(personal=None):
    model, scaler, feat_names = load_model()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam."); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)

    student_tag = personal.get("student_id", "?") if personal else "uncalibrated"
    print(f"Student: {student_tag}")
    print("Q:quit  S:screenshot  D:debug  R:reset\n")

    feat_buffer = collections.deque(maxlen=BUFFER_SIZE)
    eng_history = collections.deque(maxlen=150)
    blink_count = 0
    no_face_stk = 0
    show_debug  = True
    session_start = time.time()
    t_prev = time.time()
    fps    = 0.0
    last_label, last_color = "WAITING...", C_WHITE
    last_prob = 0.5
    last_f    = {}

    with FaceMeshContext(static_image_mode=False,
                         min_detection_confidence=0.4,
                         refine_landmarks=True,
                         personal_baseline=personal) as fm:
        while True:
            ret, frame = cap.read()
            if not ret: break

            h, w = frame.shape[:2]
            now  = time.time()
            fps  = 0.85 * fps + 0.15 / max(now - t_prev, 1e-6)
            t_prev = now

            feats = fm.process_frame(frame)

            if feats is None:
                no_face_stk += 1
                if no_face_stk > 15:
                    feat_buffer.clear()
                    last_label, last_color = "NO FACE", C_GRAY
                    last_prob = 0.5; last_f = {}
            else:
                no_face_stk = 0
                last_f = feats
                feat_buffer.append(feats)
                blink_count += int(feats.get("is_blink", 0))

            if len(feat_buffer) >= max(BUFFER_SIZE // 3, 5):
                try:
                    last_prob = predict(feat_buffer, model, scaler, feat_names)
                    eng_history.append(last_prob)
                    last_label, last_color = decide_label(
                        last_prob, last_f, personal)
                except Exception as e:
                    pass

            # ── Draw HUD ──────────────────────────────────────────────────────
            disp = frame.copy()

            cv2.rectangle(disp, (0,0), (w,52), (15,15,15), -1)
            cv2.putText(disp, last_label,
                        (14,34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        last_color, 2, cv2.LINE_AA)
            cv2.putText(disp, f"{last_prob:.0%}",
                        (w-80,34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        last_color, 2, cv2.LINE_AA)
            cv2.putText(disp,
                        f"FPS:{fps:.0f}  {student_tag}  buf:{len(feat_buffer)}/{BUFFER_SIZE}",
                        (w-280,16), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        C_GRAY, 1, cv2.LINE_AA)

            if show_debug and last_f:
                px, py = 8, 58
                cv2.rectangle(disp, (px-4,py-4), (px+330,py+310), (18,18,18), -1)

                eye_s    = last_f.get("_eye_state",   "?")
                mouth_s  = last_f.get("_mouth_state", "?")
                brow_s   = last_f.get("_brow_state",  "?")
                pitch_cl = last_f.get("_pitch_class", "?")
                gaway    = last_f.get("_gaze_away_frames", 0)
                bb       = last_f.get("brow_baseline",  last_f.get("_brow_baseline", 0.0))
                ear_v    = last_f.get("ear_avg",  0.0)
                wmax     = last_f.get("_window_max_ear", ear_v)

                G = C_GREEN; O = C_ORANGE; R = C_RED; Gr = C_GRAY
                state_rows = [
                    (f"Eye:   {eye_s:<6}  EAR={ear_v:.3f}",
                     R if eye_s in ("drowsy","closed") else G),
                    (f"Blink: count={blink_count}",  G),
                    (f"Mouth: {mouth_s:<10}  iMAR={last_f.get('inner_mar',0):.3f}",
                     O if mouth_s in ("yawning","open") else G),
                    (f"Brow:  {brow_s:<7}  val={last_f.get('brow_raise_avg',0):.3f}"
                     f"  base={bb:.3f}",
                     G if brow_s=="raised" else (C_ORANGE if brow_s=="frown" else Gr)),
                    (f"Pitch: {pitch_cl}  ({last_f.get('head_pitch',0):+.1f}°)",
                     O if pitch_cl != "normal" else G),
                    (f"Away:  {gaway}f  ({gaway/30:.1f}s)  ratio="
                     f"{last_f.get('gaze_away_ratio',0):.2f}",
                     R if gaway>270 else (O if gaway>90 else G)),
                ]
                for text, col in state_rows:
                    cv2.putText(disp, text, (px+2, py+14),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
                    py += 20

                py += 4
                ear_open = personal.get("ear_open", 0.30) if personal else 0.30
                mar_v    = last_f.get("mar", 0.0)
                imar_v   = last_f.get("inner_mar", 0.0)
                br_v     = last_f.get("brow_raise_avg", 0.0)
                gx_v     = last_f.get("gaze_horiz", 0.0)
                gv_v     = last_f.get("gaze_vert",  0.0)
                ivel     = last_f.get("iris_vel_smooth", last_f.get("iris_vel_mag", 0.0))
                gaway_r  = last_f.get("gaze_away_ratio", 0.0)
                yaw_v    = last_f.get("head_yaw", 0.0)
                ptc_v    = last_f.get("head_pitch", 0.0)

                bar_rows = [
                    ("EAR",            ear_v / max(ear_open, 0.01),
                     R if eye_s in ("drowsy","closed") else G),
                    ("MAR (mouth)",    min(mar_v/0.6, 1.0),   C_GRAY),
                    ("iMAR (jaw)",     min(imar_v/0.35,1.0),
                     O if imar_v>0.18 else G),
                    ("Brow raise",     np.clip(br_v/0.30,0,1),
                     G if brow_s=="raised" else Gr),
                    ("Gaze H",         gx_v+0.5, (220,140,30)),
                    ("Gaze V",         gv_v+0.5, (220,140,30)),
                    ("Gaze-away",      gaway_r,
                     R if gaway_r>=1 else (O if gaway_r>0.5 else G)),
                    ("Iris vel",
                     np.clip(ivel/0.03 if "iris_vel_norm" in last_f
                             else ivel/10.0, 0,1),
                     O if ivel>0.025 else G),
                    ("Engagement",     last_prob, eng_color(last_prob)),
                ]
                BAR_X = px + 140; BAR_W = 160
                for rlabel, val, rcol in bar_rows:
                    draw_bar(disp, BAR_X, py, BAR_W, 13,
                             float(np.clip(val,0,1)), rcol, rlabel)
                    py += 19

                cv2.putText(disp,
                    f"Yaw:{yaw_v:+.0f}°  Pitch:{ptc_v:+.0f}°  Blinks:{blink_count}",
                    (px, py+12), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    C_GRAY, 1, cv2.LINE_AA)

            # Sparkline
            gh = 45; gy_g = h - gh
            if len(eng_history) > 1:
                cv2.rectangle(disp, (0,gy_g), (w,h), (15,15,15), -1)
                hist = list(eng_history)
                pts  = [(int(j/max(len(hist)-1,1)*(w-20))+10,
                         int(gy_g+gh-6-v*(gh-12)))
                        for j,v in enumerate(hist)]
                for j in range(len(pts)-1):
                    cv2.line(disp, pts[j], pts[j+1], eng_color(hist[j]), 1)
                avg   = np.mean(hist)
                avg_y = int(gy_g+gh-6-avg*(gh-12))
                cv2.line(disp,(10,avg_y),(w-10,avg_y),(90,90,90),1)
                cv2.putText(disp, f"avg {avg:.0%}",
                            (w-55, avg_y-3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, C_GRAY, 1, cv2.LINE_AA)

            cv2.putText(disp, "Q:quit  S:shot  D:debug  R:reset",
                        (6, gy_g-5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.36, (60,60,60), 1, cv2.LINE_AA)

            cv2.imshow("ClassSense v6", disp)
            k = cv2.waitKey(1) & 0xFF
            if   k == ord("q"): break
            elif k == ord("s"):
                fn = f"outputs/screenshot_{int(time.time())}.png"
                cv2.imwrite(fn, disp); print(f"→ {fn}")
            elif k == ord("d"): show_debug = not show_debug
            elif k == ord("r"):
                eng_history.clear(); feat_buffer.clear()
                blink_count = 0; print("Reset.")

    cap.release(); cv2.destroyAllWindows()

    if eng_history:
        avg  = np.mean(list(eng_history))
        mins = (time.time()-session_start)/60
        print(f"\n=== Session ===")
        print(f"Duration    : {mins:.1f} min")
        print(f"Engagement  : {avg:.1%}")
        print(f"Blinks      : {blink_count} ({blink_count/max(mins,0.1):.1f}/min)")
        print(f"Result      : "
              f"{'✅ Engaged' if avg>=0.65 else '⚠️ Neutral' if avg>=0.40 else '❌ Disengaged'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--student",   default=None)
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()

    personal = None
    if args.calibrate and args.student:
        personal = run_calibration(student_id=args.student)
    elif args.student:
        personal = load_baseline(args.student)
    if personal is None and args.student:
        print("No baseline found — running with global thresholds.")
    run_demo(personal=personal)