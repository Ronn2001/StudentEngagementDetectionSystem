"""
_02_build_dataset.py

Processes every video in master_index.csv and extracts geometric features.
Saves outputs/feature_dataset.csv — one row per clip, ~60 columns.

Runtime: ~2-4 hours for full DAiSEE (8570 clips).
Has resume support: re-run safely if interrupted.

Usage:
    python _02_build_dataset.py
    python _02_build_dataset.py --split train    # only process train split
    python _02_build_dataset.py --limit 100      # quick test on 100 clips
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm

from _001_feature_extractor import extract_features_from_video, aggregate_clip_features

# ── Config ────────────────────────────────────────────────────────────────────
MASTER_CSV   = "outputs/master_index.csv"
OUTPUT_CSV   = "outputs/feature_dataset.csv"
N_FRAMES     = 30    # frames to sample per clip (more = better features, slower)
SAVE_EVERY   = 50    # save partial results every N clips


def engagement_label(score):
    """
    3-class label (kept for stats reporting):
      0 (Very Low)  → disengaged
      1 (Low)       → low
      2 (High)      → engaged
      3 (Very High) → highly_engaged
    """
    if score == 0:   return "disengaged"
    elif score == 1: return "low"
    elif score == 2: return "engaged"
    else:            return "highly_engaged"


def engagement_binary(score):
    """
    Binary label.
    DAiSEE scores: 0=Very Low, 1=Low, 2=High, 3=Very High.
    Score >= 2 (High OR Very High) = engaged.
    Score <= 1 (Very Low or Low)   = disengaged.
    Previously only score==3 was engaged — too strict, caused ~80% disengaged
    training data and a model that never learns "normal attentive sitting".
    """
    return "engaged" if score >= 2 else "disengaged"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=None,
                        help="Process only this split: train / val / test")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N clips (for testing)")
    args = parser.parse_args()

    # Load master index
    master_df = pd.read_csv(MASTER_CSV)
    master_df["clip_id"] = master_df["clip_id"].astype(str).str.strip()

    if args.split:
        master_df = master_df[master_df["split"] == args.split].copy()
        print(f"Processing split: {args.split} ({len(master_df)} clips)")

    if args.limit:
        master_df = master_df.head(args.limit).copy()
        print(f"Limiting to {args.limit} clips")

    # Load already-processed clips for resume support
    done_clips = set()
    existing_rows = []
    if os.path.exists(OUTPUT_CSV):
        existing_df = pd.read_csv(OUTPUT_CSV)
        done_clips  = set(existing_df["clip_id"].astype(str).tolist())
        existing_rows = existing_df.to_dict("records")
        print(f"Resuming: {len(done_clips)} clips already processed")

    todo = master_df[~master_df["clip_id"].isin(done_clips)]
    print(f"Clips to process: {len(todo)}")

    if len(todo) == 0:
        print("Nothing to do — dataset already complete.")
        return

    # Process clips
    all_rows  = list(existing_rows)
    no_face   = 0
    errors    = 0

    for i, (_, row) in enumerate(tqdm(todo.iterrows(), total=len(todo),
                                      desc="Extracting features")):
        clip_id    = str(row["clip_id"]).strip()
        video_path = str(row["video_path"]).strip()
        split      = str(row["split"]).strip()
        eng_score  = int(row["engagement"])

        try:
            frame_feats = extract_features_from_video(video_path, n_frames=N_FRAMES)

            if not frame_feats:
                no_face += 1
                # Save a row with NaN features so we know it was attempted
                all_rows.append({
                    "clip_id"         : clip_id,
                    "split"           : split,
                    "engagement_score": eng_score,
                    "label_binary"    : engagement_binary(eng_score),
                    "label_3class"    : engagement_label(eng_score),
                    "face_detected"   : False,
                })
                continue

            agg = aggregate_clip_features(frame_feats)
            if agg is None:
                no_face += 1
                continue

            agg["clip_id"]          = clip_id
            agg["split"]            = split
            agg["engagement_score"] = eng_score
            agg["label_binary"]     = engagement_binary(eng_score)
            agg["label_3class"]     = engagement_label(eng_score)
            agg["face_detected"]    = True
            agg["frames_with_face"] = len(frame_feats)

            all_rows.append(agg)

        except Exception as e:
            errors += 1
            tqdm.write(f"[ERROR] {clip_id}: {e}")
            continue

        # Save periodically
        if (i + 1) % SAVE_EVERY == 0:
            pd.DataFrame(all_rows).to_csv(OUTPUT_CSV, index=False)
            tqdm.write(f"  Saved {len(all_rows)} rows so far "
                       f"(no_face={no_face}, errors={errors})")

    # Final save
    final_df = pd.DataFrame(all_rows)
    final_df.to_csv(OUTPUT_CSV, index=False)

    print(f"\n{'='*55}")
    print(f"Done!")
    print(f"  Total rows saved  : {len(final_df)}")
    print(f"  No face detected  : {no_face}")
    print(f"  Errors            : {errors}")

    # Show label distribution
    detected = final_df[final_df["face_detected"] == True]
    print(f"\nFace detected in {len(detected)}/{len(final_df)} clips "
          f"({len(detected)/len(final_df):.1%})")

    print("\nBinary label distribution:")
    for split in ["train", "val", "test"]:
        sub = detected[detected["split"] == split]
        if len(sub) == 0:
            continue
        vc = sub["label_binary"].value_counts()
        eng = vc.get("engaged", 0)
        dis = vc.get("disengaged", 0)
        print(f"  {split:6s}: engaged={eng:4d}  disengaged={dis:4d}  "
              f"ratio={eng/(eng+dis+1e-6):.1%} engaged")

    print("\n3-class label distribution (train):")
    tr = detected[detected["split"] == "train"]
    print(tr["label_3class"].value_counts())
    print(f"\nFeature dataset saved → {OUTPUT_CSV}")
    print(f"Feature columns: {[c for c in final_df.columns if c not in ['clip_id','split','engagement_score','label_binary','label_3class','face_detected','frames_with_face']]}")


if __name__ == "__main__":
    main()