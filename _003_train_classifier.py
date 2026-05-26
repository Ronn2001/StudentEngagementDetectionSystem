"""
_03_train_classifier.py

Trains MLP + GBT on geometric feature CSV.
Fix: labels encoded as integers before training.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, balanced_accuracy_score)
from sklearn.utils import resample

os.makedirs("outputs/models", exist_ok=True)

META_COLS = ["clip_id", "split", "engagement_score",
             "label_binary", "label_3class", "face_detected", "frames_with_face"]

LABEL_NAMES = ["disengaged", "engaged"]   # index 0 = disengaged, 1 = engaged


def load_and_prepare(csv_path):
    df = pd.read_csv(csv_path)
    df["clip_id"]      = df["clip_id"].astype(str).str.strip()
    df["label_binary"] = df["label_binary"].astype(str).str.strip()

    # Only clips where face was detected
    df = df[df["face_detected"] == True].copy()
    print(f"Clips with face detected : {len(df)}")

    feature_cols = [c for c in df.columns if c not in META_COLS]
    df = df.dropna(subset=feature_cols)
    print(f"Clips after dropping NaN : {len(df)}")
    return df, feature_cols


def balance_dataset(df):
    counts = df["label_binary"].value_counts()
    n_min  = counts.min()
    parts  = []
    for cls in counts.index:
        sub = df[df["label_binary"] == cls]
        parts.append(resample(sub, replace=False, n_samples=n_min, random_state=42))
    balanced = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Balanced: {balanced['label_binary'].value_counts().to_dict()}")
    return balanced


def encode_labels(series):
    """Convert string labels to int: disengaged=0, engaged=1."""
    return (series == "engaged").astype(int).values


def evaluate(model, X, y_int, split_name):
    preds = model.predict(X)
    acc   = accuracy_score(y_int, preds)
    bacc  = balanced_accuracy_score(y_int, preds)
    print(f"\n--- {split_name} ---")
    print(f"Accuracy          : {acc:.4f}")
    print(f"Balanced accuracy : {bacc:.4f}")
    print(classification_report(y_int, preds, target_names=LABEL_NAMES))
    print(f"Confusion matrix:\n{confusion_matrix(y_int, preds)}")
    return acc, bacc


def main():
    print("=" * 60)
    print("Loading feature dataset...")
    df, feature_cols = load_and_prepare("outputs/feature_dataset.csv")

    print(f"\nFeature count : {len(feature_cols)}")
    print(f"Feature list  : {feature_cols[:8]} ...")

    # Sanity check: warn if old feature names (pre-v5 extractor) are present
    old_features = {"iris_vel_x_mean", "iris_vel_y_mean", "iris_vel_mag_mean",
                    "looking_fwd_rate", "iris_vel_x_std", "eye_state_open_rate"}
    found_old = old_features & set(feature_cols)
    if found_old:
        print(f"\n⚠️  WARNING: Old feature names detected: {found_old}")
        print("   This means feature_dataset.csv was built with an old extractor.")
        print("   Delete feature_dataset.csv and re-run _002_build_dataset.py first!\n")

    # ── Splits ────────────────────────────────────────────────────────────────
    train_df = df[df["split"] == "train"].copy()
    val_df   = df[df["split"] == "val"].copy()
    test_df  = df[df["split"] == "test"].copy()

    print(f"\nRaw  train:{len(train_df)}  val:{len(val_df)}  test:{len(test_df)}")
    print("\nTrain label dist (raw):")
    print(train_df["label_binary"].value_counts())

    print("\nBalancing training set...")
    train_bal = balance_dataset(train_df)

    # ── Arrays ────────────────────────────────────────────────────────────────
    X_train = train_bal[feature_cols].values.astype(np.float64)
    X_val   = val_df[feature_cols].values.astype(np.float64)
    X_test  = test_df[feature_cols].values.astype(np.float64)

    # Integer labels  (sklearn MLP requires this)
    y_train = encode_labels(train_bal["label_binary"])
    y_val   = encode_labels(val_df["label_binary"])
    y_test  = encode_labels(test_df["label_binary"])

    print(f"\ny_train dtype: {y_train.dtype}  unique: {np.unique(y_train)}")

    # ── Scale ─────────────────────────────────────────────────────────────────
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    with open("outputs/models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("outputs/models/feature_names.txt", "w") as f:
        f.write("\n".join(feature_cols))
    print("Scaler + feature names saved.")

    # ── MLP ───────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Training MLP...")
    mlp = MLPClassifier(
        hidden_layer_sizes  = (256, 128, 64, 32),   # deeper for richer features
        activation          = "relu",
        solver              = "adam",
        alpha               = 5e-4,                 # lighter L2 — don't overfit
        batch_size          = 128,
        learning_rate       = "adaptive",
        learning_rate_init  = 1e-3,
        max_iter            = 400,
        early_stopping      = True,
        validation_fraction = 0.1,
        n_iter_no_change    = 20,
        random_state        = 42,
        verbose             = True,
    )
    mlp.fit(X_train, y_train)

    print("\nMLP Results:")
    mlp_val_acc,  mlp_val_bacc  = evaluate(mlp, X_val,  y_val,  "Validation")
    mlp_test_acc, mlp_test_bacc = evaluate(mlp, X_test, y_test, "Test")

    with open("outputs/models/mlp_model.pkl", "wb") as f:
        pickle.dump(mlp, f)
    print("Saved → outputs/models/mlp_model.pkl")

    # ── GBT ───────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Training Gradient Boosted Trees...")
    gbt = GradientBoostingClassifier(
        n_estimators      = 400,          # more trees = better generalisation
        max_depth         = 5,            # slightly deeper — features are richer now
        learning_rate     = 0.04,
        subsample         = 0.75,
        min_samples_split = 8,
        min_samples_leaf  = 4,
        random_state      = 42,
        verbose           = 1,
    )
    gbt.fit(X_train, y_train)

    print("\nGBT Results:")
    gbt_val_acc,  gbt_val_bacc  = evaluate(gbt, X_val,  y_val,  "Validation")
    gbt_test_acc, gbt_test_bacc = evaluate(gbt, X_test, y_test, "Test")

    with open("outputs/models/gbt_model.pkl", "wb") as f:
        pickle.dump(gbt, f)
    print("Saved → outputs/models/gbt_model.pkl")

    # ── Feature importance ────────────────────────────────────────────────────
    print("\n--- Top 15 features (GBT) ---")
    imp = pd.Series(gbt.feature_importances_, index=feature_cols)
    for feat, v in imp.sort_values(ascending=False).head(15).items():
        print(f"  {feat:<38} {v:.4f}  {'█'*int(v*200)}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("SUMMARY")
    print(f"  MLP  val  acc={mlp_val_acc:.4f}  balanced={mlp_val_bacc:.4f}")
    print(f"  MLP  test acc={mlp_test_acc:.4f}  balanced={mlp_test_bacc:.4f}")
    print(f"  GBT  val  acc={gbt_val_acc:.4f}  balanced={gbt_val_bacc:.4f}")
    print(f"  GBT  test acc={gbt_test_acc:.4f}  balanced={gbt_test_bacc:.4f}")

    best = "mlp" if mlp_val_bacc >= gbt_val_bacc else "gbt"
    print(f"\n  Best model: {best.upper()}")
    print(f"  → Set MODEL_TYPE = \"{best}\" in _04_demo.py")

    with open("outputs/training_report.txt", "w") as f:
        f.write(f"MLP  val acc={mlp_val_acc:.4f} bal={mlp_val_bacc:.4f}\n")
        f.write(f"MLP  test acc={mlp_test_acc:.4f} bal={mlp_test_bacc:.4f}\n")
        f.write(f"GBT  val acc={gbt_val_acc:.4f} bal={gbt_val_bacc:.4f}\n")
        f.write(f"GBT  test acc={gbt_test_acc:.4f} bal={gbt_test_bacc:.4f}\n")
        f.write(f"Best: {best}\n")
    print("Report → outputs/training_report.txt")


if __name__ == "__main__":
    main()