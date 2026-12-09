# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

INPUT = Path("results/eval_real_fake/ground_truth.csv")
OUTPUT_DIR = Path("results/spai_analysis")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

if not INPUT.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT}")

df = pd.read_csv(INPUT)

required_columns = {"image", "split", "class", "spai"}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df[["image", "split", "class", "spai"]].copy()

df["class"] = pd.to_numeric(df["class"], errors="raise").astype(int)
df["spai"] = pd.to_numeric(df["spai"], errors="raise")

if df["image"].duplicated().any():
    duplicated = df[df["image"].duplicated()]["image"].tolist()
    raise ValueError(f"Duplicate image names: {duplicated}")

if set(df["class"].unique()) != {0, 1}:
    raise ValueError(
        f"Expected classes 0 and 1, got {df['class'].unique()}"
    )

if not np.isfinite(df["spai"]).all():
    raise ValueError("SPAI scores contain NaN or infinity")

if not df["spai"].between(0, 1).all():
    raise ValueError("SPAI scores are outside [0, 1]")

# Assumption:
# class 0 = Real
# class 1 = Fake / AI-generated
y_true = df["class"].to_numpy()
scores = df["spai"].to_numpy()

print("\n=== Dataset ===")
print(f"Total images: {len(df)}")
print("\nClass counts:")
print(df["class"].value_counts().sort_index())

print("\nClass mapping:")
print("0 = Real")
print("1 = Fake / AI-generated")

# --------------------------------------------------
# 3. ROC and PR metrics
# --------------------------------------------------

roc_auc = roc_auc_score(y_true, scores)
average_precision = average_precision_score(y_true, scores)

fpr, tpr, roc_thresholds = roc_curve(y_true, scores)

precision_curve, recall_curve, pr_thresholds = (
    precision_recall_curve(y_true, scores)
)

# --------------------------------------------------
# 4. Threshold analysis
# --------------------------------------------------

thresholds = np.unique(
    np.concatenate([
        scores,
        np.array([0.0, 0.5, 1.0])
    ])
)

threshold_rows = []

for threshold in thresholds:
    y_pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    specificity = (
        tn / (tn + fp) if (tn + fp) else 0
    )

    accuracy = accuracy_score(y_true, y_pred)

    youden_j = recall + specificity - 1

    threshold_rows.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "youden_j": youden_j,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    })

threshold_df = pd.DataFrame(threshold_rows)

# Best threshold based on F1
best_f1_row = threshold_df.loc[
    threshold_df["f1"].idxmax()
]

best_f1_threshold = best_f1_row["threshold"]

# Best threshold based on Youden's J
best_youden_row = threshold_df.loc[
    threshold_df["youden_j"].idxmax()
]

best_youden_threshold = best_youden_row["threshold"]

threshold_df.to_csv(
    OUTPUT_DIR / "threshold_analysis.csv",
    index=False
)

# --------------------------------------------------
# 5. Predictions
# --------------------------------------------------

# Fixed threshold
df["predicted_0_5"] = (df["spai"] >= 0.5).astype(int)

# Exploratory threshold selected on this dataset
df["predicted_best_f1"] = (
    df["spai"] >= best_f1_threshold
).astype(int)

df["correct_0_5"] = (
    df["class"] == df["predicted_0_5"]
)

df["correct_best_f1"] = (
    df["class"] == df["predicted_best_f1"]
)

df["error_type_0_5"] = np.select(
    [
        (df["class"] == 0) & (df["predicted_0_5"] == 1),
        (df["class"] == 1) & (df["predicted_0_5"] == 0),
    ],
    [
        "False Positive: Real classified as Fake",
        "False Negative: Fake classified as Real",
    ],
    default="Correct",
)

df.to_csv(
    OUTPUT_DIR / "merged_results.csv",
    index=False
)

misclassified = df[
    ~df["correct_0_5"]
].copy()

misclassified.to_csv(
    OUTPUT_DIR / "misclassified_images.csv",
    index=False
)

# --------------------------------------------------
# 6. Confusion matrix
# --------------------------------------------------

y_pred_05 = df["predicted_0_5"].to_numpy()

cm = confusion_matrix(
    y_true,
    y_pred_05,
    labels=[0, 1]
)

fig, ax = plt.subplots(figsize=(6, 5))

im = ax.imshow(cm)

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Real", "Fake"])
ax.set_yticklabels(["Real", "Fake"])

ax.set_xlabel("Predicted")
ax.set_ylabel("Ground Truth")
ax.set_title("SPAI Confusion Matrix (threshold=0.5)")

for i in range(2):
    for j in range(2):
        ax.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center"
        )

fig.colorbar(im, ax=ax)
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=200
)

plt.close(fig)

# --------------------------------------------------
# 7. ROC curve
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 6))

ax.plot(
    fpr,
    tpr,
    label=f"SPAI ROC-AUC = {roc_auc:.4f}"
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("SPAI ROC Curve")
ax.legend()
ax.grid(True)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "roc_curve.png",
    dpi=200
)

plt.close(fig)

# --------------------------------------------------
# 8. Precision-Recall curve
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 6))

ax.plot(
    recall_curve,
    precision_curve,
    label=f"Average Precision = {average_precision:.4f}"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("SPAI Precision-Recall Curve")
ax.legend()
ax.grid(True)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "precision_recall_curve.png",
    dpi=200
)

plt.close(fig)

# --------------------------------------------------
# 9. Score distribution
# --------------------------------------------------

real_scores = df.loc[df["class"] == 0, "spai"]
fake_scores = df.loc[df["class"] == 1, "spai"]

fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(
    real_scores,
    bins=10,
    alpha=0.7,
    label="Real"
)

ax.hist(
    fake_scores,
    bins=10,
    alpha=0.7,
    label="Fake"
)

ax.axvline(
    0.5,
    linestyle="--",
    label="Threshold 0.5"
)

ax.axvline(
    best_f1_threshold,
    linestyle=":",
    label=f"Best F1 threshold={best_f1_threshold:.4f}"
)

ax.set_xlabel("SPAI Score")
ax.set_ylabel("Number of Images")
ax.set_title("SPAI Score Distribution")
ax.legend()
ax.grid(True)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "score_distribution.png",
    dpi=200
)

plt.close(fig)

# --------------------------------------------------
# 10. Report
# --------------------------------------------------

report = []

report.append("=== SPAI Evaluation Report ===")
report.append(f"Dataset: {INPUT}")
report.append(f"Total images: {len(df)}")
report.append(f"Real images: {int((y_true == 0).sum())}")
report.append(f"Fake images: {int((y_true == 1).sum())}")
report.append("")
report.append("Class mapping: 0=Real, 1=Fake")
report.append("")
report.append(f"ROC-AUC: {roc_auc:.6f}")
report.append(f"Average Precision: {average_precision:.6f}")
report.append("")
report.append("=== Threshold 0.5 ===")
report.append(
    classification_report(
        y_true,
        y_pred_05,
        target_names=["Real", "Fake"],
        zero_division=0
    )
)
report.append("")
report.append("=== Best F1 Threshold (Exploratory) ===")
report.append(f"Threshold: {best_f1_threshold:.8f}")
report.append(
    f"Accuracy: {best_f1_row['accuracy']:.6f}"
)
report.append(
    f"Precision: {best_f1_row['precision']:.6f}"
)
report.append(
    f"Recall: {best_f1_row['recall']:.6f}"
)
report.append(
    f"Specificity: {best_f1_row['specificity']:.6f}"
)
report.append(
    f"F1: {best_f1_row['f1']:.6f}"
)
report.append("")
report.append("=== Best Youden J Threshold (Exploratory) ===")
report.append(f"Threshold: {best_youden_threshold:.8f}")
report.append(
    f"Youden J: {best_youden_row['youden_j']:.6f}"
)
report.append("")
report.append(
    "WARNING: Thresholds were selected and evaluated "
    "on the same small dataset. These are exploratory "
    "results, not independent test performance."
)

report_text = "\n".join(report)

(OUTPUT_DIR / "spai_evaluation_report.txt").write_text(
    report_text,
    encoding="utf-8"
)

print("\n" + report_text)

print("\n=== Misclassified images at threshold 0.5 ===")

if misclassified.empty:
    print("No misclassified images.")
else:
    print(
        misclassified[
            ["image", "class", "spai", "predicted_0_5",
             "error_type_0_5"]
        ].to_string(index=False)
    )

print("\n=== Best exploratory thresholds ===")
print(f"Best F1 threshold: {best_f1_threshold:.8f}")
print(f"Best Youden threshold: {best_youden_threshold:.8f}")

print(f"\nResults saved to: {OUTPUT_DIR}")
