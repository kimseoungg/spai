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
    average_precision_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

# 입력 및 출력 경로
CSV_PATH = Path(
    "results/eval_real_fake_resize224/ground_truth.csv"
)

OUTPUT_DIR = Path(
    "results/eval_real_fake_resize224/plots"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 데이터 로드
df = pd.read_csv(CSV_PATH)

required_columns = {"image", "class", "spai"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"CSV columns must contain: {required_columns}"
    )

df["class"] = df["class"].astype(int)
df["spai"] = df["spai"].astype(float)

# class 0 = Real, class 1 = Fake
y_true = df["class"].to_numpy()
y_score = df["spai"].to_numpy()

if not np.isfinite(y_score).all():
    raise ValueError("Non-finite score detected")

if not np.isin(y_true, [0, 1]).all():
    raise ValueError("Labels must be 0 or 1")

# Ranking metrics
roc_auc = roc_auc_score(y_true, y_score)
ap = average_precision_score(y_true, y_score)

print("ROC-AUC:", roc_auc)
print("Average Precision:", ap)

# --------------------------------------------------
# 1. ROC Curve
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))

RocCurveDisplay.from_predictions(
    y_true,
    y_score,
    ax=ax,
    name=f"SPAI (AUC={roc_auc:.4f})",
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier",
)

ax.set_title("SPAI ROC Curve")
ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "roc_curve.png", dpi=200)
plt.close(fig)

# --------------------------------------------------
# 2. Precision-Recall Curve
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))

PrecisionRecallDisplay.from_predictions(
    y_true,
    y_score,
    ax=ax,
    name=f"SPAI (AP={ap:.4f})",
)

# Fake 비율 = PR curve의 baseline
fake_ratio = np.mean(y_true == 1)

ax.axhline(
    fake_ratio,
    linestyle="--",
    label=f"Fake prevalence={fake_ratio:.2f}",
)

ax.set_title("SPAI Precision-Recall Curve")
ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "precision_recall_curve.png",
    dpi=200,
)
plt.close(fig)

# --------------------------------------------------
# 3. Score Distribution
# --------------------------------------------------
# 점수가 0 또는 매우 작은 값일 수 있으므로
# log10(score + epsilon)으로 시각화한다.
epsilon = 1e-40

real_scores = df.loc[df["class"] == 0, "spai"].to_numpy()
fake_scores = df.loc[df["class"] == 1, "spai"].to_numpy()

real_log = np.log10(real_scores + epsilon)
fake_log = np.log10(fake_scores + epsilon)

fig, ax = plt.subplots(figsize=(8, 6))

ax.hist(
    real_log,
    bins=12,
    alpha=0.7,
    label="Real",
)

ax.hist(
    fake_log,
    bins=12,
    alpha=0.7,
    label="Fake",
)

ax.set_xlabel("log10(SPAI score + 1e-40)")
ax.set_ylabel("Number of images")
ax.set_title("SPAI Score Distribution")
ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "score_distribution.png",
    dpi=200,
)
plt.close(fig)

# --------------------------------------------------
# 4. Ranked Score Plot
# --------------------------------------------------
ranked = df.sort_values(
    "spai",
    ascending=False,
).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(ranked))

real_mask = ranked["class"].to_numpy() == 0
fake_mask = ranked["class"].to_numpy() == 1

# Log scale에서는 0을 직접 표현할 수 없으므로
# 0 점수는 1e-40 위치에 표시한다.
plot_scores = np.maximum(
    ranked["spai"].to_numpy(),
    1e-40,
)

ax.scatter(
    x[real_mask],
    plot_scores[real_mask],
    label="Real",
    marker="o",
)

ax.scatter(
    x[fake_mask],
    plot_scores[fake_mask],
    label="Fake",
    marker="x",
)

ax.axhline(
    0.5,
    linestyle="--",
    label="Threshold=0.5",
)

ax.set_yscale("log")
ax.set_ylim(1e-40, 1.2)

ax.set_xlabel("Rank (highest score first)")
ax.set_ylabel("SPAI score")
ax.set_title("SPAI Ranked Score Plot")
ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "ranked_score_plot.png",
    dpi=200,
)
plt.close(fig)


# --------------------------------------------------
# 결과
# --------------------------------------------------
print("\nPlots saved to:", OUTPUT_DIR.resolve())

for path in sorted(OUTPUT_DIR.glob("*.png")):
    print(path.name)
