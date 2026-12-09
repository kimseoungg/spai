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

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate SPAI predictions against ground-truth labels."
    )
    parser.add_argument(
        "--pred",
        default="results/eval_real_fake/ground_truth.csv",
        help="Prediction CSV path",
    )
    parser.add_argument(
        "--gt",
        default="ground_truth.csv",
        help="Ground-truth CSV path",
    )
    parser.add_argument(
        "--score-column",
        default=None,
        help="Prediction score column (auto-detected if omitted)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold (default: 0.5)",
    )
    args = parser.parse_args()

    pred_path = Path(args.pred)
    gt_path = Path(args.gt)

    if not pred_path.is_file():
        raise FileNotFoundError(f"Prediction CSV not found: {pred_path}")
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground-truth CSV not found: {gt_path}")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    pred = pd.read_csv(pred_path)
    gt = pd.read_csv(gt_path)

    required_pred = {"image", "split"}
    required_gt = {"image", "split", "class"}

    if not required_pred.issubset(pred.columns):
        raise ValueError(f"Prediction CSV must contain: {required_pred}")
    if not required_gt.issubset(gt.columns):
        raise ValueError(f"Ground-truth CSV must contain: {required_gt}")

    if args.score_column:
        score_column = args.score_column
        if score_column not in pred.columns:
            raise ValueError(
                f"Score column '{score_column}' not found. "
                f"Available columns: {list(pred.columns)}"
            )
    else:
        candidates = [
            col for col in pred.columns
            if col not in {"image", "split", "class"}
            and pd.api.types.is_numeric_dtype(pred[col])
        ]
        if len(candidates) != 1:
            raise ValueError(
                "Could not uniquely identify prediction score column. "
                f"Candidates: {candidates}. "
                "Specify --score-column."
            )
        score_column = candidates[0]

    keys = ["image", "split"]

    if pred[keys].isnull().any().any():
        raise ValueError("Prediction CSV contains null image/split keys.")
    if gt[keys + ["class"]].isnull().any().any():
        raise ValueError("Ground-truth CSV contains null values.")

    if pred.duplicated(keys).any():
        raise ValueError("Prediction CSV contains duplicate image/split keys.")
    if gt.duplicated(keys).any():
        raise ValueError("Ground-truth CSV contains duplicate image/split keys.")

    pred = pred[keys + [score_column]].copy()
    gt = gt[keys + ["class"]].copy()

    pred[score_column] = pd.to_numeric(
        pred[score_column], errors="raise"
    )
    gt["class"] = pd.to_numeric(gt["class"], errors="raise")

    if not np.isfinite(pred[score_column]).all():
        raise ValueError("Prediction scores contain NaN or infinite values.")

    if not set(gt["class"].unique()).issubset({0, 1}):
        raise ValueError("Ground-truth labels must be 0 (real) or 1 (fake).")

    df = gt.merge(
        pred,
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    matched = df["_merge"] == "both"
    matched_count = int(matched.sum())
    unmatched_count = int((~matched).sum())

    print("\n===== DATASET SUMMARY =====")
    print(f"Prediction file : {pred_path}")
    print(f"Ground truth    : {gt_path}")
    print(f"Score column    : {score_column}")
    print(f"Ground-truth rows: {len(gt)}")
    print(f"Prediction rows : {len(pred)}")
    print(f"Matched rows    : {matched_count}")
    print(f"Unmatched rows  : {unmatched_count}")

    if unmatched_count:
        print("\nUnmatched ground-truth images:")
        print(df.loc[~matched, keys].to_string(index=False))

    df = df.loc[matched].copy()

    if df.empty:
        raise ValueError("No matching predictions and ground-truth rows.")

    y_true = df["class"].astype(int).to_numpy()
    y_score = df[score_column].to_numpy()
    y_pred = (y_score >= args.threshold).astype(int)

    if len(np.unique(y_true)) != 2:
        raise ValueError("ROC-AUC and AP require both real and fake labels.")

    print("\n===== SCORE STATISTICS =====")
    print(
        df.groupby("class")[score_column]
        .agg(["count", "min", "max", "mean", "median", "std"])
        .rename(index={0: "Real (0)", 1: "Fake (1)"})
    )

    print("\n===== EVALUATION METRICS =====")
    print(f"ROC-AUC   : {roc_auc_score(y_true, y_score):.6f}")
    print(f"AP        : {average_precision_score(y_true, y_score):.6f}")
    print(f"Threshold : {args.threshold:.4f}")
    print(f"Accuracy  : {accuracy_score(y_true, y_pred):.6f}")
    print(f"Precision : {precision_score(y_true, y_pred, zero_division=0):.6f}")
    print(f"Recall    : {recall_score(y_true, y_pred, zero_division=0):.6f}")
    print(f"F1        : {f1_score(y_true, y_pred, zero_division=0):.6f}")

    print("\n===== CONFUSION MATRIX =====")
    print("Rows: Actual [Real, Fake]")
    print("Cols: Predicted [Real, Fake]")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))


if __name__ == "__main__":
    main()
