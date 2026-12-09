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
from PIL import Image
import pandas as pd

CSV_PATH = Path("results/eval_real_fake/ground_truth.csv")
IMAGE_DIR = Path("evaluation_images")
OUTPUT = Path("results/spai_analysis/image_properties.csv")

df = pd.read_csv(CSV_PATH)

rows = []

for _, row in df.iterrows():
    path = IMAGE_DIR / row["image"]

    if not path.exists():
        print(f"Missing image: {path}")
        continue

    with Image.open(path) as img:
        width, height = img.size

        rows.append({
            "image": row["image"],
            "class": int(row["class"]),
            "spai": float(row["spai"]),
            "width": width,
            "height": height,
            "pixels": width * height,
            "aspect_ratio": width / height,
            "format": img.format,
            "mode": img.mode,
            "file_size_kb": path.stat().st_size / 1024,
        })

result = pd.DataFrame(rows)

result["label"] = result["class"].map({
    0: "Real",
    1: "Fake"
})

result = result.sort_values(
    ["class", "spai"],
    ascending=[True, False]
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT, index=False)

print("\n=== Image Properties ===")
print(
    result[
        [
            "image", "label", "width", "height",
            "pixels", "aspect_ratio", "format",
            "file_size_kb", "spai"
        ]
    ].to_string(index=False)
)

print("\n=== Summary by Class ===")

summary = result.groupby("label").agg({
    "width": ["min", "max", "median"],
    "height": ["min", "max", "median"],
    "pixels": ["min", "max", "median"],
    "file_size_kb": ["min", "max", "median"],
    "spai": ["min", "max", "median", "mean"],
})

print(summary)

print(f"\nSaved: {OUTPUT}")
