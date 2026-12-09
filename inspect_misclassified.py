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
from PIL import Image, ImageOps, ImageDraw
import pandas as pd

BASE = Path("evaluation_images")
CSV = Path("results/eval_real_fake/ground_truth.csv")
OUT = Path("results/spai_analysis")

OUT.mkdir(parents=True, exist_ok=True)

targets = [
    "real_10.jpg",
    "fake_01.jpg",
    "fake_03.jpg",
    "fake_06.jpg",
    "fake_10.jpg",
]

df = pd.read_csv(CSV).set_index("image")

cell_w = 420
image_h = 340
label_h = 90
gap = 20

cols = 2
rows = (len(targets) + cols - 1) // cols

sheet = Image.new(
    "RGB",
    (
        cols * cell_w + (cols + 1) * gap,
        rows * (image_h + label_h) + (rows + 1) * gap
    ),
    "white"
)

draw = ImageDraw.Draw(sheet)

for idx, name in enumerate(targets):
    path = BASE / name

    if not path.exists():
        print(f"Missing: {path}")
        continue

    row = idx // cols
    col = idx % cols

    x = gap + col * (cell_w + gap)
    y = gap + row * (image_h + label_h + gap)

    with Image.open(path) as original:
        original.load()

        width, height = original.size
        image = ImageOps.exif_transpose(original).convert("RGB")

        image.thumbnail((cell_w, image_h))

        canvas = Image.new(
            "RGB",
            (cell_w, image_h),
            "#eeeeee"
        )

        px = (cell_w - image.width) // 2
        py = (image_h - image.height) // 2

        canvas.paste(image, (px, py))
        sheet.paste(canvas, (x, y))

        score = float(df.loc[name, "spai"])
        label = int(df.loc[name, "class"])

        if label == 0:
            ground_truth = "REAL"
        else:
            ground_truth = "FAKE"

        prediction = (
            "FAKE" if score >= 0.02536186
            else "REAL"
        )

        draw.text(
            (x, y + image_h + 8),
            f"{name} | GT: {ground_truth}",
            fill="black"
        )

        draw.text(
            (x, y + image_h + 32),
            f"SPAI: {score:.8f} | Pred: {prediction}",
            fill="black"
        )

        draw.text(
            (x, y + image_h + 56),
            f"Original size: {width} x {height}",
            fill="black"
        )

        print(
            f"{name}: {width}x{height}, "
            f"mode={original.mode}, "
            f"SPAI={score:.8f}, GT={ground_truth}"
        )

output = OUT / "misclassified_contact_sheet.jpg"
sheet.save(output, quality=95)

print(f"\nContact sheet saved: {output}")
