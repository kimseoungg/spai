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
from collections import Counter
from io import BytesIO
import csv
import json
import random

import pyarrow.parquet as pq
from PIL import Image

BASE = Path("data/tiny_genimage_source/data")
OUT = Path("data/tiny_genimage_finetune")

TRAIN_FILE = BASE / "train-00000-of-00014.parquet"
VAL_FILE = BASE / "validation-00000-of-00004.parquet"

SEED = 42
rng = random.Random(SEED)

if OUT.exists() and any(OUT.iterdir()):
    raise RuntimeError(
        f"{OUT} already contains files. "
        "Refusing to overwrite existing data."
    )

for p in [TRAIN_FILE, VAL_FILE]:
    if not p.exists():
        raise FileNotFoundError(p)

GEN_NAMES = {
    0: "Real",
    1: "ADM",
    2: "BigGAN",
    3: "GLIDE",
    4: "Midjourney",
    5: "SD14",
    6: "SD15",
    7: "VQDM",
    8: "Wukong",
}

OUT.mkdir(parents=True, exist_ok=True)

csv_rows = []
stats = {
    "train": Counter(),
    "validation": Counter(),
}
generator_stats = {
    "train": Counter(),
    "validation": Counter(),
}

def save_image(image_struct, split, label, index):
    raw = image_struct["bytes"]

    if raw is None:
        raise ValueError(f"Missing image bytes: {split}/{index}")

    with Image.open(BytesIO(raw)) as im:
        im.verify()

    with Image.open(BytesIO(raw)) as im:
        fmt = (im.format or "JPEG").upper()

    ext = {
        "JPEG": ".jpg",
        "PNG": ".png",
        "WEBP": ".webp",
        "BMP": ".bmp",
    }.get(fmt)

    if ext is None:
        raise ValueError(f"Unsupported image format: {fmt}")

    class_name = "real" if label == 0 else "fake"
    filename = f"{class_name}_{index:06d}{ext}"

    relative = Path(split) / class_name / filename
    destination = OUT / relative

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(raw)

    return relative.as_posix()

def extract_all_train():
    print("===== Train 추출 시작 =====")
    pf = pq.ParquetFile(TRAIN_FILE)

    index = 0

    for batch in pf.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            index += 1
            label = int(row["label"])
            generator = int(row["generator"])

            if label not in (0, 1):
                raise ValueError(f"Invalid label: {label}")

            relative = save_image(
                row["image"], "train", label, index
            )

            csv_rows.append({
                "image": relative,
                "split": "train",
                "class": label,
            })

            stats["train"][label] += 1
            generator_stats["train"][generator] += 1

        print(f"Train extracted: {index}/{pf.metadata.num_rows}")

    return index

def select_validation_indices():
    print("\n===== Validation 샘플 선정 =====")

    table = pq.read_table(
        VAL_FILE,
        columns=["label", "generator"]
    )

    labels = table["label"].to_pylist()
    generators = table["generator"].to_pylist()

    real_indices = [
        i for i, label in enumerate(labels) if label == 0
    ]

    fake_by_generator = {}

    for i, (label, generator) in enumerate(
        zip(labels, generators)
    ):
        if label == 1:
            fake_by_generator.setdefault(
                int(generator), []
            ).append(i)

    if len(real_indices) < 250:
        raise ValueError("Not enough Real validation images")

    selected = set(rng.sample(real_indices, 250))

    fake_generators = sorted(fake_by_generator)

    if len(fake_generators) != 7:
        raise ValueError(
            f"Expected 7 fake generators, got {fake_generators}"
        )

    # 250장을 7개 생성 모델에 최대한 균등 배분
    quotas = {g: 35 for g in fake_generators}

    for g in rng.sample(fake_generators, 5):
        quotas[g] += 1

    for generator, quota in quotas.items():
        candidates = fake_by_generator[generator]

        if len(candidates) < quota:
            raise ValueError(
                f"Not enough samples for generator {generator}"
            )

        selected.update(rng.sample(candidates, quota))

    print("선택된 Validation 이미지:", len(selected))
    print("Real:", 250)
    print("Fake:", 250)
    print("Fake 생성 모델별 할당:", {
        GEN_NAMES[g]: quotas[g] for g in fake_generators
    })

    return selected

def extract_validation(selected):
    print("\n===== Validation 추출 시작 =====")
    pf = pq.ParquetFile(VAL_FILE)

    global_index = 0
    extracted = 0

    for batch in pf.iter_batches(batch_size=32):
        for row in batch.to_pylist():
            idx = global_index
            global_index += 1

            if idx not in selected:
                continue

            label = int(row["label"])
            generator = int(row["generator"])

            relative = save_image(
                row["image"], "validation", label, idx + 1
            )

            csv_rows.append({
                "image": relative,
                "split": "val",
                "class": label,
            })

            stats["validation"][label] += 1
            generator_stats["validation"][generator] += 1

            extracted += 1

        if extracted and extracted % 64 == 0:
            print(f"Validation extracted: {extracted}/500")

    if extracted != 500:
        raise RuntimeError(
            f"Expected 500 validation images, got {extracted}"
        )

    return extracted

try:
    train_count = extract_all_train()

    if train_count != 2000:
        raise RuntimeError(
            f"Expected 2000 train images, got {train_count}"
        )

    selected = select_validation_indices()
    val_count = extract_validation(selected)

    csv_path = OUT / "finetune.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image", "split", "class"]
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    info = {
        "dataset": "Tiny-GenImage",
        "source": "TheKernel01/Tiny-GenImage",
        "seed": SEED,
        "train_images": train_count,
        "validation_images": val_count,
        "class_mapping": {"0": "Real", "1": "Fake"},
        "train_class_counts": dict(stats["train"]),
        "validation_class_counts": dict(stats["validation"]),
        "train_generator_counts": {
            GEN_NAMES[k]: v
            for k, v in generator_stats["train"].items()
        },
        "validation_generator_counts": {
            GEN_NAMES[k]: v
            for k, v in generator_stats["validation"].items()
        },
        "test_images": 22,
        "test_location": "evaluation_images",
    }

    (OUT / "dataset_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n===== 추출 완료 =====")
    print("Train:", train_count)
    print("Validation:", val_count)
    print("CSV:", csv_path)
    print("Info:", OUT / "dataset_info.json")

except Exception:
    print("\n추출 중 오류가 발생했습니다.")
    print("부분적으로 생성된 폴더는 자동 삭제하지 않았습니다.")
    raise
