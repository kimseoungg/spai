# SPAI — 스펙트럼 학습 기반 AI 생성 이미지 탐지

**SPAI(Spectral AI-Generated Image Detector)**는 스펙트럼 학습(Spectral Learning)을 활용하여 AI 생성 이미지를 탐지하는 모델입니다.

본 저장소는 CVPR 2025 논문 *Any-Resolution AI-Generated Image Detection by Spectral Learning*의 원본 SPAI 구현을 기반으로 개발한 독립 프로젝트입니다.

원본 구현을 바탕으로 Apple Silicon 환경에서의 실행 지원, 추론 기능 개선, Fine-tuning 및 성능 평가를 수행하고 있습니다.

> 본 저장소는 원본 SPAI 프로젝트의 공식 저장소가 아닙니다. 원본 연구 및 구현의 저작권은 해당 저작권자에게 있으며, 본 프로젝트의 추가 개발 내용은 원본 프로젝트와 구분됩니다.

- **Original repository:** [SPAI GitHub Repository](https://github.com/mever-team/spai)
- **Research paper:** [Any-Resolution AI-Generated Image Detection by Spectral Learning](https://openaccess.thecvf.com/content/CVPR2025/html/Karageorgiou_Any-Resolution_AI-Generated_Image_Detection_by_Spectral_Learning_CVPR_2025_paper.html)

---

## 1. 원본 연구 소개

### 논문 정보

- **논문명:** Any-Resolution AI-Generated Image Detection by Spectral Learning
- **학회:** CVPR 2025
- **저자:** Dimitrios Karageorgiou, Symeon Papadopoulos, Ioannis Kompatsiaris, Efstratios Gavves
- **논문:** [CVPR 2025 공식 논문 페이지](https://openaccess.thecvf.com/content/CVPR2025/html/Karageorgiou_Any-Resolution_AI-Generated_Image_Detection_by_Spectral_Learning_CVPR_2025_paper.html)

### 원본 구현 출처

본 프로젝트는 다음 연구 및 오픈소스 구현을 기반으로 합니다.

- **Original implementation:** [SPAI GitHub Repository](https://github.com/mever-team/spai)
- **Original paper:** [Any-Resolution AI-Generated Image Detection by Spectral Learning](https://openaccess.thecvf.com/content/CVPR2025/html/Karageorgiou_Any-Resolution_AI-Generated_Image_Detection_by_Spectral_Learning_CVPR_2025_paper.html)
- **Original authors:** Dimitrios Karageorgiou, Symeon Papadopoulos, Ioannis Kompatsiaris, Efstratios Gavves

원본 모델 구조와 알고리즘에 대한 설명 및 구현의 출처는 위 자료를 참고하시기 바랍니다.

### 핵심 원리

SPAI는 자기지도 학습(Self-Supervised Learning)을 통해 실제 이미지의 스펙트럼 분포를 학습합니다.

이후 입력 이미지의 스펙트럼 재구성 유사도(Spectral Reconstruction Similarity)를 분석하여 학습된 실제 이미지 분포에서 벗어나는 정도를 측정합니다. 이를 통해 AI 생성 이미지를 실제 이미지 분포에 대한 이상치(Out-of-Distribution)로 탐지합니다.

스펙트럼 문맥 벡터(Spectral Context Vector)와 스펙트럼 문맥 어텐션(Spectral Context Attention)을 활용하여 다양한 해상도의 이미지에서 나타나는 스펙트럼 불일치를 분석할 수 있도록 설계되었습니다.

<p align="center">   <img src="docs/overview.svg" alt="SPAI 연구 개요" /> </p>

## 2. 프로젝트 개발 목표

본 저장소에서는 원본 SPAI 모델을 기반으로 다음 작업을 수행합니다.

- Apple Silicon 환경에서의 모델 추론 지원
- CPU, MPS, CUDA 환경에 대한 추론 장치 선택 기능
- 추론 결과와 정답 레이블을 비교하는 평가 도구 개발
- Fine-tuning을 위한 데이터셋 준비 및 학습 환경 개선
- 모델의 예측 결과와 오분류 사례 분석
- 학습 및 추론 과정의 안정성 개선

### 주요 추가 및 수정 기능

| 기능       | 설명                                 |
| -------- | ---------------------------------- |
| MPS 지원   | Apple Silicon GPU를 활용한 추론          |
| 자동 장치 선택 | `auto`, `cpu`, `mps`, `cuda` 선택 지원 |
| 추론 평가    | ROC-AUC, AP, Accuracy 등 성능 지표 계산   |
| 데이터 분석   | Ground Truth 및 이미지 특성 분석           |
| 오분류 분석   | 잘못 예측한 이미지 확인                      |
| 학습 환경 개선 | Optimizer 및 학습 설정 검증 도구            |

### 독립 개발 및 추가 구현

본 프로젝트에서는 원본 SPAI 구현을 기반으로 다음과 같은 개발 및 실험을 진행하고 있습니다.

- Apple Silicon 환경에서 PyTorch MPS 기반 추론 지원
- CPU, MPS 및 CUDA 장치 선택을 위한 추론 실행 옵션 개선
- 이미지 탐지 결과에 대한 독립 평가 스크립트 구현
- ROC-AUC, Average Precision, Precision, Recall, F1-score 등 평가 지표 분석
- 오분류 이미지 및 이미지 속성 분석 도구 구현
- Fine-tuning 데이터셋 준비 및 학습 환경 검증 도구 구현

위 항목은 원본 연구의 공식 구현과 구분되는 본 프로젝트의 추가 개발 및 실험 내용입니다.

## 3. 개발 환경

### 기본 환경

| 항목      | 환경                                    |
| ------- | ------------------------------------- |
| 운영체제    | macOS                                 |
| 아키텍처    | Apple Silicon                         |
| Python  | 3.11                                  |
| PyTorch | MPS 지원 버전                             |
| GPU 가속  | Apple Metal Performance Shaders (MPS) |

원본 SPAI의 학습 환경은 NVIDIA GPU를 기준으로 구성되어 있습니다. 따라서 본 저장소에서 제공하는 Apple Silicon 지원은 우선 추론 및 평가를 중심으로 합니다. 원본 학습 절차와 Fine-tuning은 사용하는 장치 및 설정에 따라 별도의 검증이 필요합니다.

### 가상환경 구성

```bash
python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch는 사용하는 하드웨어와 운영체제에 적합한 버전을 설치해야 합니다. 특히 Apple Silicon 환경에서는 MPS 지원 여부를 확인해야 합니다.

### MPS 동작 확인

```bash
python check_mps.py
```

해당 스크립트는 PyTorch에서 MPS를 사용할 수 있는지 확인하고 기본적인 연산 실행을 검증합니다.

## 4. 모델 가중치

원본 SPAI에서 제공하는 사전 학습 모델 가중치는 다음 링크에서 받을 수 있습니다.

- [SPAI Pretrained Checkpoint 다운로드](https://drive.google.com/file/d/1vvXmZqs6TVJdj8iF1oJ4L_fcgdQrp_YI/view?usp=sharing)

다운로드한 체크포인트를 프로젝트 루트 디렉터리의 `weights` 폴더에 배치합니다.

```text
spai/
├── weights/
│   └── spai.pth
├── configs/
├── spai/
└── ...
```

모델 가중치는 원본 제공자의 배포 조건과 라이선스를 확인한 후 사용 및 재배포해야 합니다. 소스 코드에 적용되는 라이선스가 모델 가중치와 모든 학습 데이터에 자동으로 동일하게 적용되는 것은 아닙니다.

## 5. 이미지 추론

입력 이미지가 포함된 디렉터리를 지정하면 모델이 각 이미지에 대한 예측 점수를 계산합니다.

### 기본 추론

```bash
python -m spai infer \
  --input <input_dir> \
  --output <output_dir>
```

- `input_dir`: 추론할 이미지가 포함된 디렉터리
- `output_dir`: 예측 결과 CSV 파일이 저장될 디렉터리

`--input` 옵션에는 이미지 경로가 포함된 CSV 파일도 지정할 수 있습니다.

### Apple Silicon 환경에서 추론

체크포인트를 `weights/spai.pth`에 배치한 뒤 다음 명령어를 실행합니다.

```bash
python -m spai infer \
  --cfg configs/spai_resize224.yaml \
  --input ./my_images \
  --model ./weights/spai.pth \
  --output ./results/mps_inference \
  --tag spai \
  --batch-size 1 \
  --device auto
```

장치를 명시적으로 지정하려면 다음 옵션을 사용할 수 있습니다.

```bash
--device mps
```

지원 장치 옵션:

| 옵션     | 설명                   |
| ------ | -------------------- |
| `auto` | 사용 가능한 장치를 자동으로 선택   |
| `cpu`  | CPU 사용               |
| `mps`  | Apple Silicon GPU 사용 |
| `cuda` | NVIDIA CUDA GPU 사용   |

`auto`는 실행 환경에 따라 적절한 장치를 선택하기 위한 옵션입니다.

## 6. 모델 성능 평가

추론 결과와 Ground Truth 데이터를 비교하여 모델의 탐지 성능을 평가할 수 있습니다.

### 평가 명령어

```bash
python evaluate_spai.py \
  --pred results/mps_inference/my_images.csv \
  --gt ground_truth.csv \
  --score-column spai
```

- `--pred`: 모델의 추론 결과 CSV 파일
- `--gt`: 정답 레이블이 포함된 Ground Truth CSV 파일
- `--score-column`: 평가에 사용할 예측 점수 컬럼

### 평가 지표

평가 스크립트는 다음 지표를 계산합니다.

| 지표                     | 설명                                   |
| ---------------------- | ------------------------------------ |
| ROC-AUC                | 실제 이미지와 AI 생성 이미지의 분류 순위 성능          |
| Average Precision (AP) | Precision-Recall 곡선 기반 성능            |
| Accuracy               | 전체 샘플 중 올바르게 분류한 비율                  |
| Precision              | AI 생성 이미지로 예측한 샘플 중 실제 AI 생성 이미지의 비율 |
| Recall                 | 실제 AI 생성 이미지 중 올바르게 탐지한 비율           |
| F1-score               | Precision과 Recall의 조화평균              |
| Confusion Matrix       | 실제 레이블과 예측 레이블의 분류 결과                |

현재 평가 데이터의 레이블 체계는 다음과 같습니다.

- `0`: Real
- `1`: Fake

### 예비 평가 결과

현재 소규모 평가 데이터셋을 활용하여 이미지 전처리 설정에 따른 모델 성능을 비교했습니다.

평가 데이터는 실제 이미지 11장과 AI 생성 이미지 11장으로 구성된 총 22장입니다.

| 설정                  | ROC-AUC |     AP | Accuracy |
| ------------------- | ------: | -----: | -------: |
| Original Resolution |  0.6942 | 0.7534 |   0.6364 |
| Resize 224          |  0.9504 | 0.9531 |   0.5909 |

<sub>Accuracy 및 기타 임계값 기반 지표에는 0.5의 분류 임계값을 사용했습니다.</sub>

**결과 해석 및 한계**

Resize 224 설정에서 ROC-AUC와 AP가 높게 나타났지만, Accuracy는 오히려 낮게 나타났습니다. 이는 임계값에 따른 분류 결과와 샘플 순위를 평가하는 지표가 서로 다른 정보를 제공하기 때문입니다.

또한 현재 평가 데이터는 22장으로 매우 작으며, 두 설정의 전처리 방식도 다릅니다. 따라서 위 결과만으로 모델의 일반화 성능이 향상되었다고 결론 내릴 수 없습니다.

독립적인 테스트 데이터셋을 활용한 추가 검증이 필요합니다.

## 7. 개발 및 분석 도구

본 저장소에는 모델의 실행, 평가 및 데이터 분석을 위한 보조 스크립트가 포함되어 있습니다.

| 파일                            | 기능                                                 |
| ----------------------------- | -------------------------------------------------- |
| `check_mps.py`                | Apple Silicon MPS 사용 가능 여부 및 연산 확인                 |
| `evaluate_spai.py`            | 예측 결과와 Ground Truth 비교 및 성능 평가                     |
| `analyze_ground_truth.py`     | Ground Truth 데이터 분석                                |
| `analyze_image_properties.py` | 이미지 속성 분석                                          |
| `inspect_misclassified.py`    | 오분류 이미지 분석                                         |
| `scripts/plot_evaluation.py`  | 평가 결과 시각화                                          |
| `scripts/verify_optimizer.py` | Optimizer 파라미터 및 Layer-wise Learning Rate Decay 검증 |
| `prepare_finetune_dataset.py` | Fine-tuning용 데이터셋 준비                               |

## 8. 모델 구조

<p align="center">
&#x20; <img src="docs/architecture.svg" alt="SPAI 모델 구조" />
</p>

SPAI는 Masked Spectral Learning을 기반으로 실제 이미지의 스펙트럼 분포를 학습합니다.

학습된 분포를 기준으로 입력 이미지의 스펙트럼 재구성 유사도를 분석하며, 실제 이미지 분포와의 차이를 통해 AI 생성 이미지 여부를 판단합니다.

주요 구성 요소는 다음과 같습니다.

- **Masked Spectral Learning:** 실제 이미지의 스펙트럼 분포를 자기지도 방식으로 학습
- **Spectral Reconstruction Similarity:** 입력 이미지의 스펙트럼 재구성 유사도 측정
- **Spectral Context Vector:** 스펙트럼 재구성 유사도를 계산하기 위한 문맥 정보 표현
- **Spectral Context Attention:** 다양한 해상도의 이미지에서 스펙트럼 문맥을 처리

자세한 모델 설계와 연구 내용은 원본 논문을 참고하시기 바랍니다.

## 9. Fine-tuning 및 학습

원본 SPAI의 학습 절차는 NVIDIA GPU 기반 환경을 기준으로 제공됩니다.

### 사전 학습 모델 준비

원본 구현에서 사용하는 MFM의 ViT-B/16 사전 학습 모델을 다운로드합니다.

- [MFM 공식 저장소](https://github.com/Jiahao000/MFM)

다운로드한 파일은 다음 위치에 배치합니다.

```text
weights/
└── mfm_pretrain_vit_base.pth
```

### 데이터셋 준비

원본 학습 절차에서 사용하는 Latent Diffusion 데이터는 다음 저장소를 참고할 수 있습니다.

- [DMimageDetection](https://github.com/grip-unina/DMimageDetection)

COCO 및 LSUN 데이터도 해당 프로젝트의 안내에 따라 준비해야 합니다.

예상 디렉터리 구조:

```text
datasets/
├── latent_diffusion_trainingset/
│   ├── train/
│   └── val/
├── COCO/
└── LSUN/
```

### 데이터 CSV 생성

저장소 루트 디렉터리에서 실행합니다.

```bash
PYTHONPATH=. python spai/tools/create_dmid_ldm_train_val_csv.py \
  --train_dir "./datasets/latent_diffusion_trainingset/train" \
  --val_dir "./datasets/latent_diffusion_trainingset/val" \
  --coco_dir "./datasets/COCO" \
  --lsun_dir "./datasets/LSUN" \
  -o "./datasets/ldm_train_val.csv"
```

`--coco_dir`, `--lsun_dir`, `--output_csv`는 필수 옵션입니다. 실제 데이터 디렉터리 구조는 CSV 생성 스크립트의 요구사항에 맞춰야 합니다.

### 학습 환경 및 설정

현재 프로젝트에서는 학습 장치로 CPU를 사용합니다. Apple Silicon의 MPS는 추론 및 평가에 활용할 수 있지만, 현재 학습 코드의 MPS 학습을 의미하지는 않습니다.

Smoke Test 설정 파일:

```text
configs/spai_cpu_smoke.yaml
```

해당 설정은 다음과 같은 최소 실행 검증 환경을 사용합니다.

- Epoch: 1
- Image size: 224
- Batch size: 실행 인자에서 지정
- Data workers: 0
- Pin memory: false
- Feature extraction batch: 8
- Augmented views: 1
- AMP: O0

Smoke Test는 학습 파이프라인의 정상 작동을 확인하기 위한 것으로, 모델 성능 개선이나 일반화 성능을 입증하지 않습니다.

### 학습 실행

학습 실행 전 데이터셋 CSV와 체크포인트 경로를 확인해야 합니다.

현재 학습 CLI는 다음과 같이 실행할 수 있습니다.

```bash
PYTHONPATH=. python -m spai train \
  --cfg "./configs/spai_cpu_smoke.yaml" \
  --batch-size 1 \
  --data-path "./data/Tiny-GenImage/smoke.csv" \
  --output "./results/finetune" \
  --tag "cpu_smoke"
```

위 명령은 Smoke Test용 예시입니다. 실제 Fine-tuning에는 충분한 학습 데이터와 검증 데이터, 적절한 학습 설정이 필요합니다. 기존 SPAI 체크포인트를 초기화에 활용하는 경우 `--full-model-init` 옵션을 사용할 수 있습니다. 학습 상태 전체를 복원하는 경우에는 `--resume`을 사용합니다.

### 학습 모델 평가

독립적인 테스트 데이터셋을 사용하여 학습된 모델을 평가합니다.

```bash
PYTHONPATH=. python -m spai test \
  --cfg "./configs/spai.yaml" \
  --batch-size 1 \
  --test-csv "./datasets/test.csv" \
  --test-csv-root-dir "./datasets" \
  --model "./path/to/checkpoint.pth" \
  --output "./results/evaluation" \
  --tag "independent_test"
```

- `test.csv`: 테스트 이미지 경로와 레이블이 포함된 CSV 파일
- `test-csv-root-dir`: CSV에 기록된 상대 경로의 기준 디렉터리
- `checkpoint.pth`: 평가할 학습 체크포인트

테스트 데이터는 학습 및 검증 데이터와 분리해야 하며, 테스트 결과를 이용해 체크포인트를 선택하지 않는 것을 권장합니다.

### 향후 개발 방향

본 프로젝트에서는 기존 SPAI 체크포인트를 기반으로 Fine-tuning을 수행하고, 독립적인 테스트 데이터셋에서 탐지 성능과 일반화 성능을 검증하는 것을 목표로 합니다.

주요 진행 방향은 다음과 같습니다.

1. Fine-tuning 데이터셋 구성 및 검증
2. 기존 SPAI 체크포인트를 활용한 Fine-tuning
3. 학습 및 검증 데이터 기반 체크포인트 선정
4. 독립 테스트 데이터셋을 활용한 성능 평가
5. 전처리 방식 및 학습 설정에 따른 성능 비교
6. 오분류 사례와 데이터 분포 분석

위 항목은 개발 방향이며, 실제 구현 및 실험 완료 여부는 각 개발 단계에 따라 갱신합니다.

## 10. 저장소 구조

```text
spai/
├── configs/
│   ├── spai.yaml
│   ├── spai_resize224.yaml
│   └── ...
├── docs/
├── scripts/
│   ├── plot_evaluation.py
│   └── verify_optimizer.py
├── spai/
│   ├── data/
│   ├── models/
│   └── ...
├── analyze_ground_truth.py
├── analyze_image_properties.py
├── check_mps.py
├── evaluate_spai.py
├── inspect_misclassified.py
├── prepare_finetune_dataset.py
├── LICENSE
└── README.md
```

## 11. 원본 프로젝트 및 라이선스

본 프로젝트는 원본 SPAI 프로젝트의 소스 코드를 기반으로 개발되었습니다. 원본 코드, 독립적으로 추가한 코드, 제3자 구성 요소 및 데이터의 저작권과 라이선스는 각각 구분하여 적용됩니다.

### 원본 SPAI 코드

원본 SPAI 프로젝트는 원본 README에서 소스 코드 및 모델 가중치에 대한 Apache License 2.0을 안내하고 있습니다.

- **Original repository:** [SPAI GitHub Repository](https://github.com/mever-team/spai)
- **License:** Apache License 2.0
- **License text:** [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

원본 코드의 저작권 표시, SPDX 식별자 및 라이선스 고지는 원본 파일에 기재된 내용을 따릅니다.

원본 코드를 수정하거나 재배포하는 경우 Apache License 2.0의 조건을 준수해야 합니다. 특히 기존 저작권 및 라이선스 고지를 보존하고, 수정한 파일에는 변경 사실을 명확하게 표시해야 합니다. 배포 대상에 적용되는 NOTICE 파일이 존재하는 경우 해당 고지도 보존해야 합니다.

### 추가 개발 코드

본 프로젝트에서 추가한 독립 개발 코드 중 Apache License 2.0을 적용한 파일에는 다음과 같은 SPDX 식별자가 포함되어 있습니다.

```text
SPDX-License-Identifier: Apache-2.0
```

해당 파일은 Apache License 2.0의 조건에 따라 사용, 수정 및 재배포할 수 있습니다.

### 제3자 코드 및 라이브러리

본 저장소의 일부 코드에는 외부 프로젝트의 구현 및 저작권 표시가 포함되어 있습니다.

예를 들어 다음과 같은 구성 요소가 있습니다.

- **OpenMMLab:** 관련 소스 파일에 기재된 저작권 및 라이선스 표시
- **xinntao:** 관련 소스 파일에 기재된 원본 저작권 및 Apache 2.0 라이선스 표시
- **MFM:** 원본 프로젝트의 구현 및 라이선스 조건
- **기타 제3자 구성 요소:** 각 파일 및 원본 배포 자료에 기재된 라이선스 조건

제3자 코드의 기존 저작권 표시와 라이선스 고지는 임의로 제거하거나 변경하지 않습니다.

### 데이터셋 및 모델 가중치

외부 데이터셋과 사전 학습 모델 가중치는 각각의 제공자가 명시한 라이선스 및 이용 조건을 따릅니다.

본 저장소의 소스 코드에 적용되는 Apache License 2.0이 모든 데이터셋, 체크포인트 및 외부 모델 가중치에 자동으로 적용되는 것은 아닙니다.

### 라이선스 전문

본 저장소의 루트 디렉터리에 있는 `LICENSE` 파일에서 Apache License 2.0 전문을 확인할 수 있습니다.

구성 요소를 재배포하거나 상업적으로 이용하기 전에는 해당 구성 요소의 원본 라이선스와 이용 조건을 별도로 확인하시기 바랍니다.

## 12. 논문 인용

본 연구를 학술 목적으로 활용하는 경우 다음 논문을 인용하시기 바랍니다.

```bibtex
@InProceedings{Karageorgiou_2025_CVPR,
  author    = {Karageorgiou, Dimitrios and Papadopoulos, Symeon and Kompatsiaris, Ioannis and Gavves, Efstratios},
  title     = {Any-Resolution AI-Generated Image Detection by Spectral Learning},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month     = {June},
  year      = {2025},
  pages     = {18706--18717},
  doi       = {10.1109/CVPR52734.2025.01743}
}
```

---

**프로젝트 목적:** 기존 SPAI 모델을 기반으로 실행 환경과 학습·평가 절차를 개선하고, 독립적인 실험을 통해 AI 생성 이미지 탐지 성능과 일반화 가능성을 검증합니다.
