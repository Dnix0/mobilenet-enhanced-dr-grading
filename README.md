[README.md](https://github.com/user-attachments/files/31414001/README.md)
# MobileNetEnhanced 기반 5단계 당뇨병성 망막병증 분류

PyTorch 기반의 경량 MobileNetEnhanced 모델을 이용하여 안저 이미지를 5단계 당뇨병성 망막병증 등급으로 분류하는 프로젝트입니다. 순서형 손실 함수와 병변 보존형 CropWeak 증강을 적용하여 등급 간 순서 관계와 미세 병변 정보를 함께 반영했습니다.

> **수상 실적**  
> 본 프로젝트는 학과 성과전시회에서 **우수상**을 수상했습니다.

## 1. 프로젝트 개요

안저 이미지를 다음 5개 등급으로 분류합니다.

| ID | 클래스 |
|---:|---|
| 0 | Healthy |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative |

## 2. 최종 성능

| 평가 지표 | 점수 |
|---|---:|
| Accuracy | 0.7583 |
| Macro F1 | 0.7335 |
| QWK | 0.8376 |

## 3. 클래스별 성능

| 클래스 | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Healthy | 0.7738 | 0.9750 | 0.8628 | 200 |
| Mild | 0.8161 | 0.5108 | 0.6283 | 139 |
| Moderate | 0.7072 | 0.8533 | 0.7734 | 184 |
| Severe | 0.8608 | 0.5763 | 0.6904 | 118 |
| Proliferative | 0.7094 | 0.7155 | 0.7124 | 116 |

## 4. 최종 모델 설정

- 모델: MobileNetEnhanced
- 클래스 수: 5
- 입력 크기: 384 × 384
- Batch size: 32
- DataLoader workers: 2
- Dropout: 0.5
- 최대 학습 epoch: 60
- Early stopping patience: 6
- 최적 checkpoint 기준: Validation Macro F1
- Class weight: 사용
- Weighted sampler: 미사용
- Label smoothing: 미사용
- CLAHE: 미사용
- Ben Graham 전처리: 미사용

## 5. 손실 함수

Cross-entropy loss와 등급 간 거리 기반 패널티를 결합한 **Ordinal Loss**를 사용했습니다.

- Ordinal lambda: 0.35
- Ordinal power: 2.0

실제 등급과 예측 등급의 거리가 멀수록 더 큰 패널티를 부여하여 DR 단계의 순서 관계를 학습하도록 구성했습니다.

## 6. 데이터 증강

최종 모델은 병변 손실을 줄이기 위한 **CropWeak augmentation**을 사용합니다.

- RandomResizedCrop
  - Scale: `(0.90, 1.0)`
  - Ratio: `(0.97, 1.03)`
- RandomHorizontalFlip: `p=0.5`
- RandomRotation: `10°`
- RandomAffine
  - Translation: `(0.03, 0.03)`
  - Scale: `(0.95, 1.05)`
- ColorJitter
  - Brightness: `0.20`
  - Contrast: `0.20`
  - Saturation: `0.15`
  - Hue: `0.03`
- ToTensor

검증 및 테스트 이미지는 무작위 증강 없이 `384 × 384`로 크기를 조정하고 tensor로 변환합니다.

## 7. 저장소 구조

```text
mobilenet-enhanced-dr-grading/
├── api/
│   ├── __init__.py
│   └── app.py
├── checkpoints/
│   └── README.md
├── configs/
│   └── final_config.json
├── docs/
├── results/
│   ├── confusion_matrix_final.png
│   ├── history.json
│   ├── test_metrics.json
│   └── training_curves_4panel.png
├── scripts/
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   └── train.py
├── tests/
├── .gitignore
├── README.md
└── requirements.txt
```

## 8. 데이터셋 구조

원본 안저 이미지 데이터셋은 개인정보, 라이선스 및 용량 문제로 저장소에 포함하지 않습니다.

```text
dataset/
├── train/
│   ├── 0_healthy/
│   ├── 1_mild/
│   ├── 2_moderate/
│   ├── 3_sever/
│   └── 4_proliferate/
├── val/
└── test/
```

## 9. 설치

```bash
git clone https://github.com/Dnix0/mobilenet-enhanced-dr-grading.git
cd mobilenet-enhanced-dr-grading
pip install -r requirements.txt
```

## 10. 모델 체크포인트

최종 checkpoint는 다음 경로에 배치합니다.

```text
checkpoints/best_model.pt
```

대용량 checkpoint는 Git 추적에서 제외되며, 필요하면 GitHub Release, Git LFS 또는 별도 다운로드 링크로 배포할 수 있습니다.

## 11. API 실행

저장소 루트에서 다음 명령을 실행합니다.

```bash
uvicorn api.app:app --host 127.0.0.1 --port 8000
```

API 문서:

```text
http://127.0.0.1:8000/docs
```

## 12. 결과

### 학습 곡선

![Training curves](results/training_curves_4panel.png)

### Confusion Matrix

![Confusion matrix](results/confusion_matrix_final.png)

## 13. 한계

- Mild 클래스의 recall은 다른 클래스보다 낮습니다.
- 독립적인 외부 데이터셋을 이용한 외부 검증이 필요합니다.
- 촬영 장비와 획득 환경에 따라 성능이 달라질 수 있습니다.
- 본 모델의 결과는 의료진의 임상적 판단을 대체할 수 없습니다.

## 14. 면책 조항

본 프로젝트는 연구 및 교육 목적으로 개발되었으며, 의료 진단 시스템이 아닙니다.

---

# MobileNetEnhanced for 5-Class Diabetic Retinopathy Grading

A PyTorch implementation of a lightweight MobileNetEnhanced model for five-class diabetic retinopathy grading. The project combines ordinal loss with lesion-preserving CropWeak augmentation to account for the ordered disease stages while retaining subtle retinal lesions.

> **Award**  
> This project received an **Excellence Award** at a departmental achievement exhibition.

## 1. Project Overview

The model classifies fundus images into five diabetic retinopathy grades.

| ID | Class |
|---:|---|
| 0 | Healthy |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative |

## 2. Final Performance

| Metric | Score |
|---|---:|
| Accuracy | 0.7583 |
| Macro F1 | 0.7335 |
| QWK | 0.8376 |

## 3. Class-wise Performance

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Healthy | 0.7738 | 0.9750 | 0.8628 | 200 |
| Mild | 0.8161 | 0.5108 | 0.6283 | 139 |
| Moderate | 0.7072 | 0.8533 | 0.7734 | 184 |
| Severe | 0.8608 | 0.5763 | 0.6904 | 118 |
| Proliferative | 0.7094 | 0.7155 | 0.7124 | 116 |

## 4. Final Configuration

- Model: MobileNetEnhanced
- Number of classes: 5
- Input size: 384 × 384
- Batch size: 32
- DataLoader workers: 2
- Dropout: 0.5
- Maximum epochs: 60
- Early stopping patience: 6
- Best checkpoint metric: Validation Macro F1
- Class weights: Enabled
- Weighted sampler: Disabled
- Label smoothing: Disabled
- CLAHE: Disabled
- Ben Graham preprocessing: Disabled

## 5. Loss Function

The model uses an **Ordinal Loss** combining cross-entropy loss with a distance-based ordinal penalty.

- Ordinal lambda: 0.35
- Ordinal power: 2.0

A larger penalty is assigned when the predicted grade is farther from the ground-truth grade.

## 6. Data Augmentation

The final model uses lesion-preserving **CropWeak augmentation**.

- RandomResizedCrop
  - Scale: `(0.90, 1.0)`
  - Ratio: `(0.97, 1.03)`
- RandomHorizontalFlip: `p=0.5`
- RandomRotation: `10°`
- RandomAffine
  - Translation: `(0.03, 0.03)`
  - Scale: `(0.95, 1.05)`
- ColorJitter
  - Brightness: `0.20`
  - Contrast: `0.20`
  - Saturation: `0.15`
  - Hue: `0.03`
- ToTensor

Validation and test images are resized to `384 × 384` and converted to tensors without random augmentation.

## 7. Repository Structure

```text
mobilenet-enhanced-dr-grading/
├── api/
├── checkpoints/
├── configs/
├── docs/
├── results/
├── scripts/
├── src/
├── tests/
├── .gitignore
├── README.md
└── requirements.txt
```

## 8. Dataset

The original fundus image dataset is not included because of privacy, licensing, and file-size considerations.

## 9. Installation

```bash
git clone https://github.com/Dnix0/mobilenet-enhanced-dr-grading.git
cd mobilenet-enhanced-dr-grading
pip install -r requirements.txt
```

## 10. Model Checkpoint

Place the final checkpoint at:

```text
checkpoints/best_model.pt
```

The checkpoint is excluded from Git tracking by default. It may be distributed through a GitHub Release, Git LFS, or an external download link.

## 11. Run the API

```bash
uvicorn api.app:app --host 127.0.0.1 --port 8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## 12. Results

### Training Curves

![Training curves](results/training_curves_4panel.png)

### Confusion Matrix

![Confusion matrix](results/confusion_matrix_final.png)

## 13. Limitations

- Mild recall remains lower than that of the other classes.
- External validation on an independent dataset is required.
- Performance may vary across imaging devices and acquisition conditions.
- The model output must not replace clinical judgment by qualified healthcare professionals.

## 14. Disclaimer

This project is intended for research and educational purposes only. It is not a medical diagnostic system.
