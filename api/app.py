from pathlib import Path
import sys
import io

import torch
from PIL import Image
from torchvision import transforms

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware


# =========================
# 프로젝트 경로 설정
# =========================
PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.model import EnhancedMobileNet


# =========================
# 최종 모델 설정
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 최종 대표 모델
# MobileNetEnhanced / img_size=384 / batch_size=32 / dropout=0.5 / ordinal_lambda=0.35
MODEL_PATH = (
    PROJECT_DIR
    / "outputs_augfix_img384_bs32_lambda0_35_dropout0_5_seed123"
    / "best_model.pt"
)

CLASS_NAMES = [
    "Healthy",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative",
]

MODEL_INFO = {
    "model_name": "MobileNetEnhanced",
    "task": "5-class Diabetic Retinopathy Classification",
    "input_size": 384,
    "dropout": 0.5,
    "classes": CLASS_NAMES,
    "checkpoint": str(MODEL_PATH),
    "performance": {
        "accuracy": 0.7186,
        "macro_f1": 0.6969,
        "qwk": 0.7931,
    },
    "preprocessing": {
        "rgb": True,
        "resize": "384x384",
        "to_tensor": True,
        "clahe": False,
        "ben_graham": False,
    },
}


# =========================
# 추론 전처리
# 학습 최종 모델 기준: RGB -> Resize(384,384) -> ToTensor
# =========================
infer_transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
])


# =========================
# 모델 로드
# =========================
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

model = EnhancedMobileNet(num_classes=5, dropout=0.5).to(DEVICE)
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)

# 일반 state_dict 저장 형식과 dict 내부에 state_dict가 들어있는 형식 모두 대응
if isinstance(state_dict, dict) and "state_dict" in state_dict:
    state_dict = state_dict["state_dict"]

model.load_state_dict(state_dict)
model.eval()

print("✅ Model loaded:", MODEL_PATH)
print("✅ Device:", DEVICE)


# =========================
# FastAPI 생성
# =========================
app = FastAPI(
    title="MobileNetEnhanced DR Classification API",
    description="5-class diabetic retinopathy classification API using MobileNetEnhanced",
    version="1.0.0",
)


# =========================
# CORS 설정
# 개발 중에는 전체 허용. 배포 시 프론트 주소로 제한 권장.
# =========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# 기본 API
# =========================
@app.get("/")
def root():
    return {
        "message": "MobileNetEnhanced DR Classification API is running",
        "device": str(DEVICE),
        "model_loaded": MODEL_PATH.exists(),
        "model_info": MODEL_INFO,
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "model_loaded": MODEL_PATH.exists(),
        "model_path": str(MODEL_PATH),
    }


@app.get("/model-info")
def model_info():
    return MODEL_INFO


# =========================
# 예측 API
# =========================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

    x = infer_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())

    probabilities = {
        CLASS_NAMES[i]: float(probs[i].item())
        for i in range(len(CLASS_NAMES))
    }

    return {
        "filename": file.filename,
        "predicted_class_id": pred_idx,
        "predicted_class_name": CLASS_NAMES[pred_idx],
        "confidence": confidence,
        "probabilities": probabilities,
    }
