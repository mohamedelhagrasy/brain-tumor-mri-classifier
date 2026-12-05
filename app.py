from io import BytesIO
from pathlib import Path
from fastapi import FastAPI
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "artifacts" / "resnet18_finetuned.pt"
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_model(model_path: Path, num_classes: int):
  model = models.resnet18(weights=None)
  model.fc = nn.Linear(model.fc.in_features, num_classes)
  state_dict = torch.load(model_path, map_location=DEVICE)
  model.load_state_dict(state_dict)
  model.to(DEVICE)
  model.eval()
  return model


if not MODEL_PATH.exists():
  raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")

model = load_model(MODEL_PATH, len(CLASS_NAMES))
app = FastAPI(title="Brain Tumor MRI Classifier API", version="1.0.0")

@app.get("/")
def root():
    return FileResponse(APP_DIR / "index.html")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
  if not file.content_type or not file.content_type.startswith("image/"):
    raise HTTPException(
        status_code=400, detail="Please upload a valid image file."
    )

  try:
    raw_bytes = await file.read()
    with Image.open(BytesIO(raw_bytes)) as img:
      tensor = transform(img.convert("RGB")).unsqueeze(0).to(DEVICE)
  except Exception as exc:
    raise HTTPException(
        status_code=400, detail=f"Could not process image: {exc}"
    )

  with torch.no_grad():
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

  best_idx = int(probs.argmax())
  probabilities = {
      cname: round(float(p) * 100, 2) for cname, p in zip(CLASS_NAMES, probs)
  }

  return {
      "predicted_class": CLASS_NAMES[best_idx],
      "confidence_percent": round(float(probs[best_idx]) * 100, 2),
      "probabilities_percent": probabilities,
  }