from pathlib import Path
import sys
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

MODEL_PATH = Path("./artifacts/resnet18_finetuned.pt")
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


def predict_image(image_path: Path, model):
  with Image.open(image_path) as img:
    tensor = transform(img.convert("RGB")).unsqueeze(0).to(DEVICE)

  with torch.no_grad():
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

  best_idx = int(probs.argmax())
  return CLASS_NAMES[best_idx], float(probs[best_idx]), probs


def main():
  if len(sys.argv) < 2:
    print("Usage: py predict.py <path_to_image>")
    sys.exit(1)

  img_path = Path(sys.argv[1])
  if not img_path.exists():
    print(f"Image not found: {img_path}")
    sys.exit(1)

  if not MODEL_PATH.exists():
    print(f"Model weights not found at: {MODEL_PATH}")
    sys.exit(1)

  model = load_model(MODEL_PATH, len(CLASS_NAMES))
  pred_class, confidence, probs = predict_image(img_path, model)

  print(f"\nImage: {img_path}")
  print(f"Predicted Class: {pred_class} (Confidence: {confidence*100:.2f}%)")
  print("\nAll Class Probabilities:")
  for cname, p in zip(CLASS_NAMES, probs):
    print(f"  - {cname:12s}: {p*100:.2f}%")


if __name__ == "__main__":
  main()