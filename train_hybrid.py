from pathlib import Path
import time
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torchvision.models as models
import torchvision.transforms as transforms

DATA_ROOT = Path(r"C:\Users\METRA\data")
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_dataset(split_dir: Path):
  class_names = sorted([d.name for d in split_dir.iterdir() if d.is_dir()])
  label_to_idx = {name: i for i, name in enumerate(class_names)}
  image_paths, labels = [], []
  for cname in class_names:
    cdir = split_dir / cname
    for p in sorted(cdir.iterdir()):
      if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        image_paths.append(p)
        labels.append(label_to_idx[cname])
  return image_paths, np.array(labels), class_names


def extract_features(image_paths, model, split_name):
  model.eval()
  all_features = []
  start = time.time()
  total = len(image_paths)
  with torch.no_grad():
    for i in range(0, total, BATCH_SIZE):
      batch_paths = image_paths[i : i + BATCH_SIZE]
      tensors = []
      for p in batch_paths:
        with Image.open(p) as img:
          tensors.append(transform(img.convert("RGB")))
      batch_tensor = torch.stack(tensors).to(DEVICE)
      feats = model(batch_tensor)
      feats = torch.flatten(feats, 1).cpu().numpy()
      all_features.append(feats)
      done = min(i + BATCH_SIZE, total)
      if done % 640 == 0 or done == total:
        print(
            f"[{split_name}] {done}/{total} images ({time.time() - start:.1f}s)",
            flush=True,
        )
  return np.vstack(all_features)


def main():
  print(f"Using device: {DEVICE}", flush=True)
  train_paths, y_train, class_names = load_dataset(DATA_ROOT / "Training")
  test_paths, y_test, _ = load_dataset(DATA_ROOT / "Testing")

  print("Loading ResNet18 weights...", flush=True)
  backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
  backbone.fc = torch.nn.Identity()
  backbone = backbone.to(DEVICE)

  X_train = extract_features(train_paths, backbone, "Train")
  X_test = extract_features(test_paths, backbone, "Test")

  scaler = StandardScaler()
  X_train_s = scaler.fit_transform(X_train)
  X_test_s = scaler.transform(X_test)

  models_ml = {
      "LogisticRegression": LogisticRegression(max_iter=1000),
      "RandomForest": RandomForestClassifier(
          n_estimators=200, random_state=42, n_jobs=-1
      ),
      "SVM (RBF)": SVC(kernel="rbf", C=1.0, random_state=42),
  }

  print("\n=== ML Results ===", flush=True)
  for name, clf in models_ml.items():
    clf.fit(X_train_s, y_train)
    preds = clf.predict(X_test_s)
    print(
        f"{name:20s} | Acc: {accuracy_score(y_test, preds):.4f} | F1:"
        f" {f1_score(y_test, preds, average='macro'):.4f}",
        flush=True,
    )

  print("\nClassification Report (SVM):", flush=True)
  print(
      classification_report(
          y_test,
          models_ml["SVM (RBF)"].predict(X_test_s),
          target_names=class_names,
      ),
      flush=True,
  )


if __name__ == "__main__":
  main()