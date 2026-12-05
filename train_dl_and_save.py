from pathlib import Path
import time
import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import torchvision.transforms as transforms

DATA_ROOT = Path(r"C:\Users\METRA\data")
OUT_DIR = Path("./artifacts")
BATCH_SIZE = 32
EPOCHS = 5
LR = 3e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_paths_and_labels(split_dir: Path):
  class_names = sorted([d.name for d in split_dir.iterdir() if d.is_dir()])
  label_to_idx = {name: i for i, name in enumerate(class_names)}
  paths, labels = [], []
  for cname in class_names:
    for p in sorted((split_dir / cname).iterdir()):
      if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        paths.append(p)
        labels.append(label_to_idx[cname])
  return paths, np.array(labels), class_names


class MRIDataset(Dataset):

  def __init__(self, paths, labels, transform):
    self.paths = paths
    self.labels = labels
    self.transform = transform

  def __len__(self):
    return len(self.paths)

  def __getitem__(self, idx):
    with Image.open(self.paths[idx]) as img:
      x = self.transform(img.convert("RGB"))
    return x, int(self.labels[idx])


def extract_features(paths, model, desc):
  model.eval()
  ds = MRIDataset(paths, np.zeros(len(paths)), eval_transform)
  loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
  feats_list = []
  t0 = time.time()
  with torch.no_grad():
    for step, (xb, _) in enumerate(loader, start=1):
      xb = xb.to(DEVICE)
      f = torch.flatten(model(xb), 1).cpu().numpy()
      feats_list.append(f)
      if step % 30 == 0 or step == len(loader):
        print(
            f"[{desc}] batch {step}/{len(loader)} ({time.time() - t0:.1f}s)",
            flush=True,
        )
  return np.vstack(feats_list)


def train_and_eval_dl(
    train_paths, y_train, val_paths, y_val, test_paths, y_test, num_classes
):
  model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
  for param in model.parameters():
    param.requires_grad = False
  for param in model.layer4.parameters():
    param.requires_grad = True
  model.fc = nn.Linear(model.fc.in_features, num_classes)
  model = model.to(DEVICE)

  train_ds = MRIDataset(train_paths, y_train, train_transform)
  val_ds = MRIDataset(val_paths, y_val, eval_transform)
  test_ds = MRIDataset(test_paths, y_test, eval_transform)

  train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
  val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
  test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

  criterion = nn.CrossEntropyLoss()
  optimizer = torch.optim.AdamW(
      filter(lambda p: p.requires_grad, model.parameters()),
      lr=LR,
      weight_decay=1e-4,
  )

  best_val_acc = -1.0
  best_weights = None

  print("\n=== Fine-Tuning ResNet18 (Deep Learning) ===", flush=True)
  for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    train_loss = 0.0
    for xb, yb in train_loader:
      xb, yb = xb.to(DEVICE), yb.to(DEVICE)
      optimizer.zero_grad()
      out = model(xb)
      loss = criterion(out, yb)
      loss.backward()
      optimizer.step()
      train_loss += loss.item() * xb.size(0)

    train_loss /= len(train_ds)

    model.eval()
    val_preds, val_targets = [], []
    with torch.no_grad():
      for xb, yb in val_loader:
        preds = model(xb.to(DEVICE)).argmax(dim=1).cpu().numpy()
        val_preds.extend(preds)
        val_targets.extend(yb.numpy())

    val_acc = accuracy_score(val_targets, val_preds)
    val_f1 = f1_score(val_targets, val_preds, average="macro")
    print(
        f"Epoch {epoch}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Acc:"
        f" {val_acc:.4f} | Val F1: {val_f1:.4f} | {time.time() - t0:.1f}s",
        flush=True,
    )

    if val_acc > best_val_acc:
      best_val_acc = val_acc
      best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

  if best_weights is not None:
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_weights.items()})

  model.eval()
  test_preds, test_targets = [], []
  with torch.no_grad():
    for xb, yb in test_loader:
      preds = model(xb.to(DEVICE)).argmax(dim=1).cpu().numpy()
      test_preds.extend(preds)
      test_targets.extend(yb.numpy())

  test_acc = accuracy_score(test_targets, test_preds)
  test_f1 = f1_score(test_targets, test_preds, average="macro")
  print(
      f"\n[DL Test] Accuracy: {test_acc:.4f} | Macro F1: {test_f1:.4f}",
      flush=True,
  )
  return model, test_acc, test_f1, np.array(test_preds)


def main():
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  print(f"Device: {DEVICE}", flush=True)

  full_train_paths, y_full_train, class_names = load_paths_and_labels(
      DATA_ROOT / "Training"
  )
  test_paths, y_test, _ = load_paths_and_labels(DATA_ROOT / "Testing")

  train_paths, val_paths, y_train, y_val = train_test_split(
      full_train_paths,
      y_full_train,
      test_size=0.15,
      random_state=42,
      stratify=y_full_train,
  )

  # 1) Hybrid ML (Frozen ResNet18 features + SVM)
  backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
  backbone.fc = nn.Identity()
  backbone = backbone.to(DEVICE)

  X_train = extract_features(train_paths, backbone, "Hybrid Train")
  X_test = extract_features(test_paths, backbone, "Hybrid Test")

  scaler = StandardScaler()
  X_train_s = scaler.fit_transform(X_train)
  X_test_s = scaler.transform(X_test)

  svm = SVC(kernel="rbf", C=1.0, random_state=42)
  svm.fit(X_train_s, y_train)
  svm_preds = svm.predict(X_test_s)
  svm_acc = accuracy_score(y_test, svm_preds)
  svm_f1 = f1_score(y_test, svm_preds, average="macro")

  joblib.dump(svm, OUT_DIR / "svm_resnet18.joblib")
  joblib.dump(scaler, OUT_DIR / "scaler.joblib")
  joblib.dump(class_names, OUT_DIR / "class_names.joblib")

  # 2) Fine-tuned Deep Learning model
  dl_model, dl_acc, dl_f1, dl_preds = train_and_eval_dl(
      train_paths, y_train, val_paths, y_val, test_paths, y_test, len(class_names)
  )
  torch.save(dl_model.state_dict(), OUT_DIR / "resnet18_finetuned.pt")

  print("\n=== Final Comparison on Test Set ===", flush=True)
  print(
      f"Hybrid (ResNet18 Features + SVM) | Acc: {svm_acc:.4f} | Macro F1:"
      f" {svm_f1:.4f}",
      flush=True,
  )
  print(
      f"Fine-Tuned ResNet18 (DL)         | Acc: {dl_acc:.4f} | Macro F1:"
      f" {dl_f1:.4f}",
      flush=True,
  )

  best_preds = dl_preds if dl_acc >= svm_acc else svm_preds
  best_name = (
      "Fine-Tuned ResNet18" if dl_acc >= svm_acc else "Hybrid (ResNet18 + SVM)"
  )
  print(f"\nConfusion Matrix ({best_name}):", flush=True)
  print(confusion_matrix(y_test, best_preds), flush=True)
  print(f"\nClassification Report ({best_name}):", flush=True)
  print(
      classification_report(y_test, best_preds, target_names=class_names),
      flush=True,
  )


if __name__ == "__main__":
  main()