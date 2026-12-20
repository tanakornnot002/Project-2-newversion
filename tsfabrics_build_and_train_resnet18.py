import os
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# ==========================================
# 1. ตั้งค่าพารามิเตอร์หลัก (ตั้งค่า BASE_DIR ได้ ไม่ hardcode path)
# ==========================================
BASE_DIR = os.environ.get("PROJECT_BASE_DIR", os.getcwd())
TSFABRICS_DIR = os.path.join(BASE_DIR, "TSfabrics")
IMAGE_DIR = os.path.join(TSFABRICS_DIR, "IMAGE")
ANNOT_DIR = os.path.join(TSFABRICS_DIR, "ANNOTATION")

MANIFEST_CSV = os.path.join(BASE_DIR, "resnet18_output", "csv", "tsfabrics_manifest_01.csv")
OUTPUT_PRED_CSV = os.path.join(BASE_DIR, "resnet18_output", "csv", "tsfabrics_resnet18_01.csv")

# เลือก Sequence ที่ต้องการใช้:
# - ตั้งเป็น None หากต้องการใช้ครบทั้ง 22 Sequence
# - หรือใส่เป็น list เช่น ["T1_S148_I108_2", "T1_S164_I192_1", "T2_S287_I185_1"] เพื่อรันเร็วๆ ก่อน
SELECTED_SEQS = None

# จำนวนรอบเทรนและขนาด Batch
NUM_EPOCHS = 5
BATCH_SIZE = 64       # ใช้ 64 เพื่อให้ GPU ทำงานเร็วขึ้น (ถ้า VRAM เต็มให้ลดเป็น 32)
LEARNING_RATE = 1e-4
NUM_WORKERS = 4
THRESHOLD = 0.5
SEED = 42

# ==========================================
# 2. ล็อก Seed
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ==========================================
# 3. สร้าง Manifest และ Binary Label 0/1 จาก IMAGE + ANNOTATION/defect
# ==========================================
def build_manifest(image_dir, annot_dir, selected_seqs=None):
    all_seqs = sorted([
        d for d in os.listdir(image_dir)
        if os.path.isdir(os.path.join(image_dir, d))
    ])
    if selected_seqs is not None:
        all_seqs = [s for s in all_seqs if s in selected_seqs]

    records = []
    for seq in all_seqs:
        seq_img_dir = os.path.join(image_dir, seq)
        seq_defect_dir = os.path.join(annot_dir, seq, "defect")

        # ดึงเลขเฟรม (ตัดนามสกุล .png ออก) ที่มีอยู่ในโฟลเดอร์ defect/
        defect_stems = set()
        if os.path.isdir(seq_defect_dir):
            for f in os.listdir(seq_defect_dir):
                if f.lower().endswith(".png"):
                    defect_stems.add(os.path.splitext(f)[0])

        # จับคู่กับภาพ .jpeg ใน IMAGE/<seq>/
        img_files = sorted([
            f for f in os.listdir(seq_img_dir)
            if f.lower().endswith((".jpeg", ".jpg", ".png"))
        ])
        for f in img_files:
            stem = os.path.splitext(f)[0]
            label = 1 if stem in defect_stems else 0
            records.append({
                "sequence": seq,
                "image_name": f,
                "image_path": os.path.join(seq_img_dir, f),
                "true_label": label
            })

    df = pd.DataFrame(records)
    return df

# ==========================================
# 4. Dataset แปลงภาพเป็นตัวเลข (Tensor)
# ==========================================
class TSfabricsDataset(Dataset):
    def __init__(self, df, transform=None):
        self.sequences = df["sequence"].values
        self.names = df["image_name"].values
        self.paths = df["image_path"].values
        self.labels = df["true_label"].values
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return (
            img,
            torch.tensor(self.labels[idx], dtype=torch.float32),
            self.sequences[idx],
            self.names[idx],
            self.paths[idx]
        )

# ==========================================
# 5. Main Pipeline
# ==========================================
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    print(f"Using device: {device}")

    # Step A: สร้าง Manifest 0/1
    df = build_manifest(IMAGE_DIR, ANNOT_DIR, SELECTED_SEQS)
    os.makedirs(os.path.dirname(MANIFEST_CSV), exist_ok=True)
    df.to_csv(MANIFEST_CSV, index=False)

    n_normal = (df["true_label"] == 0).sum()
    n_defect = (df["true_label"] == 1).sum()
    print(f"สร้าง Manifest สำเร็จ: {MANIFEST_CSV}")
    print(f"รวมทั้งหมด: {len(df)} ภาพ | Normal (0): {n_normal} | Detection/Defect (1): {n_defect}\n")

    # Step B: แบ่ง Train 70% แรก / Test 30% ท้าย ตามลำดับเฟรมของแต่ละ sequence
    train_parts = []
    test_parts = []
    for seq, group in df.groupby("sequence", sort=True):
        group = group.sort_values("image_name").reset_index(drop=True)
        split_idx = int(len(group) * 0.7)
        train_parts.append(group.iloc[:split_idx])
        test_parts.append(group.iloc[split_idx:])

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    print(f"Sequential Split -> Train: {len(train_df)} ภาพ | Test: {len(test_df)} ภาพ\n")

    # Transform แปลงภาพเป็นตัวเลข (Normalize ตามมาตรฐาน ResNet-18)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": True,
        "persistent_workers": (NUM_WORKERS > 0),
    }
    train_loader = DataLoader(TSfabricsDataset(train_df, transform), shuffle=True, **loader_kwargs)
    test_loader = DataLoader(TSfabricsDataset(test_df, transform), shuffle=False, **loader_kwargs)

    # Step C: สร้างโมเดล ResNet-18 (Output = 1 ค่าสำหรับ Binary 0/1)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Step D: เทรนโมเดล
    print("เริ่มเทรน ResNet-18... ได้เลยจ้าาาาาา")
    for ep in range(1, NUM_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for xb, yb, _, _, _ in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True).unsqueeze(1)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(xb), yb)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * xb.size(0)

        epoch_loss = running_loss / len(train_df)
        print(f"Epoch {ep:02d}/{NUM_EPOCHS:02d} | Train Loss: {epoch_loss:.4f}")

    # Step E: ประเมินผลและบันทึกค่า 0/1 ลง CSV
    model.eval()
    correct = 0
    total = 0
    results = []

    with torch.no_grad():
        for xb, yb, seqs, names, paths in test_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True).unsqueeze(1)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                probs = torch.sigmoid(logits)

            preds = (probs >= THRESHOLD).float()
            correct += (preds == yb).sum().item()
            total += yb.size(0)

            for seq, name, path, true_y, pred_y, prob in zip(
                seqs, names, paths, yb.cpu().numpy(), preds.cpu().numpy(), probs.cpu().numpy()
            ):
                results.append({
                    "sequence": seq,
                    "image_name": name,
                    "true_label": int(true_y[0]),
                    "pred_label": int(pred_y[0]),   # ค่า 0 หรือ 1 ที่จะนำไปเข้า EWMA ต่อไป
                    "score": float(prob[0]),        # ค่าความน่าจะเป็น (0.0 - 1.0)
                    "image_path": path
                })

    acc = (correct / total) * 100
    print(f"\n เสร็จสิ้น! Test Accuracy = {acc:.2f}%")

    os.makedirs(os.path.dirname(OUTPUT_PRED_CSV), exist_ok=True)
    out_df = pd.DataFrame(results).sort_values(by=["sequence", "image_name"])
    out_df.to_csv(OUTPUT_PRED_CSV, index=False)
    print(f" บันทึกไฟล์ผลลัพธ์ 0/1 ไว้ที่: {OUTPUT_PRED_CSV} ({len(out_df)} ภาพ)")

if __name__ == "__main__":
    main()