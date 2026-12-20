"""ให้คะแนนภาพชุดเดียวกับน็อต (ดีตัดสิน 20 ธ.ค. 2569 14:44 น.: ใช้ test ของน็อตครบ 22 รอบ)

ตัวให้คะแนนเหมือน p2-bank-split-scores-2026-12-16-v2.py ทุกขั้น (ResNet-18 ImageNet, ภาพเทา 512x512,
layer2 avg-pool ต่อ layer3, ระยะโคไซน์ของแต่ละแพตช์ไปแพตช์ที่คล้ายที่สุดในคลัง, คะแนน = เฉลี่ย 10 แพตช์ที่ไกลที่สุด)
ต่างแค่คลังและรายการภาพ ซึ่งมาจาก p2-notset-list-2026-12-20-v1.csv:
  bank  = ภาพ train ป้าย 0 ของน็อต 12 ภาพต่อรอบ x 22 รอบ = 264 ภาพ (เลือกห่างเท่า ๆ กันตามเลขเฟรม)
  calib = ภาพ train ป้าย 0 ของน็อตอีก 240 ภาพต่อรอบ = 5,280 ภาพ (ไม่ซ้อนกับคลัง) ใช้ตั้ง T
  test  = ชุด test ของน็อต 27,959 ภาพ (tsfabrics_resnet18_01.csv รีโพน็อต commit 63ae53d) ป้าย 0/1 ตาม true_label ของน็อต
บันทึกทีละ 250 ภาพ รันต่อจากจุดเดิมได้

ใช้:
  python 2_scores.py "$TSF" --list image_list.csv --out <โฟลเดอร์> --limit 20   (ทดลอง)
  python 2_scores.py "$TSF" --list image_list.csv --out <โฟลเดอร์>
$TSF = โฟลเดอร์ TSFabrics ที่มี IMAGE/<รอบ>/<ชื่อภาพ>
ได้: p2-notset-scores-2026-12-20-v1.csv (sequence, image_name, frame, true_label, role, score), bank.txt
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.models as tvm
from PIL import Image

TOP_K = 10
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
CHUNK = 65_536


def patches(model, path):
    gray = Image.open(path).convert("L").resize((512, 512), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(gray, dtype=np.float32) / 255.0).expand(3, 512, 512)
    x = ((x - MEAN) / STD).unsqueeze(0).to(DEVICE)
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    f2 = model.layer2(model.layer1(x))
    f3 = model.layer3(f2)
    f = torch.cat([F.avg_pool2d(f2, 2), f3], dim=1)
    return f[0].flatten(1).T


def patch_dist(p, bank_n):
    q = F.normalize(p, dim=1)
    best = torch.full((q.shape[0],), -2.0, device=q.device)
    for i in range(0, bank_n.shape[0], CHUNK):
        best = torch.maximum(best, (q @ bank_n[i:i + CHUNK].T).max(dim=1).values)
    return 1 - best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root, out = Path(a.root).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    L = pd.read_csv(a.list)
    L["path"] = [root / "IMAGE" / s / n for s, n in zip(L.sequence, L.image_name)]
    miss = [str(p) for p in L.path if not p.exists()]
    assert not miss, f"หาไฟล์ภาพไม่เจอ {len(miss)} ภาพ เช่น {miss[:3]}"
    bank_rows = L[L.role == "bank"]
    assert len(bank_rows) == 264
    todo = L[L.role != "bank"]
    if a.limit:
        todo = todo.groupby(["sequence", "role"]).head(a.limit)

    part = out / "p2-notset-scores-2026-12-20-v1.partial.csv"
    if part.exists():
        prev = pd.read_csv(part)
        done = set(zip(prev.sequence, prev.image_name))
        todo = todo[[(s, n) not in done for s, n in zip(todo.sequence, todo.image_name)]]
        print(f"รันต่อ: มีแล้ว {len(done)} ภาพ", flush=True)
    model = tvm.resnet18(weights="IMAGENET1K_V1").to(DEVICE).eval()
    buf, n = [], 0
    with torch.no_grad():
        t0 = time.time()
        bank = F.normalize(torch.cat([patches(model, p) for p in bank_rows.path]), dim=1)
        print(f"คลัง {len(bank_rows)} ภาพ = {bank.shape[0]} แพตช์ x {bank.shape[1]} มิติ ({time.time() - t0:.0f} วินาที)", flush=True)
        t0 = time.time()
        for r in todo.itertuples():
            d = patch_dist(patches(model, r.path), bank)
            buf.append({"sequence": r.sequence, "image_name": r.image_name, "frame": r.frame, "true_label": r.true_label,
                        "role": r.role, "score": d.topk(TOP_K).values.mean().item()})
            n += 1
            if len(buf) >= 250:
                pd.DataFrame(buf).to_csv(part, mode="a", header=not part.exists(), index=False)
                buf = []
            if n % 500 == 0:
                print(n, "/", len(todo), "ภาพ", f"{(time.time() - t0) / n:.3f} วินาทีต่อภาพ", flush=True)
        if buf:
            pd.DataFrame(buf).to_csv(part, mode="a", header=not part.exists(), index=False)
    allr = pd.read_csv(part).drop_duplicates(["sequence", "image_name"])
    if not a.limit:
        allr.to_csv(out / "p2-notset-scores-2026-12-20-v1.csv", index=False)
    (out / "bank.txt").write_text("\n".join(str(p) for p in bank_rows.path))
    print(f"รวม {len(allr)} แถว; รอบนี้ {n} ภาพ บน {DEVICE} เฉลี่ย {(time.time() - t0) / max(n, 1):.3f} วินาทีต่อภาพ", flush=True)


if __name__ == "__main__":
    main()
