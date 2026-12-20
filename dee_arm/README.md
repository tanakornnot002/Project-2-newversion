# โค้ดแขนของดี สำหรับรันบนเครื่องน็อต (20 ธ.ค. 2569)

โฟลเดอร์นี้เพิ่มเข้ามาในกิ่ง dee-arm ไม่ได้แก้ไฟล์เดิมของรีโพ

ใช้ภาพชุด test เดียวกับน็อต (tsfabrics_resnet18_01.csv) และสเปก EWMA เดียวกับน็อต (ewma_params.npz) แล้วเทียบสองแขนในไฟล์ผลเดียว

## ต้องมีในเครื่อง

- Python 3.10 ขึ้นไป และแพ็กเกจใน requirements.txt (`pip install -r requirements.txt`)
- โฟลเดอร์ TSFabrics ที่มีภาพ `IMAGE/<รอบ>/<ชื่อภาพ>.jpeg` ครบ 22 รอบที่อยู่ในชุด test ของน็อต
- ไฟล์จากรีโพน็อต: `resnet18_output/csv/tsfabrics_manifest_01.csv`, `resnet18_output/csv/tsfabrics_resnet18_01.csv`, `resnet18_output/ewma_params.npz`
- GPU ไม่บังคับ: สคริปต์ใช้ CUDA ถ้ามี, MPS บน Mac, ไม่งั้นใช้ CPU (CPU ช้ากว่ามาก)
- ครั้งแรกต้องต่ออินเทอร์เน็ต เพื่อให้ torchvision โหลดน้ำหนัก ResNet-18 ImageNet

## ไฟล์

| ไฟล์ | หน้าที่ |
|---|---|
| 1_make_list.py | ทำรายการภาพ: คลังภาพปกติ 264 ภาพ, ชุดตั้ง T 5,280 ภาพ (จากภาพ train ป้าย 0 ของน็อต), test 27,959 ภาพ |
| 2_scores.py | ให้คะแนนความแปลกทุกภาพในรายการ (ResNet-18 ImageNet ไม่เทรน, ระยะแพตช์ถึงคลังภาพปกติ) |
| 3_two_arms.py | ตั้ง T, แปลงเป็น 0/1, จำลอง ARL0/ARL1 ของแขนน็อตและแขนดี, ตรวจกับลูกโซ่มาร์คอฟ |
| ewmap_core.py | ตัวจำลอง EWMA-p ที่สองแขนใช้ร่วมกัน |
| markov.py | ARL จากลูกโซ่มาร์คอฟ ใช้ตรวจผลมอนติคาร์โล |

## ขั้นตอน (รันในโฟลเดอร์นี้)

```
REPO=..            # โฟลเดอร์นี้อยู่ในรีโพน็อตแล้ว (กิ่ง dee-arm)
TSF=/path/to/TSfabrics

python 1_make_list.py --manifest $REPO/resnet18_output/csv/tsfabrics_manifest_01.csv \
  --test $REPO/resnet18_output/csv/tsfabrics_resnet18_01.csv --out image_list.csv

python 2_scores.py "$TSF" --list image_list.csv --out scores_test --limit 3   # ทดลอง ดูว่ารันผ่าน
python 2_scores.py "$TSF" --list image_list.csv --out scores                  # รันจริง

python 3_two_arms.py --scores scores/p2-notset-scores-2026-12-20-v1.csv \
  --not-csv $REPO/resnet18_output/csv/tsfabrics_resnet18_01.csv \
  --not-npz $REPO/resnet18_output/ewma_params.npz --out results
```

- ขั้น 2 บน Mac M (MPS) ใช้ราว 0.16 วินาทีต่อภาพ รวม 33,239 ภาพ ประมาณ 90-100 นาที ถ้าหยุดกลางทาง รันคำสั่งเดิมซ้ำ สคริปต์จะรันต่อจาก partial.csv
- ขั้น 3 ใช้ราว 1 นาที ใส่ `--quick` ถ้าจะลองว่ารันผ่าน (ผล --quick ไม่ใช้รายงาน)
- ถ้าน็อตเทรนโมเดลใหม่ (เช่น แบ่ง train/test ตามเฟรม) ต้องรันใหม่ตั้งแต่ขั้น 1 เพราะชุด test และภาพ train เปลี่ยน

## ผลลัพธ์

- `image_list.csv`: sequence, image_name, frame, true_label, role (bank/calib/test) ไม่มีการสุ่ม รันซ้ำได้ไฟล์เดิม
- `scores/p2-notset-scores-2026-12-20-v1.csv`: คะแนนของ calib และ test, `scores/bank.txt`: ภาพที่อยู่ในคลัง
- `results/two_arms_arl.csv`: หนึ่งแถวต่อ แขน × (ARL0 หรือ p1) × จำนวนรอบ มี ARL, SE, SDRL, Q10, MRL, Q90, p ที่เกิดจริง, ARL จากมาร์คอฟ
- `results/two_arms_meta.json`: P0, L, T, FPR/TPR ของแต่ละแขน, สัดส่วนเกิน T รายรอบ, sha256 ของไฟล์ input

## สเปกที่ใช้ (ต้องตรงกันทั้งสองแขน)

- P0 และ L อ่านจาก ewma_params.npz ของน็อต ไม่จูน L ใหม่
- λ = 0.1, n = 100, ขีดจำกัดสองด้าน p0 ± L·σ·sqrt(λ/(2−λ)·(1−(1−λ)^(2t))), Z0 = P0, นับหลุดตั้งแต่กลุ่มที่ 1
- p1 = 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20
- จำนวนรอบ: ARL0 100,000 รอบ, ARL1 20,000 รอบ และ 1,000 รอบตามแบบอาจารย์ (ทั้งสองแบบอยู่ในไฟล์ผล)
- หน่วย ARL = กลุ่ม (กลุ่มละ 100 ภาพ)

## แขนในไฟล์ผล

- `not`: 0/1 = pred_label ของน็อต สุ่มแบบเดียวกับไฟล์ 2 และ 4 ของน็อต
- `dee_same`: 0/1 = คะแนนของดีเกิน T สุ่มแบบเดียวกับ `not` ทุกขั้น (ตอนปกติมีภาพตำหนิสัดส่วน P0)
- `dee_d0`: 0/1 = คะแนนของดีเกิน T ตอนปกติไม่มีภาพตำหนิ ตอนเลื่อนผสมภาพตำหนิ d = (p1 − P0)/(TPR − P0)
- T ตั้งให้ภาพปกติในชุดตั้ง T เกิน T สัดส่วนราว P0 ในแขน `dee_same` ภาพปกติได้ 1 ราว P0 อยู่แล้ว คาดว่า p ตอนปกติจะสูงราว 2 เท่าของ P0 (ถ้า TPR ใกล้ 1) และ ARL0 จะสั้น ยังไม่ได้ตัดสินว่าจะใช้แบบไหนเป็นหลัก

## ข้อจำกัดที่รู้

- ชุด test ปัจจุบันของน็อตแบ่งแบบสุ่ม ภาพติดกันอยู่ทั้งใน train (ซึ่งเป็นที่มาของคลังและชุดตั้ง T) และ test ผลของทั้งสองแขนจึงน่าจะดีเกินจริง
- ใช้ 22 รอบทุกแสง ไม่ใช่แสงเดียว
- สุ่มภาพแบบอิสระ ยังไม่รวมผลของภาพที่ติดกัน
