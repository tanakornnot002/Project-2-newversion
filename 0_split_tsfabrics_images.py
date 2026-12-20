import os
import shutil
import pandas as pd

# ==============================================================================
# 1. กำหนดพาธของชุดข้อมูล TSfabrics และโฟลเดอร์ปลายทาง (ตั้งค่าได้ ไม่ hardcode)
# ==============================================================================
project_root = os.environ.get("PROJECT_BASE_DIR", os.getcwd())
base_dir = os.path.join(project_root, "TSfabrics")
csv_dir = os.path.join(base_dir, "CSV")
image_root_dir = os.path.join(base_dir, "IMAGE")
output_base_dir = os.path.join(project_root, "output_Data")

if not os.path.exists(csv_dir):
    raise FileNotFoundError(f"ไม่พบโฟลเดอร์ CSV: {csv_dir}")
if not os.path.exists(image_root_dir):
    raise FileNotFoundError(f"ไม่พบโฟลเดอร์ IMAGE: {image_root_dir}")

os.makedirs(output_base_dir, exist_ok=True)


def find_existing_image(img_folder, raw_name):
    """ค้นหาไฟล์ภาพจริง โดยรองรับกรณีชื่อใน CSV เป็น .png แต่ไฟล์จริงเป็น .jpeg หรือ .jpg"""
    stem, ext = os.path.splitext(str(raw_name).strip())
    candidates = []
    if ext:
        candidates.append(f"{stem}{ext}")
    candidates.extend([f"{stem}.jpeg", f"{stem}.jpg", f"{stem}.png"])

    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        full_path = os.path.join(img_folder, cand)
        if os.path.exists(full_path):
            return full_path
    return None


# ==============================================================================
# 2. วนลูปอ่านทุกไฟล์ CSV ใน TSfabrics/CSV และแยกภาพตามป้ายกำกับ:
#    - รอยตัด = 0 (defect_count > 0 หรือ Label > 1):
#      - Label == 1           -> Normal (0)
#      - Label in {2,3,4,5}   -> Detection (1)
# ==============================================================================
DEFECT_THRESHOLD = 0  # รอยตัด = 0 ให้ตรงกับสคริปต์เทรน
csv_files = sorted([f for f in os.listdir(csv_dir) if f.lower().endswith(".csv")])
if not csv_files:
    raise FileNotFoundError(f"ไม่พบไฟล์ .csv ในโฟลเดอร์: {csv_dir}")

all_summary_records = []
total_normal = 0
total_detection = 0
total_missing = 0

print(f"พบทั้งหมด {len(csv_files)} sequence ใน {csv_dir} (รอยตัด = {DEFECT_THRESHOLD})\n" + "=" * 60)

for csv_file in csv_files:
    folder_name = os.path.splitext(csv_file)[0]
    csv_path = os.path.join(csv_dir, csv_file)
    img_dir = os.path.join(image_root_dir, folder_name)

    if not os.path.exists(img_dir):
        print(f"[ข้าม] ไม่พบโฟลเดอร์ภาพสำหรับ {folder_name}: {img_dir}")
        continue

    output_root = os.path.join(output_base_dir, folder_name)
    normal_dir = os.path.join(output_root, "Normal")
    detection_dir = os.path.join(output_root, "Detection")
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(detection_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    records = []
    count_normal = 0
    count_detection = 0
    missing_files = 0

    for _, row in df.iterrows():
        label_val = int(row["Label"])

        if label_val == 1:
            target_label = 0
            folder_tag = "Normal"
            dst_folder = normal_dir
        elif label_val in (2, 3, 4, 5):
            target_label = 1
            folder_tag = "Detection"
            dst_folder = detection_dir
        else:
            continue

        src_path = find_existing_image(img_dir, row["FileName"])
        if src_path is None:
            missing_files += 1
            continue

        actual_fname = os.path.basename(src_path)
        dst_path = os.path.join(dst_folder, actual_fname)
        if not os.path.exists(dst_path):
            shutil.copy2(src_path, dst_path)

        if target_label == 0:
            count_normal += 1
        else:
            count_detection += 1

        rec = {
            "sequence": folder_name,
            "csv_filename": row["FileName"],
            "actual_filename": actual_fname,
            "folder": folder_tag,
            "original_label": label_val,
            "target": target_label,
        }
        records.append(rec)
        all_summary_records.append(rec)

    manifest_path = os.path.join(output_root, "split_summary.csv")
    pd.DataFrame(records).to_csv(manifest_path, index=False, encoding="utf-8-sig")

    total_normal += count_normal
    total_detection += count_detection
    total_missing += missing_files

    print(
        f"[{folder_name}] Normal (Label=1 -> 0): {count_normal:5d} | "
        f"Detection (Label 2-5 -> 1): {count_detection:5d} | Missing: {missing_files}"
    )

# บันทึกไฟล์สรุปรวมทุก sequence
all_manifest_path = os.path.join(output_base_dir, "all_sequences_split_summary.csv")
pd.DataFrame(all_summary_records).to_csv(all_manifest_path, index=False, encoding="utf-8-sig")

print("=" * 60)
print(f"แยกไฟล์ภาพทุก sequence เสร็จสมบูรณ์ (รอยตัด = {DEFECT_THRESHOLD}):")
print(f" 1. Normal    (Label=1 -> 0)   รวม: {total_normal:,} ภาพ")
print(f" 2. Detection (Label 2-5 -> 1) รวม: {total_detection:,} ภาพ")
print(f" - ไฟล์สรุปรวมทุก sequence: {os.path.abspath(all_manifest_path)}")
if total_missing > 0:
    print(f" - ไม่พบไฟล์ต้นฉบับรวม: {total_missing:,} ไฟล์")
print("=" * 60)