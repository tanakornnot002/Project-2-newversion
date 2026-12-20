"""ขั้น 1: ทำรายการภาพสำหรับแขนของดี จากไฟล์ของรีโพน็อต

อ่าน tsfabrics_manifest_01.csv (ภาพทั้งหมด) และ tsfabrics_resnet18_01.csv (ชุด test ของน็อต)
  bank  = ภาพ train (ไม่อยู่ใน test) ป้าย 0 รอบละ 12 ภาพ เลือกห่างเท่า ๆ กันตามเลขเฟรม (22 รอบ = 264 ภาพ)
  calib = ภาพ train ป้าย 0 ที่เหลือ รอบละ 240 ภาพ เลือกห่างเท่า ๆ กัน (5,280 ภาพ) ใช้ตั้ง T
  test  = ชุด test ของน็อตทั้งหมด ป้ายตาม true_label ของน็อต (รอยตัด = 0)
ไม่มีการสุ่ม รันซ้ำได้ผลเดิม

ใช้: python 1_make_list.py --manifest resnet18_output/csv/tsfabrics_manifest_01.csv
                           --test resnet18_output/csv/tsfabrics_resnet18_01.csv --out image_list.csv
"""
import argparse

import numpy as np
import pandas as pd

BANK_PER_RUN, CALIB_PER_RUN = 12, 240

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--test", required=True)
ap.add_argument("--out", default="image_list.csv")
a = ap.parse_args()

k = ["sequence", "image_name"]
m = pd.read_csv(a.manifest)
t = pd.read_csv(a.test)
mm = m.merge(t[k].assign(test=1), on=k, how="left")
mm["test"] = mm.test.fillna(0).astype(int)
mm["frame"] = mm.image_name.str[:6].astype(int)
assert mm.test.sum() == len(t), "ภาพ test บางภาพไม่อยู่ใน manifest"

parts = []
for seq, g in mm[(mm.test == 0) & (mm.true_label == 0)].sort_values("frame").groupby("sequence"):
    bank = g.iloc[np.linspace(0, len(g) - 1, BANK_PER_RUN).round().astype(int)]
    rest = g.drop(bank.index)
    calib = rest.iloc[np.linspace(0, len(rest) - 1, CALIB_PER_RUN).round().astype(int)]
    assert calib.index.is_unique, f"{seq}: ภาพ train ป้าย 0 ไม่พอ"
    parts += [bank.assign(role="bank"), calib.assign(role="calib")]
parts.append(mm[mm.test == 1].assign(role="test"))
out = pd.concat(parts)[["sequence", "image_name", "frame", "true_label", "role"]]
assert not out.duplicated(k).any()
out.to_csv(a.out, index=False)
print(out.role.value_counts().to_string())
