import os
import numpy as np
import pandas as pd

# ==============================================================================
# ขั้นตอนที่ 1: โหลดข้อมูลผลทายของโมเดล (แยก pool ตาม true_label) และหาค่า P0
# ==============================================================================
BASE_DIR = os.environ.get("PROJECT_BASE_DIR", os.getcwd())
csv_path = os.path.join(BASE_DIR, "resnet18_output", "csv", "tsfabrics_resnet18_01.csv")
out_dir = os.path.join(BASE_DIR, "resnet18_output")
os.makedirs(out_dir, exist_ok=True)

if not os.path.exists(csv_path):
    raise FileNotFoundError(f"ไม่พบไฟล์ {csv_path} กรุณารัน tsfabrics_build_and_train_resnet18.py ก่อนครับ")

df = pd.read_csv(csv_path)

# แยก pool ผลทาย pred_label (0/1) ตามป้ายจริง true_label (0 = ปกติ, 1 = ผิดปกติ)
preds_normal = df[df["true_label"] == 0]["pred_label"].to_numpy(dtype=np.int8)
preds_defect = df[df["true_label"] == 1]["pred_label"].to_numpy(dtype=np.int8)

total_images = len(df)
pred_defects = int(np.sum(df["pred_label"] == 1))
true_defects = int(np.sum(df["true_label"] == 1)) if "true_label" in df.columns else pred_defects

P0 = true_defects / total_images
p_hat_model = pred_defects / total_images

print(f"1. ประชากรทั้งหมด = {total_images:,} ภาพ")
print(f"   - true_label=1 มี {true_defects:,} ภาพ -> P0 (ฐานจากป้ายจริง) = {P0:.6f}")
print(f"   - pred_label=1 มี {pred_defects:,} ภาพ -> P_hat (จากผลทายโมเดล) = {p_hat_model:.6f}")


# ==============================================================================
# ขั้นตอนที่ 2-4: สุ่มจำนวนของเสียจริงตาม P0 -> หยิบ pred_label (0/1) จากโมเดล
#                -> แปลงเป็น Z_t (Z0=P0) -> เช็ก UCL/LCL จน OOC เพื่อเก็บ RL
# ==============================================================================
def get_single_RL_from_model(
    p0, L, lam, n, preds_normal, preds_defect, max_steps=10000, rng=None
):
    if rng is None:
        rng = np.random.default_rng()

    std_p = np.sqrt(max(p0 * (1.0 - p0), 1e-8) / n)
    z_t = p0  # กำหนด Z0 = P0
    base_factor = lam / (2.0 - lam)
    one_minus_lam = 1.0 - lam
    one_minus_lam_2t = 1.0
    decay = one_minus_lam ** 2

    for t in range(1, max_steps + 1):
        # 1) สุ่มจำนวนภาพของเสียจริงตามสัดส่วน P0
        k_defect = rng.binomial(n, p0)
        k_normal = n - k_defect

        # 2) สุ่มหยิบผลทาย pred_label (0/1) ของโมเดลจากแต่ละกลุ่ม
        s_def = rng.choice(preds_defect, size=k_defect, replace=True).sum() if k_defect > 0 else 0
        s_nor = rng.choice(preds_normal, size=k_normal, replace=True).sum() if k_normal > 0 else 0
        p_hat_t = (s_def + s_nor) / n

        # 3) แปลง p_hat_t เป็นสถิติ EWMA Z_t
        z_t = lam * p_hat_t + one_minus_lam * z_t

        # 4) สร้างขอบเขต UCL_t / LCL_t ณ กลุ่มที่ t
        one_minus_lam_2t *= decay
        factor = np.sqrt(base_factor * (1.0 - one_minus_lam_2t))
        ucl_t = p0 + L * std_p * factor
        lcl_t = max(0.0, p0 - L * std_p * factor)

        if z_t > ucl_t or z_t < lcl_t:
            return t

    return max_steps


def run_simulation(p0, L, lam, n, num_sim, seed=42):
    rng = np.random.default_rng(seed)
    rl_list = [
        get_single_RL_from_model(p0, L, lam, n, preds_normal, preds_defect, rng=rng)
        for _ in range(num_sim)
    ]
    rl_arr = np.array(rl_list, dtype=float)
    arl = float(np.mean(rl_arr))
    sdrl = float(np.std(rl_arr, ddof=1))
    se = float(sdrl / np.sqrt(num_sim))
    return arl, sdrl, se, rl_list


# ==============================================================================
# ค้นหาค่า L ด้วย Bisection Search (1,000 รอบตามแบบอาจารย์)
# ==============================================================================
lam = 0.1
n = 100
num_sim_1k = 1000
num_sim_confirm = 10000
target_arl0 = 100.0
tolerance = 1.0

if P0 <= 0.0 or P0 >= 1.0:
    raise ValueError(f"ค่า P0 = {P0:.4f} ต้องอยู่ระหว่าง 0 ถึง 1 จึงจะคำนวณขอบเขต UCL/LCL ได้ครับ")

low, high = 0.5, 4.0
best_L = (low + high) / 2.0

print(
    f"\nเริ่มจำลองหาค่า L ที่ทำให้ ARL_0 = {target_arl0:.1f} กลุ่ม (กลุ่มละ {n} ภาพ) "
    f"[lambda={lam}, จำลอง {num_sim_1k:,} รอบต่อค่า L]:"
)
for iteration in range(1, 21):
    mid_L = (low + high) / 2.0
    arl0, sdrl0, se0, rl_list = run_simulation(P0, mid_L, lam, n, num_sim_1k, seed=42)
    best_L = mid_L

    print(
        f"ครั้งที่ {iteration:02d} | L = {mid_L:.4f} -> "
        f"ARL_0 = {arl0:.2f} ± {se0:.2f} กลุ่ม (กลุ่มละ {n} ภาพ) | SDRL = {sdrl0:.2f} "
        f"| ตัวอย่าง RL1..RL5 = {rl_list[:5]}"
    )

    if abs(arl0 - target_arl0) <= tolerance:
        break
    elif arl0 < target_arl0:
        low = mid_L
    else:
        high = mid_L

# ยืนยันผลด้วย 1,000 รอบ และ 10,000 รอบ
arl0_1k, sdrl0_1k, se0_1k, _ = run_simulation(P0, best_L, lam, n, num_sim_1k, seed=42)
arl0_10k, sdrl0_10k, se0_10k, _ = run_simulation(P0, best_L, lam, n, num_sim_confirm, seed=42)

params_out = os.path.join(out_dir, "ewma_params.npz")
np.savez(
    params_out,
    P0=P0,
    p_hat_model=p_hat_model,
    L=best_L,
    lam=lam,
    n=n,
    arl0=arl0_1k,
    sdrl0=sdrl0_1k,
    se0=se0_1k,
    arl0_confirm=arl0_10k,
    sdrl0_confirm=sdrl0_10k,
    se0_confirm=se0_10k,
)

print("\n" + "=" * 75)
print(f"บันทึกพารามิเตอร์สำเร็จที่: {os.path.abspath(params_out)}")
print(f" - P0 (จาก true_label)         = {P0:.6f}")
print(f" - P_hat (จาก pred_label)      = {p_hat_model:.6f}")
print(f" - ค่า L ที่เหมาะสมที่สุด        = {best_L:.4f}")
print(f" - ยืนยัน {num_sim_1k:,} รอบ   : ARL_0 = {arl0_1k:.2f} ± {se0_1k:.2f} กลุ่ม (กลุ่มละ {n} ภาพ) | SDRL = {sdrl0_1k:.2f}")
print(f" - ยืนยัน {num_sim_confirm:,} รอบ : ARL_0 = {arl0_10k:.2f} ± {se0_10k:.2f} กลุ่ม (กลุ่มละ {n} ภาพ) | SDRL = {sdrl0_10k:.2f}")
print("=" * 75)