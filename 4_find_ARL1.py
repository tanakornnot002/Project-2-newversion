import os
import numpy as np

# 1. โหลดพารามิเตอร์ที่ล็อกไว้
params_path = "resnet18_output/ewma_params.npz"
if not os.path.exists(params_path):
    raise FileNotFoundError(f"ไม่พบไฟล์ {params_path} กรุณารัน 2_find_L_monte_carlo.py ก่อนครับ")

params = np.load(params_path)
P0 = float(params["P0"])
L_val = float(params["L"])
lam = float(params["lam"])
n = int(params["n"])
arl0 = float(params["arl0"])

# 2. ฟังก์ชันจำลอง ARL_1 เมื่อเกิด Shift (H1: p = p1)
def simulate_arl1(p0, p1, L, lam, n, num_sim=1000, max_steps=10000, seed=42):
    rng = np.random.default_rng(seed)
    std_p = np.sqrt(max(p0 * (1.0 - p0), 1e-8) / n)
    base_factor = lam / (2.0 - lam)
    one_minus_lam = 1.0 - lam
    decay = one_minus_lam ** 2

    rl_list = []
    for _ in range(num_sim):
        z_t = p0  # เริ่มต้นที่ Z0 = P0
        one_minus_lam_2t = 1.0
        rl = max_steps

        for t in range(1, max_steps + 1):
            p_hat_t = rng.binomial(n=n, p=p1) / n
            z_t = lam * p_hat_t + one_minus_lam * z_t

            one_minus_lam_2t *= decay
            factor = np.sqrt(base_factor * (1.0 - one_minus_lam_2t))
            ucl_t = p0 + L * std_p * factor
            lcl_t = max(0.0, p0 - L * std_p * factor)

            if z_t > ucl_t or z_t < lcl_t:
                rl = t
                break

        rl_list.append(rl)

    return float(np.mean(rl_list)), float(np.std(rl_list, ddof=1))

# ฟังก์ชันจัดข้อความระดับการตรวจจับอัตโนมัติ
def get_detection_note(arl1_val):
    if arl1_val <= 1.02:
        return "ทันที (เกือบ 100% ในรอบแรก)"
    elif arl1_val <= 1.3:
        return " เกือบทันที"
    elif arl1_val <= 2.0:
        return "ตรวจจับได้เร็วมาก (เฉลี่ย 1–2 รอบ)"
    elif arl1_val <= 4.0:
        return "ตรวจจับได้เร็ว (เฉลี่ย 3–4 รอบ)"
    elif arl1_val <= 10.0:
        return "ตรวจจับได้ปานกลาง (เฉลี่ย 7–8 รอบ)"
    else:
        return "ใช้เวลามากขึ้นในการตรวจจับ"

# 3. ทดสอบหลายระดับของ p1
p1_values = [0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
num_sim = 1000

print("=" * 65)
print(f"คำนวณ ARL_1 หลังเกิด Shift (H1: p = p1) | จำลอง {num_sim:,} รอบ")
print(f"พารามิเตอร์คงที่: P0 = {P0:.6f}, L = {L_val:.4f}, λ = {lam}, n = {n}, ARL_0 = {arl0:.2f}")
print("-" * 65)

results = []
for p1 in p1_values:
    arl1_mean, arl1_sd = simulate_arl1(P0, p1, L_val, lam, n, num_sim=num_sim, seed=42)
    shift_size = p1 - P0
    results.append((p1, shift_size, arl1_mean, arl1_sd))
    print(f"p1 = {p1:.2f} (shift = +{shift_size:.4f}) -> ARL_1 = {arl1_mean:6.2f} (SD = {arl1_sd:6.2f})")

# 4. บันทึกผลเป็นไฟล์ Markdown (.md) แบบจัดตารางสวยงามสำหรับ GitHub
md_path = "resnet18_output/ewma_arl1_summary.md"
os.makedirs(os.path.dirname(md_path), exist_ok=True)

lines = [
    "# 📊 EWMA Out-of-Control Summary (ARL_1) — TSfabrics",
    "",
    "> สรุปผลการจำลองประสิทธิภาพการตรวจจับของกราฟควบคุม **EWMA** เมื่อสัดส่วนรอยตำหนิเกิดการเปลี่ยนแปลง (Shift)",
    "",
    "",
    "## พารามิเตอร์ตั้งต้น (In-Control Parameters: H_0)",
    "",
    "| Parameter | Value | Description |",
    "| :--- | :---: | :--- |",
    f"| **P_0** | {P0:.6f} | สัดส่วนตำหนิฐานจากผลทำนาย ResNet-18 (pred_label) |",
    f"| **L** | {L_val:.4f} | ค่าตัวคูณขีดจำกัดควบคุม (จาก Monte Carlo) |",
    f"| **lambda** | {lam} | ค่าถ่วงน้ำหนักความเรียบ (Smoothing parameter) |",
    f"| **n** | {n} | ขนาดตัวอย่างต่อรอบ (Batch size) |",
    f"| **ARL_0** | {arl0:.2f} | ค่าเฉลี่ยจำนวนรอบก่อนเตือนผิดพลาด |",
    f"| **Simulations** | {num_sim:,} | จำนวนรอบการจำลองต่อ 1 ระดับของ p_1 |",
    "",
    "",
    "## 📈 ผลการจำลองหลังเกิด Shift (H_1: p = p_1)",
    "",
    "| p_1 (Defect Rate) | Shift (p_1 - P_0) | ARL_1 (รอบ) | SD | ระดับการตรวจจับ |",
    "| :---: | :---: | :---: | :---: | :--- |",
]

for p1, shift, mean_val, sd_val in results:
    note = get_detection_note(mean_val)
    lines.append(f"| {p1:.2f} | +{shift:.4f} | **{mean_val:.2f}** | {sd_val:.2f} | {note} |")

lines.extend([
    "",
    "",
    "## 💡 สรุปข้อค้นพบ (Key Takeaways)",
    f"- **Shift เล็กน้อย (p_1 = 0.05):** แม้สัดส่วนตำหนิจะขยับขึ้นเพียง +{0.05 - P0:.4f} ({(0.05 - P0)*100:.2f}%) กราฟ EWMA สามารถตรวจจับได้ภายในเฉลี่ย **{results[0][2]:.2f} รอบ**",
    "- **Shift ระดับปานกลาง–สูง (p_1 >= 0.08):** ตรวจจับได้รวดเร็วมากภายใน **1–2 รอบ** เท่านั้น",
    "- **Shift รุนแรง (p_1 >= 0.15):** แจ้งเตือนได้ **แทบจะทันทีในรอบแรก** (ARL_1 \\approx 1.00)",
    "",
])

with open(md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("=" * 65)
print(f"บันทึกรายงาน Markdown แบบสวยงามสำเร็จที่: {os.path.abspath(md_path)}")