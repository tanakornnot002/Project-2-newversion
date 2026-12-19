import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# 1. โหลดผลทำนายจาก ResNet-18 และพารามิเตอร์ EWMA ที่หาได้จากไฟล์ที่ 2
# ==============================================================================
csv_path = "resnet18_output/csv/tsfabrics_resnet18_01.csv"
params_path = "resnet18_output/ewma_params.npz"

if not os.path.exists(csv_path):
    raise FileNotFoundError(f"ไม่พบไฟล์ {csv_path} กรุณารัน tsfabrics_build_and_train_resnet18.py ก่อนครับ")
if not os.path.exists(params_path):
    raise FileNotFoundError(f"ไม่พบไฟล์ {params_path} กรุณารัน 2_find_L_monte_carlo.py ก่อนครับ")

df = pd.read_csv(csv_path)
params = np.load(params_path)

P0 = float(params["P0"])
L_val = float(params["L"])
lam = float(params["lam"])
n = int(params["n"])
std_p = np.sqrt(max(P0 * (1.0 - P0), 1e-8) / n)

norm_pool = df[df["true_label"] == 0]["pred_label"].to_numpy(dtype=np.float32)
def_pool = df[df["true_label"] == 1]["pred_label"].to_numpy(dtype=np.float32)

# ==============================================================================
# 2. จำลองลำดับรอบ t = 1..60 (30 รอบแรกปกติ ~P0, 30 รอบหลังผสมตำหนิ 15%)
# ==============================================================================
rng = np.random.default_rng(42)
n_normal = 30
n_defect = 30
total_steps = n_normal + n_defect
shift_at = n_normal + 1
defect_rate_after = 0.15

z_val = P0
z_series = [P0]
ucl_series = [P0]
lcl_series = [P0]

rl1 = None
ooc_step = None

for t in range(1, total_steps + 1):
    rate = P0 if t <= n_normal else defect_rate_after
    k_def = rng.binomial(n=n, p=rate)

    batch_parts = []
    if n - k_def > 0 and len(norm_pool) > 0:
        batch_parts.append(rng.choice(norm_pool, size=n - k_def, replace=True))
    if k_def > 0 and len(def_pool) > 0:
        batch_parts.append(rng.choice(def_pool, size=k_def, replace=True))

    batch = np.concatenate(batch_parts) if batch_parts else np.zeros(n, dtype=np.float32)
    p_hat = float(np.mean(batch))

    z_val = lam * p_hat + (1.0 - lam) * z_val

    factor = np.sqrt((lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2 * t)))
    ucl = P0 + L_val * std_p * factor
    lcl = max(0.0, P0 - L_val * std_p * factor)

    z_series.append(z_val)
    ucl_series.append(ucl)
    lcl_series.append(lcl)

    if t >= shift_at and rl1 is None and (z_val > ucl or z_val < lcl):
        rl1 = t - n_normal
        ooc_step = t

# ค่าขอบเขตคงที่ช่วงท้าย (Steady-State) เพื่อใช้ระบุตัวเลขกำกับบนเส้น
ucl_ss = ucl_series[-1]
lcl_ss = lcl_series[-1]

# ==============================================================================
# 3. พล็อตกราฟและระบุค่า UCL / LCL ชัดเจน
# ==============================================================================
t_axis = np.arange(0, total_steps + 1)
fig, ax = plt.subplots(figsize=(11.8, 5.2), dpi=160)

ax.axvspan(0, n_normal + 0.5, color="#eef7ee", alpha=0.8, label="In-Control (Normal)")
ax.axvspan(
    n_normal + 0.5,
    total_steps,
    color="#fdf0f0",
    alpha=0.8,
    label=f"Out-of-Control (Defect ~{defect_rate_after:.0%})",
)

# ระบุค่า UCL และ LCL ใน Legend
ax.plot(t_axis, ucl_series, color="#d62728", linestyle="--", linewidth=1.7, label=f"UCL (steady ≈ {ucl_ss:.4f})")
ax.plot(t_axis, lcl_series, color="#2ca02c", linestyle="--", linewidth=1.7, label=f"LCL (steady ≈ {lcl_ss:.4f})")
ax.axhline(P0, color="#555555", linestyle=":", linewidth=1.3, label=f"Center Line ($P_0 = {P0:.4f}$)")
ax.plot(t_axis, z_series, color="#1f77b4", marker="o", markersize=4.5, linewidth=2.2, label="EWMA ($Z_t$)")

# เขียนตัวเลขกำกับติดกับปลายเส้น UCL และ LCL ทางขวามือ
ax.text(total_steps + 0.6, ucl_ss, f"UCL = {ucl_ss:.4f}", color="#b71c1c", fontsize=8.5, fontweight="bold", va="center")
ax.text(total_steps + 0.6, lcl_ss, f"LCL = {lcl_ss:.4f}", color="#1b5e20", fontsize=8.5, fontweight="bold", va="center")

ax.axvline(n_normal + 0.5, color="#ff7f0e", linestyle="-.", linewidth=1.8, label=f"Shift Start (t={shift_at})")
if ooc_step is not None:
    ax.scatter([ooc_step], [z_series[ooc_step]], color="#d62728", s=95, zorder=6, edgecolors="white", linewidth=1.2)
    ax.annotate(
        f"First OOC (t={ooc_step}, RL1={rl1})",
        xy=(ooc_step, z_series[ooc_step]),
        xytext=(ooc_step + 2.5, z_series[ooc_step] + (max(z_series) - P0) * 0.12),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
        fontsize=9,
        fontweight="bold",
        color="#b71c1c",
    )

top_val = max(max(z_series), max(ucl_series))
ax.set_ylim(-0.004, max(top_val * 1.18, 0.10))
ax.set_xlim(0, total_steps + 9.5)  # เผื่อพื้นที่ด้านขวาให้ข้อความ UCL = ... และ LCL = ... อ่านได้ไม่ตกขอบ

ax.set_title(
    f"EWMA Control Chart - TSfabrics (n={n}, λ={lam}, L={L_val:.4f}, P0={P0:.4f})",
    fontsize=12,
    fontweight="bold",
    pad=10,
)
ax.set_xlabel("Time Step / Batch (t)", fontsize=10)
ax.set_ylabel("EWMA Statistic ($Z_t$)", fontsize=10)
ax.grid(True, linestyle="--", alpha=0.35)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.5, ncol=2)

plt.tight_layout()
os.makedirs("resnet18_output", exist_ok=True)
out_file = "resnet18_output/ewma_clean_chart.png"
plt.savefig(out_file, dpi=180)
plt.show()

print(f"บันทึกกราฟสำเร็จที่: {os.path.abspath(out_file)}")
print(f"UCL (steady) = {ucl_ss:.4f} | LCL (steady) = {lcl_ss:.4f} | P0 = {P0:.4f}")
if ooc_step is not None:
    print(f"ตรวจจับ OOC ครั้งแรกที่รอบ t = {ooc_step} (RL1 = {rl1} รอบหลังเกิด Shift)")
else:
    print("ยังไม่พบจุด OOC ในช่วงที่จำลอง")

# ==============================================================================
# 4. คำนวณ ARL_1 หลังเกิด Shift (H1: p = p1) โดยจำลอง 1,000 รอบ (ตรงตามที่จดไว้)
# ==============================================================================
def simulate_arl1(p0, p1, L, lam, n, num_sim=1000, max_steps=10000, seed=42):
    rng_sim = np.random.default_rng(seed)
    std_p_sim = np.sqrt(max(p0 * (1.0 - p0), 1e-8) / n)
    base_factor = lam / (2.0 - lam)
    one_minus_lam = 1.0 - lam
    decay = one_minus_lam ** 2

    rl1_list = []
    for _ in range(num_sim):
        z_t = p0  # เริ่มจาก Z0 = P0 (steady/zero-state หลังเริ่ม shift)
        one_minus_lam_2t = 1.0
        rl = max_steps

        for t in range(1, max_steps + 1):
            # สุ่มตัวอย่างภายใต้ H1: p = p1
            p_hat_t = rng_sim.binomial(n=n, p=p1) / n
            z_t = lam * p_hat_t + one_minus_lam * z_t

            one_minus_lam_2t *= decay
            factor = np.sqrt(base_factor * (1.0 - one_minus_lam_2t))
            ucl_t = p0 + L * std_p_sim * factor
            lcl_t = max(0.0, p0 - L * std_p_sim * factor)

            if z_t > ucl_t or z_t < lcl_t:
                rl = t
                break

        rl1_list.append(rl)

    return float(np.mean(rl1_list)), float(np.std(rl1_list, ddof=1))

print("\n" + "=" * 60)
print(f"สรุปค่า ARL_1 หลังเกิด Shift (H1: p = p1) | P0 = {P0:.6f}, L = {L_val:.4f}, n = {n}, λ = {lam}")
print("จำลอง 1,000 รอบต่อค่า p1:")
print("-" * 60)

# ลองทดสอบหลายระดับของ p1 (รวมค่า defect_rate_after = 0.15 ที่ใช้อยู่ในกราฟ)
for p1_test in [0.05, 0.08, 0.10, 0.15, 0.20]:
    arl1_mean, arl1_sd = simulate_arl1(P0, p1_test, L_val, lam, n, num_sim=1000, seed=42)
    print(f"  p1 = {p1_test:.2f} -> ARL_1 = {arl1_mean:6.2f} (SD = {arl1_sd:6.2f})")

print("=" * 60)